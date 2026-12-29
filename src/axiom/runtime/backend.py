"""Single shared offline MLX loader and memory-release helper."""

import gc
import inspect
import os

REPETITION_CONTEXT_SIZE = 20


def configure_offline_env():
    """Set offline and telemetry flags before importing Hugging Face or MLX-LM."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")


def encode_chat(tokenizer, messages, *, add_generation_prompt=True, enable_thinking=False):
    """Encode template delimiters as tokens and delimiters in message data as ordinary text."""
    try:
        ids = tokenizer.apply_chat_template(
            messages, tokenize=True, return_dict=False, sanitize_control_tokens=True,
            add_generation_prompt=add_generation_prompt, enable_thinking=enable_thinking,
        )
    except Exception as error:
        # A model's Jinja template can reject e.g. system messages. Never retry unsanitized.
        raise ValueError("Could not format the conversation. Choose a model with a compatible chat template.") from error
    if not isinstance(ids, list) or not ids or any(type(token) is not int for token in ids):
        raise ValueError("Could not format the conversation. Expected a list of token IDs.")
    return ids


def _check_mlx_template(tokenizer):
    # MLX-LM's optional Python renderer tokenizes the finished string directly.
    # Only the Transformers path can distinguish template delimiters from message data.
    raw = getattr(tokenizer, "_tokenizer", tokenizer)
    render = getattr(raw, "apply_chat_template", None)
    if (getattr(tokenizer, "_chat_template", None) is not None or render is None
            or "sanitize_control_tokens" not in inspect.signature(render).parameters):
        raise ValueError("This model needs a Transformers chat template with control-token sanitization.")


def allow_lookup(step):
    from .scheduling import policy
    return (os.getenv("AXIOM_SPECULATION") == "lookup" and policy.get() == (7, True)
            and type(step) is int and step > 128)


def make_mlx_backend(model_path, device="gpu", *, inference_revision=None):
    """Return (load_backend, release_backend) closures for one local MLX model."""
    configure_offline_env()
    import mlx.core as mx

    # Select device before importing mlx_lm so CPU mode does not touch Metal stream defaults.
    mx.set_default_device(getattr(mx, device))
    from mlx_lm import load, stream_generate

    from . import moe
    packed = moe.supported(inference_revision, device, mx)
    mode = os.getenv("AXIOM_EXPERT_RESIDENCY")
    adaptive = packed and mode == "adaptive"

    def load_backend():
        store = None
        if packed and mode in ("demand", "metal", "adaptive"):
            from .residency import ExpertStore
            store = ExpertStore(model_path, metal=mode != "demand", adaptive=adaptive)
        model, tokenizer = load(
            str(model_path),
            lazy=packed,
            trust_remote_code=False,
            tokenizer_config={"trust_remote_code": False, "local_files_only": True},
        )
        _check_mlx_template(tokenizer)
        if packed:
            moe.prepare(model, store=store)
            if store and store.metal:
                model.axiom_mapped_bytes = store.mapped_bytes
        mx.eval(model.parameters())
        return model, tokenizer

    def release_backend():
        gc.collect()
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()

    def scheduled_generate(model, *args, **kwargs):
        from .scheduling import request_priority
        from .orchestration import allow_draft, scratch_budget
        with request_priority() as raised, scratch_budget(mx):
            model.axiom_note_priority(raised)
            step = kwargs.get("prefill_step_size", 2048)
            if allow_draft(mx, model, step):
                from .ane import DraftScorer
                from .speculation import ane_stream
                with DraftScorer() as rank:
                    stream = ane_stream(stream_generate, rank, model, *args, **kwargs)
                    yield from buffered_decode(mx, stream)
                    if rank.failed:
                        model.axiom_lookup_stats["scorer_failed"] = True
                    if rank.peak_bytes:
                        model.axiom_lookup_stats["scorer_peak_bytes"] = rank.peak_bytes
                return
            elif allow_lookup(step):
                from .speculation import lookup_stream
                stream = lookup_stream(stream_generate, model, *args, **kwargs)
            else:
                if hasattr(model, "axiom_lookup_stats"):
                    object.__setattr__(model, "axiom_lookup_stats", {})
                stream = stream_generate(model, *args, **kwargs)
            yield from buffered_decode(mx, stream)

    return load_backend, release_backend, scheduled_generate if adaptive else stream_generate


def buffered_decode(mx, stream):
    """Keep prompt evaluation and caller work outside the decode configuration."""
    try:
        first = next(stream, None)
        if first is None:
            return
        yield first
        # The Max defaults split 35B decode into many small command buffers.
        # Let explicit MLX settings take precedence. Never change other threads.
        keys = ("MLX_MAX_OPS_PER_BUFFER", "MLX_MAX_MB_PER_BUFFER")
        # MLX caches its initial hardware defaults, including on config.get.
        # Leave environment overrides and custom non-default values intact.
        limits = {key: 1024 for key in keys if key not in os.environ and mx.config.get(key, 50) == 50}
        while True:
            with mx.config.scoped_update(**limits):
                response = next(stream, None)
            if response is None:
                return
            yield response
    finally:
        stream.close()


def make_repetition_processors(penalty=1.08):
    """Build MLX-LM logits processors to prevent greedy repetition loops."""
    if not penalty or penalty <= 1.0:
        return None
    from mlx_lm.sample_utils import make_logits_processors
    return make_logits_processors(
        repetition_penalty=float(penalty), repetition_context_size=REPETITION_CONTEXT_SIZE,
    )


def opens_thinking(tokenizer, ids):
    decode = getattr(tokenizer, "decode", None)
    return callable(decode) and str(decode(ids[-16:])).rstrip().endswith("<think>")


def reserve_answer_tokens(processors, tokenizer, ids, cap):
    """For templates that opened thinking, reserve half the reply for the answer.

    The closure belongs to a single generation. Look only at generated tokens,
    since earlier messages can contain their own end markers.
    """
    if not opens_thinking(tokenizer, ids) or not callable(getattr(tokenizer, "encode", None)):
        return processors
    closing = tokenizer.encode("</think>", add_special_tokens=False)
    if not isinstance(closing, list) or len(closing) != 1:
        return processors
    limit = cap // 2
    step = 0

    def close_if_needed(tokens, logits):
        nonlocal step
        step += 1
        if step != limit + 1:
            return logits
        import mlx.core as mx

        marker = closing[0]
        if not 0 <= marker < logits.shape[-1]:
            return logits
        forced = mx.where(mx.arange(logits.shape[-1]) == marker, 0.0, -float("inf")).astype(logits.dtype)
        if limit == 0:
            return mx.broadcast_to(forced, logits.shape)
        return mx.where(mx.any(tokens[-limit:] == marker), logits, forced)

    return [*(processors or ()), close_if_needed]
