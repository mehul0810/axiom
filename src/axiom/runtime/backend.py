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


def make_mlx_backend(model_path, device="gpu"):
    """Return (load_backend, release_backend) closures for one local MLX model."""
    configure_offline_env()
    import mlx.core as mx

    # Select device before importing mlx_lm so CPU mode does not touch Metal stream defaults.
    mx.set_default_device(getattr(mx, device))
    from mlx_lm import load, stream_generate

    def load_backend():
        model, tokenizer = load(
            str(model_path),
            lazy=False,
            trust_remote_code=False,
            tokenizer_config={"trust_remote_code": False, "local_files_only": True},
        )
        _check_mlx_template(tokenizer)
        mx.eval(model.parameters())
        return model, tokenizer

    def release_backend():
        gc.collect()
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()

    return load_backend, release_backend, stream_generate


def make_repetition_processors(penalty=1.08):
    """Build MLX-LM logits processors to prevent greedy repetition loops."""
    if not penalty or penalty <= 1.0:
        return None
    from mlx_lm.sample_utils import make_logits_processors
    return make_logits_processors(
        repetition_penalty=float(penalty), repetition_context_size=REPETITION_CONTEXT_SIZE,
    )
