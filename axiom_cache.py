"""Single-session prefill reuse for MLX-LM's hybrid Qwen3.5 text model."""

from copy import deepcopy
from pathlib import Path
import sys

_SRC = str(Path(__file__).resolve().parent / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from axiom_profiles import prefill_size
from axiom.runtime.backend import REPETITION_CONTEXT_SIZE, encode_chat


def _prefill(model, layers, tokens, step):
    import mlx.core as mx
    from mlx_lm.generate import generation_stream

    with mx.stream(generation_stream):
        if layers is None:
            layers = model.make_cache()
        for start in range(0, len(tokens), step):
            model(mx.array([tokens[start:start + step]]), cache=layers)
            mx.eval([layer.state for layer in layers])
            mx.clear_cache()
        # Generation mutates both KV and linear-attention layers. Never pass
        # the checkpoint itself into the decoder, even for a one-token reply.
        return layers, deepcopy(layers)


class PromptCache:
    """Keep one exact prefix, scoped to a single immutable model and tokenizer.

    Use one stream at a time. Commit after accepting a complete answer, then
    discard uncommitted state in finally. Clear on session or model changes.
    """

    def __init__(self, context=2048):
        self.context = context
        self.clear()

    def clear(self):
        self._saved = None
        self._pending = None
        self.reused_tokens = 0

    def commit(self):
        self._saved, self._pending = self._pending, None

    def discard(self):
        self._pending = None

    def stream(self, model, tokenizer, generate, ids, max_tokens, messages, *,
               trimmed=False, prefill_step_size=2048, logits_processors=None, enable_thinking=False,
               agent_action=False):
        previous = self._saved
        self.clear()
        if not ids or max_tokens < 1 or len(ids) + max_tokens > self.context:
            raise ValueError(f"Invalid prompt or response budget for the {self.context}-token context.")
        # Tool actions must keep the original MLX chunk boundaries. Changing
        # the shape of the last prefill can change greedy JSON tokens.
        prefill_step_size = prefill_size(len(ids), prefill_step_size, preserve_chunks=agent_action)
        options = dict(max_tokens=max_tokens, prefill_step_size=prefill_step_size)
        if logits_processors is not None:
            options["logits_processors"] = logits_processors
        if not callable(getattr(model, "make_cache", None)):
            yield from generate(model, tokenizer, prompt=ids, **options)
            return

        # Splitting a short MoE prefill can change expert routing and duplicates
        # recurrent state. Only checkpoint complete chunks, leaving the decoder
        # its full repetition window even when the boundary falls inside it.
        whole_chunks = agent_action or getattr(model, "model_type", None) == "qwen3_5_moe"
        if whole_chunks:
            reserve = REPETITION_CONTEXT_SIZE if logits_processors else 1
            end = max(0, len(ids) - reserve) // prefill_step_size * prefill_step_size
            prefix = tuple(ids[:end])
        else:
            # Qwen3.5 drops the empty thinking block when reformatting earlier
            # replies. ArraysCache cannot rewind, so stop *before* that header.
            try:
                prefix = tuple(encode_chat(tokenizer, messages, add_generation_prompt=False, enable_thinking=enable_thinking))
            except ValueError:
                # Only the optional prefix rendering failed. The validated full
                # prompt still works. Never retry a stream that may have emitted text.
                prefix = ()
        if logits_processors:
            # MLX-LM passes only the decoder's input tokens to its processors.
            # Leave the whole penalty window in the suffix on cold and warm turns.
            prefix = prefix[:max(0, len(ids) - REPETITION_CONTEXT_SIZE)]
        if not prefix or len(prefix) >= len(ids) or tuple(ids[:len(prefix)]) != prefix:
            del previous
            yield from generate(model, tokenizer, prompt=ids, **options)
            return

        action_step = prefill_step_size if whole_chunks else None
        layers = None
        if previous is not None and not trimmed:
            owner, codec, old, state, old_step = previous
            if (owner is model and codec is tokenizer and prefix[:len(old)] == old
                    and old_step == action_step):
                self.reused_tokens = len(old)
                layers = state
            del state
        del previous
        layers, working = _prefill(model, layers, prefix[self.reused_tokens:], prefill_step_size)
        suffix = ids[len(prefix):]
        stream = generate(model, tokenizer, prompt=suffix, prompt_cache=working, **options)
        finish = None
        try:
            for response in stream:
                finish = response.finish_reason
                # The agent stops at a complete JSON value before EOS. Stage
                # only the immutable input prefix, never a partial response.
                if agent_action and self._pending is None:
                    self._pending = (model, tokenizer, prefix, layers, action_step)
                yield response
        finally:
            stream.close()
        if finish in ("stop", "length"):
            self._pending = (model, tokenizer, prefix, layers, action_step)
