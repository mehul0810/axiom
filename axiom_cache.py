"""Single-session prefill reuse for MLX-LM's hybrid Qwen3.5 text model."""

from contextlib import nullcontext
from copy import deepcopy
import os
from pathlib import Path
import sys
from typing import NamedTuple

_SRC = str(Path(__file__).resolve().parent / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from axiom_profiles import PROFILES, prefill_size
from axiom.runtime.backend import REPETITION_CONTEXT_SIZE, encode_chat


class _Checkpoint(NamedTuple):
    model: object
    tokenizer: object
    prefix: tuple
    layers: object
    settings: tuple
    eligible: int


def _checkpoint_limit(step):
    """Constrain only the saved branch. The decoder still sees the entire prompt."""
    from axiom.runtime.scheduling import policy

    if step <= PROFILES["low"]["prefill_step_size"]:
        return 0
    # The adaptive loader maps seven layers when headroom is available,
    # eight under a tighter or unknown budget. Use the latest turn's reading.
    tier = "high" if policy.get()[0] == 7 else "normal"
    return PROFILES[tier]["context"] // step * step


def _stable_prefix(prefix, previous, step):
    """Learn a reusable boundary on edits without storing another KV branch."""
    old = previous.prefix
    for start in range(0, min(len(prefix), len(old)), step):
        if prefix[start:start + step] != old[start:start + step]:
            # Recompute from scratch. A recurrent cache cannot rewind to
            # this point, but the next similar request can start here.
            return prefix[:start] if start else prefix
    # Keep an observed stable boundary across repeated suffix edits. Advance
    # again when the conversation grows past the previous eligible chunk.
    if len(old) < previous.eligible and len(prefix) <= previous.eligible:
        return prefix[:len(old)]
    return prefix


def _prefill(model, layers, tokens, step):
    import mlx.core as mx
    from mlx_lm.generate import generation_stream

    from axiom.runtime.orchestration import scratch_budget

    budget = scratch_budget(mx) if getattr(model, "axiom_mapped_layers", 0) else nullcontext()
    with budget, mx.stream(generation_stream):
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
        self.discard()
        self.reused_tokens = 0
        self._counts = dict(checkpoints=0, hits=0, reused_tokens=0)

    def stats(self):
        """Accepted checkpoints since reset, without identifiers or prompt data."""
        return dict(self._counts, retained_tokens=len(self._saved.prefix) if self._saved else 0)

    def commit(self):
        self._saved = self._pending
        self.discard()
        if self._saved:
            self._counts["checkpoints"] += 1
            self._counts["hits"] += int(self.reused_tokens > 0)
            self._counts["reused_tokens"] += self.reused_tokens

    def discard(self):
        self._turn = None
        self._pending = None

    def stream(self, model, tokenizer, generate, ids, max_tokens, messages, *,
               trimmed=False, prefill_step_size=2048, logits_processors=None, enable_thinking=False,
               agent_action=False):
        if trimmed:
            self.clear()
        previous, self._saved = self._saved, None
        self.discard()
        self.reused_tokens = 0
        if not ids or max_tokens < 1 or len(ids) + max_tokens > self.context:
            raise ValueError(f"Invalid prompt or response budget for the {self.context}-token context.")
        # Tool actions must keep the original MLX chunk boundaries. Changing
        # the shape of the last prefill can change greedy JSON tokens.
        prefill_step_size = prefill_size(len(ids), prefill_step_size, preserve_chunks=agent_action)
        options = dict(max_tokens=max_tokens, prefill_step_size=prefill_step_size)
        if logits_processors is not None:
            options["logits_processors"] = logits_processors
        if not callable(getattr(model, "make_cache", None)):
            del previous
            yield from generate(model, tokenizer, prompt=ids, **options)
            return

        # Splitting a short MoE prefill can change expert routing and duplicates
        # recurrent state. Only checkpoint complete chunks, leaving the decoder
        # its full repetition window even when the boundary falls inside it.
        moe = getattr(model, "model_type", None) == "qwen3_5_moe"
        whole_chunks = agent_action or moe
        adaptive = bool(moe and getattr(model, "axiom_mapped_layers", 0)
                        and os.getenv("AXIOM_EXPERT_RESIDENCY") == "adaptive")
        settings = (prefill_step_size if whole_chunks else None, self.context,
                    enable_thinking, agent_action, adaptive)
        if previous and (previous.model is not model or previous.tokenizer is not tokenizer
                         or previous.settings != settings):
            previous = None
            self.clear()
        if whole_chunks:
            reserve = REPETITION_CONTEXT_SIZE if logits_processors else 1
            end = max(0, len(ids) - reserve) // prefill_step_size * prefill_step_size
            if adaptive:
                end = min(end, _checkpoint_limit(prefill_step_size))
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

        eligible = len(prefix)
        layers = None
        if previous:
            if adaptive:
                prefix = _stable_prefix(prefix, previous, prefill_step_size)
            if prefix[:len(previous.prefix)] == previous.prefix:
                self.reused_tokens = len(previous.prefix)
                layers = previous.layers
        del previous
        # A reset or cancellation while the generator is suspended must
        # prevent it from publishing the old checkpoint on completion.
        self._turn = turn = object()
        layers, working = _prefill(model, layers, prefix[self.reused_tokens:], prefill_step_size)
        checkpoint = _Checkpoint(model, tokenizer, prefix, layers, settings, eligible)
        suffix = ids[len(prefix):]
        stream = generate(model, tokenizer, prompt=suffix, prompt_cache=working, **options)
        finish = None
        try:
            for response in stream:
                finish = response.finish_reason
                # The agent stops at a complete JSON value before EOS. Stage
                # only the immutable input prefix, never a partial response.
                if agent_action and self._turn is turn and self._pending is None:
                    self._pending = checkpoint
                yield response
        finally:
            stream.close()
        if self._turn is turn and finish in ("stop", "length"):
            self._pending = checkpoint
