"""Opt-in prompt lookup and ANE proposals for adaptive Qwen3.5 MoE.

MLX-LM 0.32.2 calls the model on the sampled token *before* yielding that
token. Use this boundary to verify proposals after all stock logits processors.
Keep one-token forward shapes: wider prefill kernels can change greedy choices.
"""
from copy import copy, deepcopy
import math
from subprocess import SubprocessError


class _Target(dict):
    """Expose the real weights to MLX-LM's wired-limit tree traversal."""

    def __init__(self, model, prompt, stats, mx):
        super().__init__(target=model)
        self.mx = mx
        self.stats = stats
        self.prefill = len(prompt)
        self.misses = 0

    def __getattr__(self, name):
        return getattr(self["target"], name)


class _LookupTarget(_Target):
    def __init__(self, model, prompt, limit, stats, mx):
        super().__init__(model, prompt, stats, mx)
        self.history = []
        self.locations = {}
        for token in prompt:
            self.record(token)
        self.remaining = limit
        self.cache = None
        self.pending = []

    def record(self, token):
        # Index only triples that already have a continuation.
        if len(self.history) >= 3:
            self.locations[tuple(self.history[-3:])] = len(self.history)
        self.history.append(token)

    def discard(self):
        self.stats["discarded"] += len(self.pending)
        self.pending.clear()

    def propose(self):
        if self.pending or self.stats["disabled"] or self.remaining < 1:
            return
        start = self.locations.get(tuple(self.history[-3:]))
        if start is None:
            return
        self.stats["attempts"] += 1
        branch = self.cache
        for token in self.history[start:start + min(2, self.remaining)]:
            # ArraysCache cannot be rewound. Keep a separate snapshot after
            # each proposed token so even a partial hit can commit exactly.
            branch = deepcopy(branch)
            ids = self.mx.array([[token]], dtype=self.mx.uint32)
            logits = self["target"](ids, cache=branch)
            self.pending.append((token, branch, logits))
            self.stats["proposed"] += 1
        self.mx.async_eval(*(item[2] for item in self.pending))

    def __call__(self, inputs, *, cache):
        if self.prefill:
            self.prefill -= inputs.shape[1]
            logits = self["target"](inputs, cache=cache)
            if self.prefill == 0:
                self.cache = cache
                self.propose()
            return logits

        if self.pending:
            token, branch, logits = self.pending.pop(0)
            if cache is self.cache and inputs.shape == (1, 1) and inputs.item() == token:
                cache[:] = branch
                self.stats["accepted"] += 1
                self.misses = 0
                return logits
            self.stats["rejected"] += 1
            self.discard()
            self.misses += 1
            if self.misses >= 2 or cache is not self.cache:
                self.stats["disabled"] = True

        return self["target"](inputs, cache=cache)


def _request_stats(model, prompt, args, kwargs):
    if (not getattr(model, "axiom_adaptive_context", False)
            or getattr(model, "model_type", None) != "qwen3_5_moe"):
        return None

    stats = dict(attempts=0, proposed=0, accepted=0, rejected=0, discarded=0, disabled=False)
    # Don't register mutable metrics as parameters on mlx.nn.Module.
    object.__setattr__(model, "axiom_lookup_stats", stats)
    limit = kwargs.get("max_tokens", 256)
    if (args or type(limit) is not int or limit < 2
            or not isinstance(prompt, list) or not prompt or len(prompt) + limit > 2048
            or any(type(t) is not int or t < 0 for t in prompt)
            or any(kwargs.get(k) is not None for k in (
                "prompt_cache", "sampler", "input_embeddings", "draft_model",
                "kv_bits", "max_kv_size", "stream",
            ))):
        stats["disabled"] = True
    return stats


def lookup_stream(generate, model, tokenizer, prompt, *args, **kwargs):
    """Preserve stock streaming, cancellation, repetition handling and EOS."""
    stats = _request_stats(model, prompt, args, kwargs)
    if stats is None or stats["disabled"]:
        yield from generate(model, tokenizer, prompt, *args, **kwargs)
        return

    import mlx.core as mx
    from mlx_lm.generate import generation_stream

    target = _LookupTarget(model, prompt, kwargs.get("max_tokens", 256), stats, mx)
    stream = generate(target, tokenizer, prompt, **kwargs)
    try:
        for response in stream:
            if response.finish_reason is None and not stats["disabled"]:
                target.record(response.token)
                target.remaining -= 1
                with mx.stream(generation_stream):
                    target.propose()
            yield response
    finally:
        target.discard()
        stream.close()


def _fork_hybrid(cache):
    """Detach MLX array handles while sharing their storage until a write."""
    from mlx_lm.models.cache import ArraysCache, KVCache

    if not isinstance(cache, list) or not cache:
        return None
    branch = []
    size = 0
    for layer in cache:
        if not isinstance(layer, (ArraysCache, KVCache)):
            return None
        size += layer.nbytes
        if size > 128 << 20:
            return None
        fork = copy(layer)
        if isinstance(layer, ArraysCache):
            if (layer.left_padding is not None or layer.lengths is not None
                    or len(layer.cache) != 2 or any(c is None for c in layer.cache)):
                return None
            fork.cache = [copy(c) for c in layer.cache]
        else:
            if layer.keys is None or layer.values is None:
                return None
            # KVCache uses indexed assignment, so copying only the layer
            # object would also change the verified cache on a miss.
            fork.keys, fork.values = copy(layer.keys), copy(layer.values)
        branch.append(fork)
    return branch


class _ANETarget(_Target):
    def __init__(self, model, prompt, stats, mx, rank):
        super().__init__(model, prompt, stats, mx)
        self.history = prompt.copy()
        self.rank = rank

    def _try_draft(self, inputs, cache):
        from .draft import candidate_features
        from .orchestration import draft_headroom

        choices = candidate_features(self.history)
        if len(choices) < 2:
            return None
        if not draft_headroom(self.mx):
            self.stats["disabled"] = True
            return None
        branch = _fork_hybrid(cache)
        if branch is None:
            self.stats["disabled"] = True
            return None
        self.stats["attempts"] += 1
        try:
            scores = self.rank(list(choices.values()))
            if len(scores) != len(choices) or not all(math.isfinite(s) for s in scores):
                self.stats["disabled"] = True
                return None
            token = max(zip(choices, scores), key=lambda pair: pair[1])[0]
        except (ImportError, TypeError, ValueError, OSError, RuntimeError, OverflowError,
                SubprocessError):
            self.stats["disabled"] = True
            return None

        # The sampled token has been queued by MLX-LM. Launch a true
        # one-token forward without reading that token back to the CPU.
        ids = self.mx.array([[token]], dtype=self.mx.uint32)
        logits = self["target"](ids, cache=branch)
        self.mx.async_eval(logits)
        self.stats["proposed"] += 1
        if inputs.item() == token:
            cache[:] = branch
            self.stats["accepted"] += 1
            self.misses = 0
            return logits

        # Drain and drop the failed branch before building the retry graph.
        self.mx.eval(logits)
        self.stats["rejected"] += 1
        self.misses += 1
        if self.misses >= 2:
            self.stats["disabled"] = True
        return None

    def __call__(self, inputs, *, cache):
        if self.prefill:
            self.prefill -= inputs.shape[1]
        elif not self.stats["disabled"] and inputs.shape == (1, 1):
            logits = self._try_draft(inputs, cache)
            if self.stats["attempts"] >= 16:
                self.stats["disabled"] = True
            if self.stats["disabled"] and hasattr(self.rank, "close"):
                self.rank.close()
            if logits is not None:
                return logits
        return self["target"](inputs, cache=cache)


def ane_stream(generate, rank, model, tokenizer, prompt, *args, **kwargs):
    """Rank ambiguous continuations. Only the stock sampled ID may advance state."""
    stats = _request_stats(model, prompt, args, kwargs)
    if stats is not None and (getattr(model, "axiom_mapped_layers", 0) != 8 or not callable(rank)):
        stats["disabled"] = True
    if stats is None or stats["disabled"]:
        yield from generate(model, tokenizer, prompt, *args, **kwargs)
        return

    import mlx.core as mx

    target = _ANETarget(model, prompt, stats, mx, rank)
    stream = generate(target, tokenizer, prompt, **kwargs)
    try:
        for response in stream:
            if response.finish_reason is None and not stats["disabled"]:
                target.history.append(response.token)
            yield response
    finally:
        stream.close()
