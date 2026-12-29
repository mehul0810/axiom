"""Opt-in prompt lookup for the pinned adaptive Qwen3.5 MoE backend.

MLX-LM 0.32.2 calls the model on the sampled token *before* yielding that
token. Use this boundary to verify proposals after all stock logits processors.
Keep one-token forward shapes: wider prefill kernels can change greedy choices.
"""
from copy import deepcopy


class _LookupTarget(dict):
    """Expose the real weights to MLX-LM's wired-limit tree traversal."""

    def __init__(self, model, prompt, limit, stats, mx):
        super().__init__(target=model)
        self.mx = mx
        self.stats = stats
        self.history = []
        self.locations = {}
        for token in prompt:
            self.record(token)
        self.prefill = len(prompt)
        self.remaining = limit
        self.cache = None
        self.pending = []
        self.misses = 0

    def __getattr__(self, name):
        return getattr(self["target"], name)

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


def lookup_stream(generate, model, tokenizer, prompt, *args, **kwargs):
    """Preserve stock streaming, cancellation, repetition handling and EOS."""
    if (not getattr(model, "axiom_adaptive_context", False)
            or getattr(model, "model_type", None) != "qwen3_5_moe"):
        yield from generate(model, tokenizer, prompt, *args, **kwargs)
        return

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
        yield from generate(model, tokenizer, prompt, *args, **kwargs)
        return

    import mlx.core as mx
    from mlx_lm.generate import generation_stream

    target = _LookupTarget(model, prompt, limit, stats, mx)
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
