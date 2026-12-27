"""Offline raw peers for the reading diagnostic. The worker owns the model session."""
from importlib.metadata import version

import axiom_models
from evals import nano29_peers
from evals.public_worker import CONTEXT
from axiom.runtime.backend import _check_mlx_template, configure_offline_env, encode_chat


QWEN = "qwen35-4b"
MAX_TOKENS = 32


def _reference(mx):
    # public_worker.reference wraps the model in a fixed-cap generator. Resolve
    # the same full snapshot here so we can also score arbitrary continuations.
    key, path, spec = axiom_models.resolve_model_path(QWEN, capability="chat")
    revision, digest = axiom_models.pinned_snapshot(QWEN)
    if (key != QWEN or not spec.get("pinned_eval") or spec.get("revision") != revision
            or spec["max_context"] < CONTEXT):
        raise ValueError("Expected a pinned Qwen reference with the full context budget")
    from mlx_lm import load
    axiom_models.check_snapshot(path, spec)
    net, tok = load(str(path), lazy=False, trust_remote_code=False,
                    tokenizer_config={"trust_remote_code": False, "local_files_only": True})
    _check_mlx_template(tok)
    mx.eval(net.parameters())
    mx.synchronize()
    axiom_models.check_snapshot(path, spec)
    info = dict(repo=spec["repo"], revision=revision, snapshot_sha256=digest,
                precision="4bit", format="chat", enable_thinking=False,
                transformers=version("transformers"))
    return net, tok, info


def load(key, mx, cap=MAX_TOKENS):
    """Return stateless forward, prompt and choice encoders, greedy generation and provenance."""
    if key != QWEN and key not in nano29_peers.REPOS:
        raise ValueError("Unknown reading peer")
    if type(cap) is not int or not 1 <= cap <= MAX_TOKENS:
        raise ValueError("Invalid reading generation budget")
    configure_offline_env()
    chat = key == QWEN
    if chat:
        net, tok, info = _reference(mx)
        stops = set(tok.eos_token_ids)
    else:
        net, tok, eos, info = nano29_peers._load(key, mx)
        stops = {eos}
    from mlx_lm.generate import generate_step

    # Plain prompts end immediately after "Answer:". Chat already opens a
    # fresh assistant turn. Score just the continuation, without an EOS.
    prefix = "" if chat else " "
    identity = dict(info, choice_prefix=prefix, context=CONTEXT, max_tokens=cap,
                    decoding="greedy", mlx=version("mlx"), mlx_lm=version("mlx-lm"),
                    tokenizers=version("tokenizers"))

    def forward(ids):
        return net(ids, cache=None)

    def encode_prompt(prompt):
        if chat:
            ids = encode_chat(tok, [dict(role="user", content=prompt)], enable_thinking=False)
        else:
            ids = tok.encode(prompt, add_special_tokens=False).ids
        if not ids or len(ids) + cap > CONTEXT:
            raise ValueError("Prompt outside matched context budget")
        return ids

    def encode_choice(word):
        if not word or any(c.isspace() for c in word):
            raise ValueError("Expected one answer word")
        encoded = tok.encode(prefix + word, add_special_tokens=False)
        ids = encoded if chat else encoded.ids
        if not ids or stops.intersection(ids):
            raise ValueError("Expected a nonempty choice without stop tokens")
        return ids

    def generate(prompt):
        # MLX-LM's default sampler is greedy. Each call creates its own cache.
        tokens = []
        for token, _ in generate_step(mx.array(encode_prompt(prompt)), net, max_tokens=cap,
                                      prefill_step_size=128):
            if token in stops:
                break
            tokens.append(token)
            if len(tokens) == cap:
                break
        else:
            raise ValueError("Incomplete generation")
        return tok.decode(tokens, skip_special_tokens=False)

    return forward, encode_prompt, encode_choice, generate, identity
