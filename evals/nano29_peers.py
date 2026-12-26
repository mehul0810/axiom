"""Prompt-only offline inference for two frozen, unmodified base checkpoints.

Stage the five files listed per key in nano29_peers.json under local/nano-peers/<key>/
from https://huggingface.co/<repo>/resolve/<revision>/<filename>. Never load hub code.
"""
from importlib.metadata import version
import io
import json
import os
from pathlib import Path
import re
import sys

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root / "src")]

from axiom_resources import Planner, model_session
from evals.public_worker import CAP, CONTEXT, LOCAL, verified

PYTHIA, SMOL = "pythia-70m", "smollm2-135m"
REPOS = {PYTHIA: "EleutherAI/pythia-70m", SMOL: "HuggingFaceTB/SmolLM2-135M"}
PINS = Path(__file__).with_suffix(".json")
CACHE = LOCAL / "nano-peers"
FILES = ("config.json", "model.safetensors", "special_tokens_map.json",
         "tokenizer.json", "tokenizer_config.json")


def _snapshot(key):
    if key not in REPOS:
        raise ValueError("Unknown base model")
    spec = json.loads(PINS.read_text())[key]
    if (spec["repo"] != REPOS[key] or not re.fullmatch("[0-9a-f]{40}", spec["revision"])
            or set(spec["files"]) != set(FILES)):
        raise ValueError("Invalid base model pin")
    files = {name: verified(CACHE / key / name, spec["files"][name]) for name in FILES}
    info = dict(**spec, weights=spec["files"]["model.safetensors"], precision="fp16",
                context=CONTEXT, max_tokens=CAP, device="gpu", decoding="greedy",
                format="plain", mlx=version("mlx"), mlx_lm=version("mlx-lm"),
                tokenizers=version("tokenizers"))
    return info, files


def verify(key):
    """Hash the offline snapshot without initializing MLX or reading any prompt."""
    return _snapshot(key)[0]


def _load(key, mx):
    from mlx import nn
    from mlx_lm.models import gpt_neox, llama
    from tokenizers import Tokenizer

    info, files = _snapshot(key)
    config = json.loads(files["config.json"])
    tok = Tokenizer.from_str(files["tokenizer.json"].decode())
    eos = config["eos_token_id"]
    if (config["max_position_embeddings"] < CONTEXT
            or tok.token_to_id("<|endoftext|>") != eos
            or config["torch_dtype"] != info["source_dtype"]):
        raise ValueError("Unexpected base checkpoint configuration")
    arch = gpt_neox if key == PYTHIA else llama
    args = arch.ModelArgs.from_dict(config)
    net = arch.Model(args)
    if key == PYTHIA:
        # MLX-LM's GPT-NeoX uses approximate GELU. Pythia specifies exact GELU.
        class PythiaMLP(gpt_neox.MLP):
            def __call__(self, x):
                return self.dense_4h_to_h(nn.gelu(self.dense_h_to_4h(x)))

        for layer in net.layers:
            layer.mlp = PythiaMLP(args)

    # Use the same bytes we hashed. Ignore all unlisted local files.
    weights = net.sanitize(mx.load(io.BytesIO(files["model.safetensors"]), format="safetensors"))
    if sum(w.size for w in weights.values()) != info["params"]:
        raise ValueError("Unexpected parameter count")
    net.load_weights([(k, w.astype(mx.float16)) for k, w in weights.items()], strict=True)
    net.eval()
    mx.eval(net.parameters())
    return net, tok, eos, info


def _prompt(tok, text):
    ids = tok.encode(text, add_special_tokens=False).ids
    if not ids or len(ids) + CAP > CONTEXT:
        raise ValueError("Prompt outside matched context budget")
    return ids


def _completion(tok, eos, steps):
    tokens = []
    for token, _ in steps:
        if token == eos:
            break
        tokens.append(token)
        if len(tokens) == CAP:
            break
    else:
        raise ValueError("Incomplete generation")
    stopped = len(tokens) < CAP
    return dict(answer=tok.decode(tokens, skip_special_tokens=False), route="language",
                generation_tokens=len(tokens) + int(stopped),
                finish_reason="stop" if stopped else "length")


def run(requests, key):
    if (key not in REPOS or not isinstance(requests, list) or not requests
            or any(not isinstance(r, dict) or set(r) != {"id", "prompt"}
                   or type(r["id"]) not in (str, int) or not isinstance(r["prompt"], str)
                   for r in requests)
            or len({r["id"] for r in requests}) != len(requests)):
        raise ValueError("Expected a base model and unique prompt-only requests")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    planner = Planner("eco")
    with model_session("benchmark", planner=planner):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        from mlx_lm.generate import generate_step
        net, tok, eos, info = _load(key, mx)
        rows = []
        for i, item in enumerate(requests):
            if i % 32 == 0:
                planner.before_load()
            plan = planner(CAP).check()
            if plan.max_tokens < CAP:
                raise RuntimeError("Insufficient generation budget")
            ids = _prompt(tok, item["prompt"])
            steps = generate_step(mx.array(ids), net, max_tokens=CAP,
                                  prefill_step_size=plan.prefill_step_size)
            rows.append(dict(id=item["id"], prompt_tokens=len(ids), **_completion(tok, eos, steps)))
            if (i + 1) % 50 == 0:
                print(key, i + 1, "of", len(requests), file=sys.stderr, flush=True)
        return dict(model=key, cases=rows, provenance=info)


if __name__ == "__main__":
    json.dump(run(json.load(sys.stdin), sys.argv[1]), sys.stdout)
