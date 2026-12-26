"""One raw model per isolated interpreter. No routing, history, tools or adapters."""
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import re
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / "local"
CONTEXT = 2048
CAP = 384
NANO = "axiom-nano-1.0"
NANO11 = "axiom-nano-1.1"
LAB = ("nano-dense", "nano-projected")
NANO_VERSIONS = {NANO: "1.0", NANO11: "1.1", LAB[0]: "grounding/dense/export",
                 LAB[1]: "grounding/projected/export"}
NANO10_SHA256 = "5760b146630aa01c2e4ba35714e0accfa8b13d15d69977b26e1954fa9cc2121e"
MODELS = ("axiom65", "axiom156", "qwen35-4b")
# From archive/scratch-experiments model/pilot_evaluation and the two
# matched post-supervision checkpoints. Never import an arbitrary model path.
PINS = {
    "model.py": "0a3379175a6c75939185b826d6a860d92f40ff8136ca121a5a4e6c58994b1434",
    "tokenizer.py": "3e4ec54dd662b3cd2f3ef7e952de6726ddf4d8ae2d0bec6680008ab587797615",
    "vocab.json": "5b563e5dd8cec4690ff9ef33830c5cc7040b57bac40666c9b8c62dcbe0820ab8",
}
CHECKPOINTS = {
    "axiom65": (65389057, "32a4a1f86338eb88c3918424b79a892122b3f0b7139e10088d4bc76a48f71ef8",
                "5f0de342c83d0426963170a7dcc48b1088959e8210e248370a9cd586b6b77187"),
    "axiom156": (156526849, "d5fceef82033e9397c519ce14359876839f4f6d3a220c4e19bb9f7b80e9343b8",
                 "b282ae3683cc379eceab12d4391ceca3cb8951d0d3022d7d80306b9e4224bbed"),
}


def verified(path, sha):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != sha:
        raise ValueError(f"Unexpected file digest: {path.name}")
    return data


def nano_weights(digest, key=NANO):
    if key not in NANO_VERSIONS:
        raise ValueError("Unknown Nano version")
    if not digest or not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError("Nano requires the expected lowercase SHA-256")
    if key == NANO11 and digest in (NANO10_SHA256, CHECKPOINTS["axiom65"][1]):
        raise ValueError("Nano 1.1 cannot reuse baseline weights")
    return verified(LOCAL / "nano" / NANO_VERSIONS[key] / "model.safetensors", digest)


def axiom(key, stage, mx, nano=None):
    pilot = "axiom65" if key in NANO_VERSIONS else key
    params, digest, config = CHECKPOINTS[pilot]
    size = pilot.removeprefix("axiom")
    runtime = ROOT / "model/nano" if key in NANO_VERSIONS else LOCAL / "pilot-variants" / (size + "m")
    files = dict(PINS, **{"config.json": config})
    for name, sha in files.items():
        (stage / name).write_bytes(verified(runtime / name, sha))
    if key in NANO_VERSIONS:
        # A training export may be replaced while a comparison is running.
        digest = nano
        weights = stage / "model.safetensors"
        weights.write_bytes(nano_weights(digest, key))
    else:
        weights = LOCAL / ("pilot" + size) / "foundation/model.safetensors"
        with weights.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Wrong {key} checkpoint")
    sys.path.insert(0, str(stage))
    from model import Decoder
    from tokenizer import ASSISTANT, BOS, EOS, USER, Tokenizer

    net = Decoder("fp16")
    net.load_weights(str(weights), strict=True)
    net.eval()
    mx.eval(net.parameters())
    if net.count() != params:
        raise ValueError("Axiom parameter count mismatch")
    tok = Tokenizer()

    def generate(row):
        start = time.perf_counter()
        ids = [BOS, USER, *tok.encode(row["prompt"]), ASSISTANT]
        if len(ids) + CAP > CONTEXT:
            raise ValueError(f"Context exceeded: {row['id']}")
        tokens, cache = [], None
        inputs = ids
        finish = "length"
        for step in range(CAP):
            logits, cache = net(mx.array([inputs]), cache, only_last=True)
            token = int(mx.argmax(logits[0, 0]).item())
            if token in (BOS, EOS, USER, ASSISTANT):
                finish = "stop"
                break
            tokens.append(token)
            inputs = [token]
        return dict(id=row["id"], answer=tok.decode(tokens), finish_reason=finish,
                    prompt_tokens=len(ids), generation_tokens=step + 1, seconds=time.perf_counter()-start)

    return generate, dict(weights=digest, params=params, precision="fp16", runtime=files)


def reference(mx):
    from axiom_models import resolve_model_path, check_snapshot
    from model.qwen_eval.run import measure
    from mlx_lm import load, stream_generate
    key, path, spec = resolve_model_path("qwen35-4b", capability="chat")
    if key != "qwen35-4b" or not spec.get("pinned_eval") or not spec.get("revision"):
        raise ValueError("Expected pinned external reference")
    if spec["max_context"] < CONTEXT:
        raise ValueError("Reference context is below the shared budget")
    check_snapshot(path, spec)
    net, tokenizer = load(str(path), lazy=False, trust_remote_code=False,
                          tokenizer_config={"trust_remote_code": False, "local_files_only": True})

    mx.eval(net.parameters())
    mx.synchronize()

    def generate(row):
        return measure(dict(row, history=[]), net, tokenizer, mx, stream_generate, CAP)

    return generate, dict(revision=spec["revision"], precision="4bit", mlx_lm=version("mlx-lm"))


def run(key, prompts, nano=None):
    if (key not in MODELS and key not in NANO_VERSIONS) or (key in NANO_VERSIONS) != bool(nano):
        raise ValueError("Unknown benchmark model")
    sys.path[:0] = [str(ROOT), str(ROOT / "src")]
    from axiom_resources import Planner, model_session
    planner = Planner("eco")
    with model_session("benchmark", planner=planner), tempfile.TemporaryDirectory() as tmp:
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        generate, info = reference(mx) if key == MODELS[-1] else axiom(key, Path(tmp), mx, nano)
        rows = []
        for row in prompts:
            if planner(CAP).check().max_tokens < CAP:
                raise RuntimeError("Insufficient runtime budget for matched generation")
            rows.append(generate(row))
        return dict(model=key, provenance=info, mlx=version("mlx"), cases=rows)


if __name__ == "__main__":
    json.dump(run(sys.argv[1], json.load(sys.stdin), *sys.argv[2:]), sys.stdout)
