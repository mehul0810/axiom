"""A bounded, opt-in Axiom v2.4 decoder experiment. Default mode only verifies inputs."""
import argparse
import ctypes
import hashlib
import json
import math
from pathlib import Path
import random
import re
import shutil
import sys
import time
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[2]
ARCHIVE = REPO / "model" / "v2.4"
SEED = 2501
BLOCK = ("human",) * 8 + ("curated",) * 5 + ("code",) * 5 + ("paired",) * 2
LR = 8e-6
PREFERENCE = 0.85
SUPPORT = {
    "train24.py": "42b111f412163f6696fafd0a7040c7e9da4835a5e13b87c00e125a9d3243891f",
    "checkpoint.py": "1a3369c7a5b6b9af5d9f22d858afc3b801a33b7c68b54a765d2a284faa1cec0b",
    "governor.py": "3379c6178721215314d2181c4f1a9accb061d2c58f242eae95aa0bae180b70f7",
    "train.py": "1438a9fe4c84c6c6fc8399e039f312350468db0ede430f0c562281dc87a34bdf",
}
MANIFEST = "5ce7031ee782254f3e9e1b106a56bbf63dade382306751a5cd22ff6fe5257404"
METADATA = "5f1a2e2a0d296183cc78a5f1a6456aa2b81e9096e8bc5b89329b386263336756"
BRIDGE = "649ccc4bd1bf55cd630772ce0941497f15a30ad5f7c3571bbc9c42296e8bc6a0"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(path, expected):
    if not path.is_file() or digest(path) != expected:
        raise ValueError(f"Missing or mismatched input: {path}")


def destination(repo, name):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,47}", name):
        raise ValueError("Choose a short alphanumeric run name, optionally with '-' or '_'.")
    local = repo / "local"
    target = local / name
    if local.is_symlink() or target.is_symlink() or target.exists():
        raise ValueError("Require a real local directory and a new, unused run name.")
    return target


def inputs(args):
    manifest = ARCHIVE / "data24.json"
    for name, sha in SUPPORT.items():
        verify(ARCHIVE / name, sha)
    verify(manifest, MANIFEST)
    verify(args.data / "data24.json", MANIFEST)
    verify(args.bridge, BRIDGE)
    verify(args.checkpoint / "meta.json", METADATA)
    meta = json.loads((args.checkpoint / "meta.json").read_text())
    verify(args.checkpoint / "model.safetensors", meta["sha256"])
    for name in ("model.py", "tokenizer.py", "vocab.json", "config.json", "engine.py"):
        verify(ARCHIVE / name, meta["spec"]["hashes"][name])
    pin = json.loads(manifest.read_text())
    for name in ("train", "dev"):
        if pin[name]["sha256"] != meta["sft24"][name + "_sha256"]:
            raise ValueError("Dataset lineage differs from base checkpoint.")
        verify(args.data / (name + ".jsonl"), pin[name]["sha256"])
    return meta, pin


def schedule(steps):
    if not 20 <= steps <= 200 or steps % 20:
        raise ValueError("Use a multiple of 20 from 20 through 200.")
    rng = random.Random(SEED)
    order = []
    for _ in range(steps // 20):
        block = list(BLOCK)
        rng.shuffle(block)
        order.extend(block)
    return order


def bridge_sample(path):
    # The archived governor assumes a sibling v1.3 checkout. Inject the same
    # native sample ABI explicitly, retaining its pressure and cooldown policy.
    path = path.resolve(strict=True)
    verify(path, BRIDGE)
    read = ctypes.CDLL(str(path)).ax_sample
    read.argtypes = [ctypes.POINTER(ctypes.c_double)]
    read.restype = ctypes.c_int32

    def sample():
        load = ctypes.c_double()
        flags = read(ctypes.byref(load))
        if flags < 0 or not math.isfinite(load.value) or load.value < 0:
            raise OSError("Invalid pressure or load sample")
        return flags, load.value

    return sample


def evaluate(net, dev, ready, api):
    metrics = {}
    for source, rows in sorted(dev.items()):
        total = count = 0
        pairs = {}
        for row in rows:
            ready()
            x, w, _ = api.paired_tensors(row)
            good, wrong = api.answer_losses(net, x, w).tolist()
            if not math.isfinite(good + wrong):
                raise ArithmeticError("Non-finite validation loss")
            tokens = int(w[0].sum().item())
            total += good * tokens
            count += tokens
            if source == "paired":
                pairs.setdefault(row["group"], []).append(good < wrong)
        metrics[source] = total / count
        if pairs:
            if any(len(values) != 2 for values in pairs.values()):
                raise ValueError("Incomplete development pair")
            metrics["paired_correct"] = sum(sum(v) for v in pairs.values())
            metrics["both_correct"] = sum(all(v) for v in pairs.values())
            metrics["pair_groups"] = len(pairs)
    return metrics


def train(args, target, order, meta, manifest):
    sys.path.insert(0, str(ARCHIVE))
    import train24 as api
    from mlx.utils import tree_map

    mx = api.mx
    train_rows = api.read(args.data / "train.jsonl")
    dev = api.read(args.data / "dev.jsonl")
    for split, rows in (("train", train_rows), ("dev", dev)):
        if {k: len(v) for k, v in rows.items()} != manifest[split]["counts"]:
            raise ValueError(f"Incorrect row counts in {split}")
    groups = lambda pool: {r["group"] for rows in pool.values() for r in rows}
    if groups(train_rows) & groups(dev):
        raise ValueError("Overlapping train and dev groups")

    gate = api.Governor(timeout=60, sample=bridge_sample(args.bridge))
    started = time.monotonic()
    deadline = started + 600
    sample_after = 0.0

    def ready():
        nonlocal sample_after
        if not gate.wait(lambda: time.monotonic() >= deadline):
            raise RuntimeError(f"Stopped by governor or time limit: {gate.status()}")
        if not gate.status().get("metal_available"):
            raise RuntimeError("Metal unavailable")
        now = time.monotonic()
        if now >= sample_after:
            if not api.mains():
                raise RuntimeError("AC power required")
            if shutil.disk_usage(REPO).free < 4 * 2**30:
                raise RuntimeError("At least 4 GiB free space required")
            sample_after = now + 1

    ready()
    api.limits()
    mx.set_default_device(mx.gpu)
    net = api.Decoder("fp16")
    net.load_weights(str(args.checkpoint / "model.safetensors"))
    mx.eval(net.parameters())
    baseline = evaluate(net, dev, ready, api)
    print("baseline", json.dumps(baseline), flush=True)
    opt = api.optim.AdamW(learning_rate=LR, betas=[.9, .95], weight_decay=.01)
    opt.init(net.trainable_parameters())
    state = [net.state, opt.state]
    grad = api.nn.value_and_grad(net, lambda m, x, w, p: api.objective(m, x, w, p, PREFERENCE) * 32)

    def update(x, w, p):
        value, grads = grad(net, x, w, p)
        grads, norm = api.optim.clip_grad_norm(tree_map(lambda a: a / 32, grads), 1.)
        opt.update(net, grads)
        return value / 32, norm

    step = mx.compile(update, inputs=state, outputs=state)
    rng = random.Random(SEED + 1)
    for i, source in enumerate(order, 1):
        ready()
        row = rng.choice(train_rows[source])
        value, norm = step(*api.paired_tensors(row))
        mx.eval(value, norm, net.parameters(), opt.state)
        if not math.isfinite(value.item() + norm.item()):
            raise ArithmeticError("Non-finite update")
        if i % 20 == 0:
            print("step", i, "loss", value.item(), flush=True)
    final = evaluate(net, dev, ready, api)
    inputs(args)
    report = dict(parent=meta["sha256"], parent_meta=METADATA, manifest=manifest,
                  source=digest(Path(__file__)), support=SUPPORT,
                  bridge=BRIDGE, seed=SEED, learning_rate=LR, preference_weight=PREFERENCE,
                  steps=len(order), draws={k: order.count(k) for k in sorted(set(order))},
                  baseline=baseline, final=final, pauses=gate.pauses,
                  elapsed=time.monotonic() - started, peak_mib=mx.get_peak_memory() / 2**20)
    ready()
    target.parent.mkdir(mode=0o700, exist_ok=True)
    destination(REPO, args.run)
    api.publish(target, SimpleNamespace(net=net, opt=opt),
                dict(meta, experiment="dialogue-code", dialogue_code=report))
    print("candidate", target, json.dumps(final))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "data", "bridge"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--train", action="store_true", help="Opt in to the bounded GPU run.")
    args = p.parse_args()
    order = schedule(args.steps)
    target = destination(REPO, args.run)
    meta, manifest = inputs(args)
    if args.train:
        train(args, target, order, meta, manifest)
    else:
        print("Inputs verified only. No training or export.", meta["sha256"], target)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, ArithmeticError, RuntimeError, ImportError) as exc:
        sys.exit(str(exc))
