"""Train a bounded candidate on a prepared, hash-verified dialogue and code mix."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import sys
import time
from types import SimpleNamespace

from dialogue import ARCHIVE, BRIDGE, METADATA, REPO, SUPPORT, bridge_sample, destination, digest, verify, evaluate

SEED = 2601
BLOCK = (["human_multi"] * 3 + ["human"] * 2 + ["everyday"] * 4
         + ["dialogue_multi"] * 3 + ["code"] * 5 + ["authored"] * 2 + ["paired"])
MAX_SECONDS = 1200


def manifest_and_checkpoint(args):
    for name, sha in SUPPORT.items():
        verify(ARCHIVE / name, sha)
    verify(args.checkpoint / "meta.json", METADATA)
    verify(args.bridge, BRIDGE)
    metadata = json.loads((args.checkpoint / "meta.json").read_text())
    verify(args.checkpoint / "model.safetensors", metadata["sha256"])
    for name in ("model.py", "tokenizer.py", "vocab.json", "config.json", "engine.py"):
        verify(ARCHIVE / name, metadata["spec"]["hashes"][name])
    manifest_path = args.data / "manifest.json"
    manifest_hash = digest(manifest_path)
    if manifest_hash != args.manifest_sha256:
        raise ValueError("Dataset manifest hash mismatch")
    manifest = json.loads(manifest_path.read_text())
    if manifest["vocabulary_sha256"] != metadata["spec"]["hashes"]["vocab.json"]:
        raise ValueError("Dataset vocabulary differs from checkpoint")
    for split in ("train", "dev"):
        verify(args.data / f"{split}.jsonl", manifest[split]["sha256"])
    return metadata, manifest, manifest_hash


def run(args):
    target = destination(REPO, args.run)
    metadata, manifest, manifest_hash = manifest_and_checkpoint(args)
    if not args.train:
        print("Verified input hashes; no training started.", manifest_hash)
        return
    sys.path.insert(0, str(ARCHIVE))
    import train24 as api
    from mlx.utils import tree_map

    rows = {split: api.read(args.data / f"{split}.jsonl") for split in ("train", "dev")}
    train, dev = rows["train"], rows["dev"]
    for split in rows:
        if {key: len(value) for key, value in rows[split].items()} != manifest[split]["counts"]:
            raise ValueError(f"Counts differ in {split}")
    groups = lambda data: {row["group"] for subset in data.values() for row in subset}
    if groups(train) & groups(dev):
        raise ValueError("Training and development groups overlap")
    if set(train) != {"human", "everyday", "dialogue", "code", "authored", "paired"}:
        raise ValueError("Training categories differ from the expected mixture")
    gate = api.Governor(timeout=60, sample=bridge_sample(args.bridge))
    started = time.monotonic()
    deadline = started + MAX_SECONDS
    sample_after = 0.0

    def ready():
        nonlocal sample_after
        if not gate.wait(lambda: time.monotonic() >= deadline):
            raise RuntimeError("Training paused by system governor or time limit")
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
    mx = api.mx
    api.limits()
    mx.set_default_device(mx.gpu)
    net = api.Decoder("fp16")
    net.load_weights(str(args.checkpoint / "model.safetensors"))
    mx.eval(net.parameters())
    baseline = evaluate(net, dev, ready, api)
    print("baseline", json.dumps(baseline), flush=True)
    opt = api.optim.AdamW(learning_rate=8e-6, betas=[.9, .95], weight_decay=.01)
    opt.init(net.trainable_parameters())
    state = [net.state, opt.state]
    grad = api.nn.value_and_grad(net, lambda m, x, w, p: api.objective(m, x, w, p, .85) * 32)

    def update(x, w, p):
        value, grads = grad(net, x, w, p)
        grads, norm = api.optim.clip_grad_norm(tree_map(lambda a: a / 32, grads), 1.)
        opt.update(net, grads)
        return value / 32, norm

    step = mx.compile(update, inputs=state, outputs=state)
    rng = random.Random(SEED)
    pools = {}
    for category, group_rows in train.items():
        pools[category] = {}
        for row in group_rows:
            pools[category].setdefault(row["group"], []).append(row)
    for category in ("human", "dialogue"):
        pools[category + "_multi"] = {
            key: [row for row in group if row["ids"].count(api.USER) > 1]
            for key, group in pools[category].items()
            if any(row["ids"].count(api.USER) > 1 for row in group)
        }
        if not pools[category + "_multi"]:
            raise ValueError(f"No multi-turn {category} groups")
    remaining = {category: [] for category in pools}
    draws = Counter()
    for i in range(1, args.steps + 1):
        if (i - 1) % 20 == 0:
            order = BLOCK.copy()
            rng.shuffle(order)
        category = order[(i - 1) % 20]
        if not remaining[category]:
            remaining[category] = list(pools[category])
            rng.shuffle(remaining[category])
        group = remaining[category].pop()
        row = rng.choice(pools[category][group])
        ready()
        value, norm = step(*api.paired_tensors(row))
        mx.eval(value, norm, net.parameters(), opt.state)
        if not math.isfinite(value.item() + norm.item()):
            raise ArithmeticError("Non-finite update")
        draws[category] += 1
        if i % 100 == 0:
            print("step", i, "loss", value.item(), flush=True)
    final = evaluate(net, dev, ready, api)
    current_meta, _, current_hash = manifest_and_checkpoint(args)
    if current_hash != manifest_hash or current_meta != metadata:
        raise ValueError("Inputs changed during training")
    report = dict(parent=metadata["sha256"], parent_meta=METADATA,
                  manifest_sha256=manifest_hash, source=digest(Path(__file__)),
                  support=SUPPORT, bridge=BRIDGE, seed=SEED,
                  learning_rate=8e-6, preference_weight=.85, steps=args.steps,
                  draws=dict(draws), baseline=baseline, final=final,
                  pauses=gate.pauses, elapsed=time.monotonic() - started,
                  peak_mib=mx.get_peak_memory() / 2**20)
    ready()
    target.parent.mkdir(mode=0o700, exist_ok=True)
    destination(REPO, args.run)
    api.publish(target, SimpleNamespace(net=net, opt=opt),
                dict(metadata, experiment="diverse-dialogue-code", diverse_training=report))
    print("candidate", target, json.dumps(final), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "data", "bridge"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True, help="expected prepared dataset manifest hash")
    parser.add_argument("--run", required=True)
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--train", action="store_true")
    args = parser.parse_args()
    if not 20 <= args.steps <= 1200 or args.steps % 20:
        parser.error("steps must be a multiple of 20 between 20 and 1200")
    try:
        run(args)
    except (ValueError, OSError, ArithmeticError, RuntimeError, ImportError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
