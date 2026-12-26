"""Short same-data systems probe. Each fresh interpreter discards all weights on exit."""
from hashlib import sha256
from importlib.metadata import version
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
if __name__ == "__main__":
    sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from evals import public_worker
from model.nano11.sources import normal

SOURCE = ROOT / "model/nano"
REPORT = ROOT / "model/nano29/scale.json"
ARMS = {
    "65m": (65389057, [16384, 640, 10, 5, 12, 1728]),
    "156m": (156526849, [16384, 1024, 16, 8, 12, 2752]),
    "296m": (295749889, [16384, 1024, 16, 8, 24, 2752]),
}
FILES = {**public_worker.PINS,
         "engine.py": "d42a1a97ea466fc6ef205dc7ad9a4aba67b6b17c355525754dbcd910c2bd9c2a"}
BATCH, WIDTH = 4, 256
GOALS = {"prose": 32000, "text_dev": 4096}


def digest(value):
    return sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def stage(folder, key):
    """Import the original relative .model from a clean package with its own config."""
    package = folder / "nano_probe"
    package.mkdir()
    (package / "__init__.py").write_bytes(b"")
    for name, expected in FILES.items():
        (package / name).write_bytes(public_worker.verified(SOURCE / name, expected))
    params, config = ARMS[key]
    raw = (json.dumps(config, separators=(",", ":")) + "\n").encode()
    (package / "config.json").write_bytes(raw)
    return dict(params=params, config=config, config_sha256=sha256(raw).hexdigest())


def select(data, tok):
    """Keep the shortest whole-document prefix meeting each budget, in source order."""
    seen, rows, inputs = set(), {}, {}
    for key, minimum in GOALS.items():
        selected, encoded, count = [], [], 0
        for text in data[key]:
            canonical = normal(text)
            if not canonical or canonical in seen:
                raise ValueError("Repeated or empty document")
            seen.add(canonical)
            ids = tok.encode(text)
            if (not 1 <= len(ids) <= WIDTH - 2 or tok.decode(ids) != text
                    or any(not (0 <= i < 256 or 260 <= i < 16384) for i in ids)):
                raise ValueError("Invalid or incomplete Nano document")
            selected.append(text)
            encoded.append(ids)
            count += len(ids) + 1
            if count >= minimum:
                break
        if count < minimum:
            raise ValueError(f"Insufficient {key} targets")
        rows[key] = encoded
        inputs[key] = dict(documents=len(encoded), targets=count, bytes=sum(len(s.encode()) for s in selected),
                           text_sha256=digest(selected), tokens_sha256=digest(encoded))
    return rows, inputs


def batches(rows, bos, eos):
    """Each example is independent. Include its EOS, ignore every padded position."""
    import numpy as np
    for start in range(0, len(rows), BATCH):
        batch = np.full((BATCH, WIDTH), bos, dtype=np.int32)
        for i, ids in enumerate(rows[start:start + BATCH]):
            batch[i, 1:len(ids)+2] = [*ids, eos]
        mask = (batch[:, 1:] != bos).astype(np.float32)
        yield batch, mask, int(mask.sum())


def measure(groups, planner, step):
    """Target-weighted mean cross-entropy in nats, including the last partial batch."""
    start = time.perf_counter()
    total, count = 0., 0
    for i, (x, mask, n) in enumerate(groups):
        if i % 16 == 0:
            planner.before_load()
        value = step(i, x, mask)
        if not math.isfinite(value):
            raise ArithmeticError("Nonfinite cross-entropy")
        total += value * n
        count += n
    return dict(ce=total/count, targets=count, seconds=time.perf_counter()-start)


def fit(key, rows):
    from axiom_resources import Planner, model_session

    planner = Planner("eco")
    with model_session("training", planner=planner), tempfile.TemporaryDirectory() as tmp:
        info = stage(Path(tmp), key)
        sys.path.insert(0, tmp)
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        from nano_probe.engine import Engine, loss, rate
        from nano_probe.tokenizer import BOS, EOS

        train, dev = (list(batches(rows[name], BOS, EOS)) for name in GOALS)
        planner.before_load()
        mx.reset_peak_memory()
        start = time.perf_counter()
        engine = Engine()
        if engine.net.count() != info["params"] or engine.opt.step.item() != 0:
            raise ValueError("Wrong model size or starting optimizer state")

        def evaluate(i, x, mask):
            return loss(engine.net, mx.array(x), mx.array(mask)).item()

        def update(i, x, mask):
            return engine.step(x, mask, rate(i, len(train)))

        before = measure(dev, planner, evaluate)
        training = measure(train, planner, update)
        after = measure(dev, planner, evaluate)
        mx.synchronize()
        if engine.opt.step.item() != len(train):
            raise ValueError("Incomplete optimization")
        return dict(**info, steps=len(train), before=before, train=training, after=after,
                    dev_ce_change=after["ce"]-before["ce"], peak_bytes=mx.get_peak_memory(),
                    total_seconds=time.perf_counter()-start,
                    schedule_sha256=digest([rate(i, len(train)) for i in range(len(train))]))


def compare(rows, inputs):
    arms = {}
    packet = digest(rows)
    for key in ARMS:
        print("Starting scratch probe", key, file=sys.stderr, flush=True)
        try:
            run = subprocess.run([sys.executable, "-IB", __file__, "--arm", key, packet],
                                 input=json.dumps(rows), text=True, stdout=subprocess.PIPE,
                                 timeout=600, check=True)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            return dict(arms=arms, failed=key, reason=type(exc).__name__,
                        returncode=getattr(exc, "returncode", None))
        record = json.loads(run.stdout)
        if (record["train"]["targets"] != inputs["prose"]["targets"]
                or any(record[k]["targets"] != inputs["text_dev"]["targets"] for k in ("before", "after"))
                or any(a["schedule_sha256"] != record["schedule_sha256"] for a in arms.values())):
            raise ValueError("Unmatched training or validation budgets")
        arms[key] = record
        print(key, json.dumps(record), file=sys.stderr, flush=True)
    return dict(arms=arms, failed=None)


def main():
    from evals.nano12_controls import save
    from model.nano29 import prepare

    if REPORT.exists():
        raise FileExistsError(REPORT)

    def hashes():
        return {p.name: sha256(p.read_bytes()).hexdigest()
                for p in (Path(__file__), Path(prepare.__file__), prepare.PIN)}

    stamp = hashes()
    for name, expected in FILES.items():
        public_worker.verified(SOURCE / name, expected)
    from model.nano.tokenizer import Tokenizer
    rows, inputs = select(prepare.read(), Tokenizer())
    report = compare(rows, inputs)
    if stamp != hashes():
        raise ValueError("Changed scaling protocol or input pin")
    save(REPORT, dict(**report, inputs=inputs, files={**stamp, **FILES}, seed=1001,
                      batch=BATCH, width=WIDTH, optimizer="Nano AdamW", device="gpu",
                      precision="fp16 with fp32 master parameters", mlx=version("mlx"),
                      tokenizers=version("tokenizers"), targets_include_eos=True))
    if report["failed"]:
        raise SystemExit(f"Probe stopped at {report['failed']}. Partial results in {REPORT}")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        main()
    elif len(sys.argv) == 4 and sys.argv[1] == "--arm" and sys.argv[2] in ARMS:
        payload = json.load(sys.stdin)
        if set(payload) != set(GOALS) or digest(payload) != sys.argv[3]:
            raise ValueError("Changed training packet")
        json.dump(fit(sys.argv[2], payload), sys.stdout, allow_nan=False)
    else:
        raise SystemExit("Run python -m model.nano_lab.scale")
