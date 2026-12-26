"""Matched two-stage continuation. Never modify a previous checkpoint."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
from random import Random
import shutil
import tempfile
import time

from axiom_resources import Planner, model_session
from evals import unseen21
from model.nano.tokenizer import Tokenizer
from model.nano11.sources import digest, normal
from model.nano16.language_data import masked
from model.nano17.prepare import Exclusions
from model.nano20 import corpus, prepare as original, pretrain, runtime, train as recipe
from model.nano_lab import engine

HERE = Path(__file__).parent
RUN = corpus.RUN.with_name("experiment21")
BUDGET = (1352392, 636434)
ARMS = ("control", "revised")
WEIGHTS = "model.safetensors"


def reserve():
    prompts = {normal(r["prompt"]) for r in unseen21.cases()}
    if len(prompts) != 40 or prompts & corpus.screen().exact:
        raise ValueError("Incomplete transfer reserve")
    return Exclusions(prompts)


def source():
    paths = [Path(__file__), Path(unseen21.__file__), HERE/"review_exclusions.json", HERE/"reserve.py",
             Path(recipe.__file__), runtime.PIN, pretrain.parent.PIN]
    return {str(p.relative_to(HERE.parents[1])): digest(p) for p in paths}


def control():
    # Reproduce the exact order, learning rates and Adam reset of 2.0.
    prose, _, spec = corpus.load()
    turns, _, data = original.load()
    old = runtime.verify()["training"]
    if (spec != old["prose"]["data"] or data != old["lessons"]
            or old["code"] != digest(Path(recipe.__file__))):
        raise ValueError("Control has changed")
    held = reserve()
    tok = Tokenizer()
    if any(held.matches(tok.decode(row[1:-1].tolist())) for row in prose):
        raise ValueError("Reserved prose match")
    records = json.loads((original.DATA/"train.json").read_text())
    if any(held.matches(q) for _, q, _ in records):
        raise ValueError("Reserved turn match")
    from .reserve import reviewed
    if any(reviewed(q) for _, q, _ in records):
        raise ValueError("Review example entered the control")
    return ([(pretrain.batch, b) for b in pretrain.groups(prose, 2001)],
            recipe.blocks(turns, prose, 1)), digest(runtime.PIN)


def revised():
    from . import prepare
    stages, manifest = prepare.load()
    blocks = []
    for i, (prose, turns) in enumerate(stages):
        groups = []
        for make, rows in ((pretrain.batch, prose), (masked, turns)):
            for batch in pretrain.groups(rows, 2170+i):
                # Bound activation memory for long instructions.
                size = min(24, 6144 // (32*((max(map(len,batch))+31)//32)))
                if size < 1:
                    raise ValueError("Unbounded sequence")
                groups.extend((make, batch[j:j+size]) for j in range(0, len(batch), size))
        Random(2180+i).shuffle(groups)
        blocks.append(groups)
    return blocks, manifest


def step_rate(stage, step, steps):
    peak = (pretrain.PEAK, recipe.PEAK)[stage]
    horizon = steps if stage == 0 else recipe.EPOCHS*steps
    return pretrain.base.rate(step, horizon)*peak/pretrain.base.PEAK


def run_stage(mx, planner, blocks, stage, parent, folder):
    trainer = engine.Projected()
    net = trainer.net
    net.load_weights(str(parent), strict=True)
    original_state = pretrain.state(mx, net)
    targets = 0
    start = time.monotonic()
    for i, (make, rows) in enumerate(blocks, 1):
        if i % 20 == 1:
            planner.before_load()
        x, mask = make(rows)
        targets += int(mask.sum())
        loss = trainer.step(x, mask, step_rate(stage, i, len(blocks)))
        if i == 1 or i % 100 == 0 or i == len(blocks):
            print("stage", stage+1, i, "/", len(blocks), "targets", targets,
                  "loss", round(loss, 5), flush=True)
    elapsed = time.monotonic()-start
    if targets != BUDGET[stage] or trainer.opt.step.item() != len(blocks):
        raise ValueError("Incomplete schedule")
    path = folder/("stage1.safetensors" if stage == 0 else WEIGHTS)
    sha = pretrain.checkpoint(mx, net, original_state, path)
    return dict(targets=targets, updates=len(blocks), seconds=elapsed, sha256=sha)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=ARMS)
    arm = parser.parse_args().arm
    RUN.mkdir(exist_ok=True)
    if (RUN/arm).exists() or shutil.disk_usage(RUN).free < 3*1024**3:
        raise RuntimeError("Destination exists or insufficient checkpoint space")
    code = source()
    pin = pretrain.parent.verify()
    blocks, data = (control if arm=="control" else revised)()
    counts = tuple(sum(int(make(rows)[1].sum()) for make, rows in stage) for stage in blocks)
    if counts != BUDGET:
        raise ValueError(f"Unmatched budgets {counts}")
    print(arm, counts, list(map(len, blocks)), flush=True)
    seed = pretrain.parent.EXPORT/WEIGHTS
    planner = Planner("eco")
    with tempfile.TemporaryDirectory(dir=RUN) as tmp:
        folder = Path(tmp)/arm
        folder.mkdir()
        results = []
        with model_session("training", planner=planner):
            import mlx.core as mx
            mx.set_default_device(mx.gpu)
            for i, stage in enumerate(blocks):
                results.append(run_stage(mx, planner, stage, i, seed, folder))
                seed = folder/"stage1.safetensors"
        if code != source() or pretrain.parent.verify() != pin:
            raise ValueError("Trainer or parent changed")
        report = dict(arm=arm, stages=results, source=code, data=data, mlx=version("mlx"))
        (folder/"meta.json").write_text(json.dumps(report, indent=2, sort_keys=True)+"\n")
        folder.rename(RUN/arm)
        print(arm, results, flush=True)


if __name__ == "__main__":
    main()
