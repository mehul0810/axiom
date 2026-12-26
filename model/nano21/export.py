"""Recount the fit and package a new opt-in experiment without promoting it."""
from importlib.metadata import version
import json
from pathlib import Path
import shutil
import tempfile

from evals import nano21_worker, public_worker
from evals.nano12_controls import save
from model.nano11.sources import digest
from model.nano.tokenizer import ASSISTANT, Tokenizer
from model.nano20 import pretrain
from .reserve import reviewed
from . import apple, prepare, runtime, train


def screen(blocks, held, tok):
    """Recheck the actual selected records, including all plain-text batches."""
    for stage in blocks:
        for make, group in stage:
            for row in group:
                end = -1 if make is pretrain.batch else row.tolist().index(ASSISTANT)
                start = 1 if make is pretrain.batch else 2
                text = tok.decode(row[start:end].tolist())
                if reviewed(text) or held.matches(text):
                    raise ValueError("Reserved text in selected training data")


def verify_arm(name, factory):
    folder = train.RUN/name
    record = json.loads((folder/"meta.json").read_text())
    blocks, data = factory()
    screen(blocks, train.reserve(), Tokenizer())
    if (record["source"] != train.source() or record["arm"] != name or record["data"] != data
            or record["mlx"] != version("mlx")):
        raise ValueError("Changed data source, schedule, parent or environment")
    paths = (folder/"stage1.safetensors", folder/runtime.WEIGHTS)
    for path, stage, groups, budget in zip(paths, record["stages"], blocks, train.BUDGET, strict=True):
        if (digest(path)!=stage["sha256"] or len(groups)!=stage["updates"] or stage["targets"]!=budget
                or sum(int(make(batch)[1].sum()) for make,batch in groups)!=budget):
            raise ValueError("Unverified checkpoint or prediction budget")
    return record


def main():
    old = apple.verify_previous()
    arms = {name:verify_arm(name, factory) for name, factory in
            zip(train.ARMS,(train.control, train.revised), strict=True)}
    weights = arms["revised"]["stages"][-1]["sha256"]
    if weights == arms["control"]["stages"][-1]["sha256"]:
        raise ValueError("Revised arm is the control")
    previous = [old["training"]["prose"]["fit"]["sha256"],old["package"]["files"][runtime.WEIGHTS]]
    _, manifest = prepare.read()
    evals = Path(nano21_worker.__file__).parent
    files = ("nano21.py", "nano21_collect.py", "nano21_controls.py", "nano21_controls.json",
             "nano21_language.py", "unseen21.py", "unseen19.py", "unseen20.py", "nano20_results.json",
             "holdout18_code.py", "public.py", "nano20.py")
    pin = dict(arms=arms, lessons=manifest, weights=weights, raw=runtime.sources(True),
               assessment={f:digest(evals/f) for f in files},
               integrated=runtime.sources(False), worker=digest(Path(nano21_worker.__file__)),
               control_reproduced=[s["sha256"] for s in arms["control"]["stages"]]==previous,
               mlx=version("mlx"), context=public_worker.CONTEXT, max_tokens=public_worker.CAP)
    if runtime.PIN.exists() and json.loads(runtime.PIN.read_text())!=pin:
        raise ValueError("Refusing to replace the frozen experiment")
    if not runtime.EXPORT.exists():
        with tempfile.TemporaryDirectory(dir=train.RUN) as tmp:
            dest = Path(tmp)/"package"
            dest.mkdir()
            shutil.copyfile(train.RUN/"revised"/train.WEIGHTS, dest/runtime.WEIGHTS)
            if digest(dest/runtime.WEIGHTS)!=weights:
                raise ValueError("Export changed weights")
            dest.rename(runtime.EXPORT)
    if digest(runtime.EXPORT/runtime.WEIGHTS)!=weights:
        raise FileExistsError(runtime.EXPORT)
    if not runtime.PIN.exists():
        save(runtime.PIN, pin)
    if nano21_worker.checked()!=pin:
        raise ValueError("Installed model no longer matches")
    print(weights, "bit-identical control", pin["control_reproduced"])


if __name__ == "__main__":
    main()
