"""Two small continuations of the pinned 2.1 generator. No installation or promotion."""
from importlib.metadata import version
import json
from pathlib import Path
from random import Random
import shutil
import tempfile
import time

from axiom_resources import Planner, model_session
from evals import nano22_controls as controls
from evals.nano12_controls import save
from model.nano.tokenizer import Tokenizer
from model.nano11.sources import digest
from model.nano16.language_data import masked
from model.nano19 import train as schedule
from model.nano20 import pretrain
from model.nano21 import runtime
from model.nano_lab import engine
from . import prepare as data

PEAK = 0.00002
SEED = 2204
PIN = data.HERE/"fits.json"


def identity():
    parent = runtime.verify(raw=True)
    return dict(mlx=version("mlx"),parent=parent["weights"],parent_pin=digest(runtime.PIN),
                implementation={str(p.relative_to(data.ROOT)):digest(p) for p in (Path(__file__),Path(schedule.__file__),
                    Path(engine.__file__),Path(pretrain.__file__),Path(controls.__file__),controls.PINS,
                    data.ROOT/"model/nano/engine.py",data.ROOT/"model/nano16/language_data.py",
                    data.ROOT/"model/nano_lab/encoding.py")},
                inputs=digest(data.DATA/"manifest.json"),peak=PEAK,seed=SEED)


def batches(groups,dev):
    # Bucket by actual length, cap padded work and randomize the update order.
    rows = data.validate(groups,dev,Tokenizer())
    blocks = []
    for batch in pretrain.groups(rows,SEED):
        width = 32*((max(map(len,batch))+31)//32)
        size = min(24,6144//width)
        blocks.extend(batch[i:i+size] for i in range(0,len(batch),size))
    Random(SEED).shuffle(blocks)
    return blocks


def fit(mx,planner,arm,blocks,identity):
    trainer = engine.Projected()
    trainer.net.load_weights(str(runtime.EXPORT/runtime.WEIGHTS),strict=True)
    original = pretrain.state(mx,trainer.net)
    total = 0
    start = time.monotonic()
    for step,block in enumerate(blocks,1):
        if step%16==1:
            planner.before_load()
        rows,mask = masked(block)
        total += int(mask.sum())
        loss = trainer.step(rows,mask,schedule.rate(step,len(blocks))*PEAK/schedule.PEAK)
        if step%100==0 or step in (1,len(blocks)):
            print(arm,step,len(blocks),total,round(loss,5),flush=True)
    elapsed = time.monotonic()-start
    if trainer.opt.step.item()!=len(blocks) or total!=sum(data.BUDGET.values()):
        raise ValueError("Incomplete run")
    with tempfile.TemporaryDirectory(dir=data.RUN) as tmp:
        folder = Path(tmp)/arm
        folder.mkdir()
        sha = pretrain.checkpoint(mx,trainer.net,original,folder/runtime.WEIGHTS)
        record = dict(identity=identity,arm=arm,updates=len(blocks),targets=total,seconds=elapsed,sha256=sha)
        save(folder/"fit.json",record)
        folder.rename(data.RUN/arm)


def check(arm,expected,blocks):
    folder = data.RUN/arm
    record = json.loads((folder/"fit.json").read_text())
    total = sum(int(masked(batch)[1].sum()) for batch in blocks)
    if (record["identity"]!=expected or record["arm"]!=arm or record["updates"]!=len(blocks)
            or total!=sum(data.BUDGET.values()) or record["targets"]!=total
            or record["sha256"]!=digest(folder/runtime.WEIGHTS)):
        raise ValueError("Checkpoint, source or budget mismatch")
    return {k:v for k,v in record.items() if k!="identity"}


def audit(*, train=False):
    records,manifest = data.read()
    expected = identity()
    controls.read()
    if expected["mlx"]!="0.33.0":
        raise ValueError("Use the same MLX as the parent")
    if train and (PIN.exists() or shutil.disk_usage(data.RUN).free < 3*1024**3):
        raise RuntimeError("Completed fits exist or insufficient space")
    runs = {}
    for arm in data.ARMS:
        groups = records["arms"][arm]
        if data.summarize(groups,Tokenizer())!=manifest["summary"][arm]:
            raise ValueError("Selected records changed")
        blocks = batches(groups,records["dev"])
        if train and not (data.RUN/arm).exists():
            planner = Planner("eco")
            with model_session("training",planner=planner):
                import mlx.core as mx
                mx.set_default_device(mx.gpu)
                fit(mx,planner,arm,blocks,expected)
        runs[arm] = check(arm,expected,blocks)
    if (identity()!=expected or data.read()[1]!=manifest
            or len({expected["parent"],*(v["sha256"] for v in runs.values())})!=3):
        raise ValueError("Duplicate weights or changing experiment")
    record = dict(identity=expected,data=manifest,arms=runs)
    if train:
        save(PIN,record)
    if json.loads(PIN.read_text())!=record:
        raise ValueError("Incomplete or changed experiment")
    return record


if __name__=="__main__":
    print(audit(train=True)["arms"])
