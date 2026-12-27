"""Bind the selected Axiom language weights to the original 3.7 prompt encoder."""
import json
import math
from pathlib import Path
from evals.nano12_controls import save
from model.nano11.sources import digest
from model.nano36.runtime import probe
from . import prepare, train, learning

PIN = prepare.HERE/"candidate.json"


def read(path):
    return json.loads(path.read_text())


def validate(fit,proof,inputs):
    key = learning.choose(fit["arms"])
    selected = fit["arms"][key]
    if (key!=fit["selected"] or proof["match"] is not True or proof["first"]!=digest(train.PIN)
            or set(proof)!=set(selected)|{"match","first"}
            or any(proof[k]!=v for k,v in selected.items() if k!="metrics")):
        raise ValueError("Unmatched fit")
    if set(inputs["groups"])!=set(prepare.MIX):
        raise ValueError("Incomplete data")
    for name,row in inputs["groups"].items():
        n = prepare.BUDGET*prepare.MIX[name]//100
        if not n<=row["targets"]<n+385 or not 0<=row["answer_targets"]<=row["targets"]:
            raise ValueError("Wrong budget")
    for arm,record in fit["arms"].items():
        size = 74986116 if arm=="full" else 18692739
        if (record["parameters"]!=size or record["bytes"]<size*4 or record["weights"]==record["probe"]["weights"]
                or record["steps"]<=learning.STEPS or record["probe"]["steps"]!=learning.STEPS
                or record["curve"][-1]["step"]!=record["steps"]
                or record["curve"][-1]["targets"]!=record["targets"]
                or any(record[k]!=sum(r[k] for r in inputs["groups"].values())
                       for k in ("targets","answer_targets"))):
            raise ValueError("Incomplete fit")
        for stage in ("before","after"):
            m = record[stage]
            if (not math.isfinite(m["loss"]) or m["loss"]<=0 or
                any(type(m[k])!=int or not 0<=m[k]<=inputs["sizes"][k] for k in ("guard","tasks","article"))
                or not 0<=m["lost"]<=record["before"]["guard"]
                or not 0<=m["gained"]<=inputs["sizes"]["guard"]-record["before"]["guard"]
                or m["guard"]!=record["before"]["guard"]+m["gained"]-m["lost"]):
                raise ValueError("Bad development scores")
    return selected


def path(key):
    return train.FIT/key/"model.safetensors"


def identity():
    fit = read(train.PIN)
    arm = fit["selected"]
    record = validate(fit,read(train.PROOF),read(prepare.PIN))
    stamp = train.identity()
    if (stamp!=fit["identity"] or digest(path(arm))!=record["weights"]
            or path(arm).stat().st_size!=record["bytes"]
            or read(path(arm).with_name("record.json"))!=dict(identity=stamp,name=arm,arm=record)):
        raise ValueError("Changed selected checkpoint")
    shared = read(train.baseline.PIN)
    files = prepare.files([Path(__file__),prepare.HERE/"__main__.py",prepare.PIN,train.PIN,
                           train.PROOF, train.baseline.PIN,train.base.PIN,prepare.ROOT/"model/nano36/runtime.py"])
    return dict(weights=record["weights"],base=stamp["base"],baseline=stamp["baseline"],
                parent=stamp["baseline"],selected=arm,files=files,checkpoint_bytes=record["bytes"],
                shared_bytes=shared["checkpoint_bytes"]+shared["shared_bytes"],
                counts=dict(trained=record["parameters"],total=shared["counts"]["total"],
                            base=read(train.base.PIN)["counts"]["total"]))


def verify():
    obj = read(PIN)
    if (identity()!={k:v for k,v in obj.items() if k!="replay"} or len(obj["replay"])!=64):
        raise ValueError("Changed model or replay")
    return obj


def build(record,raw=False):
    from .network import Language
    arm = record["selected"]
    if raw:
        return Language(arm).restore(path(arm))
    net = train.baseline.load()
    net.base = Language(arm,net.base).restore(path(arm))
    if net.counts()["total"]!=record["counts"]["total"]:
        raise ValueError("Changed model dimensions")
    return net


def load(raw=False):
    stamp = verify()
    net = build(stamp,raw)
    if stamp!=verify():
        raise ValueError("Model changed during loading")
    return net


def load_base():
    return load(True)


def seal():
    from axiom_resources import model_session, Planner
    from model.nano.tokenizer import Tokenizer
    record = identity()
    rows = prepare.load()["train"]
    tok = Tokenizer()
    prompts = [tok.decode(row[2:int((row==prepare.ASSISTANT).argmax())])
               for row in rows if prepare.ASSISTANT in row]
    samples = [prompts[i*len(prompts)//9] for i in range(9)]
    with model_session("benchmark",planner=Planner("eco")):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        mx.set_memory_limit(7*1024**3)
        mx.set_cache_limit(512*1024**2)
        def check():
            return probe(mx,build(record),samples)
        first = check()
        if first!=check():
            raise ValueError("Replay differed")
    if identity()!=record:
        raise ValueError("Changed while sealing")
    if not PIN.exists():
        save(PIN,dict(record,replay=first))
    if verify()["replay"]!=first:
        raise ValueError("Greedy generations changed")
    print("Checked",record["counts"],record["weights"])


if __name__=="__main__":
    seal()
