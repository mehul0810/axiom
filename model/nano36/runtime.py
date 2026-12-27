"""Bind the optional 3.6 decoder to an exactly repeated training run."""
from hashlib import sha256
import json
import math
from pathlib import Path

from evals.nano12_controls import save
from model.nano11.sources import digest
from . import decoder, prepare, train

PIN = prepare.HERE/"candidate.json"


def validate(record, proof, rows):
    full = record["full"]
    if (proof.get("match") is not True or any(full[k] != proof[k] for k in ("losses","weights","order"))
            or full["seed"] != prepare.SEED or len(full["curve"]) != train.EPOCHS
            or [s["seed"] for s in record["short"]] != list(train.SEEDS)
            or any(p["steps"] != train.STEPS for p in record["short"])):
        raise ValueError("Unmatched fit")
    per_pass = (rows+train.BATCH-1)//train.BATCH
    for i,entry in enumerate(full["curve"],1):
        if (entry["epoch"] != i or entry["steps"] != i*per_pass or not math.isfinite(entry["loss"])
                or entry["positions"] != full["curve"][0]["positions"]*i or entry["positions"] < rows*i):
            raise ValueError("Wrong training schedule")
    if full["steps"] != per_pass*train.EPOCHS:
        raise ValueError("Incomplete training")


def identity():
    base = train.parent.verify()
    record = json.loads(train.PIN.read_text())
    proof = json.loads(train.PROOF.read_text())
    data = json.loads(prepare.PIN.read_text())
    if data["sources"] != prepare.sources():
        raise ValueError("Changed program renderer or admission sources")
    validate(record,proof,sum(data["counts"].values()))
    if (record != json.loads((train.FIT/"record.json").read_text()) or record["identity"] != train.identity()
            or proof["first"] != digest(train.PIN) or proof["weights"] != digest(train.MODEL)
            or record["lexicon"] != digest(train.SPEC) or record["bytes"] != train.MODEL.stat().st_size+train.SPEC.stat().st_size
            or record["identity"]["parent"] != base["weights"]):
        raise ValueError("Changed weights or evidence")
    paths = [Path(__file__), Path(decoder.__file__), prepare.HERE/"__main__.py", train.parent.PIN,
             train.PIN, train.PROOF, prepare.PIN, prepare.ROOT/"model/nano/__main__.py"]
    trained = record["full"]["parameters"]
    return dict(weights=proof["weights"],parent=base["weights"],lexicon=record["lexicon"],
                files=prepare.files(paths),checkpoint_bytes=record["bytes"],
                shared_bytes=base["checkpoint_bytes"]+base["shared_bytes"],
                counts=dict(trained=trained,total=base["counts"]["total"]+trained))


def verify():
    record = json.loads(PIN.read_text())
    if identity() != {k:v for k,v in record.items() if k != "replay"} or len(record["replay"]) != 64:
        raise ValueError("Candidate identity changed")
    return record


def build(mx,record):
    from .network import Encoder
    spec = json.loads(train.SPEC.read_text())
    model = Encoder(spec)
    model.load_weights(str(train.MODEL),strict=True)
    model.eval()
    mx.eval(model.parameters())
    net = decoder.Decoder(train.parent.load(),model,spec)
    if net.counts() != record["counts"]:
        raise ValueError("Wrong parameter inventory")
    return net


def load():
    import mlx.core as mx
    record = verify()
    net = build(mx,record)
    if verify() != record:
        raise ValueError("Changed during loading")
    return net


def probe(mx,net,questions):
    from model.nano import __main__ as nano
    answers = []
    for q in questions:
        prefix = nano.prompt_ids(net.tok,q,96)
        inputs = mx.array([prefix+[4,9],prefix+[5,11]])
        full = net(inputs)[0]
        if (not mx.isfinite(full).all().item() or mx.max(mx.abs(mx.exp(full).sum(-1)-1)).item() > 1e-4
                or mx.max(mx.abs(mx.exp(full[0,:len(prefix)])-mx.exp(full[1,:len(prefix)]))).item() > .001):
            raise ValueError("Noncausal or invalid distribution")
        cache = None
        for start,end in ((0,4),(4,len(prefix)),(len(prefix),len(prefix)+1)):
            last,cache = net(inputs[:,start:end],cache,only_last=True)
            if end >= len(prefix) and mx.max(mx.abs(mx.exp(last[:,0])-mx.exp(full[:,end-1]))).item() > .025:
                raise ValueError("Cached decoding mismatch")
        answers.append(nano.generate_counted(mx,net,net.tok,prefix,96))
    return sha256(json.dumps(answers,allow_nan=False).encode()).hexdigest()


def seal():
    from axiom_resources import Planner, model_session
    record = identity()
    data = prepare.load()
    prompts = [next(q for k,q,a in data if k == group)
               for group in ("code","order","article","supported","missing","logic","prior")]
    with model_session("benchmark",planner=Planner("eco")):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        mx.set_memory_limit(7*1024**3)
        mx.set_cache_limit(512*1024**2)
        first = probe(mx,build(mx,record),prompts)
        if first != probe(mx,build(mx,record),prompts):
            raise ValueError("Greedy decoding not reproducible")
    if record != identity():
        raise ValueError("Changed checkpoint")
    if not PIN.exists():
        save(PIN,dict(record,replay=first))
    if verify()["replay"] != first:
        raise ValueError("Replay differed")
    print("Checked",record["counts"],record["weights"])


if __name__ == "__main__":
    seal()
