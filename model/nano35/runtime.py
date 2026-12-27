"""Verify the frozen fit and its decoding policy before activating a local experiment."""
import json
import math
from pathlib import Path

from evals.nano12_controls import save
from model.nano11.sources import digest
from . import decoder, prepare, train

PIN = prepare.HERE/"candidate.json"


def validate_curve(fit, data):
    rows = sum(data["counts"].values())-sum(fit["excluded"].values())
    language = data["language"]
    texts = language["books"]+language["article_texts"]
    for mode, n, epochs in (("masked", texts, 1), ("joint", rows, train.EPOCHS)):
        size = (n+train.BATCH-1)//train.BATCH
        curve = fit[mode]["curve"]
        if len(curve) != epochs:
            raise ValueError("Incomplete training")
        for i, item in enumerate(curve, 1):
            if (item["steps"] != i*size or item["epoch"] != i or not math.isfinite(item["loss"])
                    or item["token_targets"] != i*curve[0]["token_targets"] or item["token_targets"] <= 0
                    or item["positions"] != i*curve[0]["positions"]):
                raise ValueError("Changed schedule")
            if mode == "joint" and (item["words"] != i*curve[0]["words"] or item["words"] <= 0
                    or item["rehearsal"]["total"]+curve[0]["words"]+data["counts"]["code"] != rows):
                raise ValueError("Incomplete rehearsal checks")
    scores = fit["article_selection"]
    if set(scores) != {"initial","masked","final"} or any(
            s["total"] != 128 or not 0 <= s["errors"] <= 128 for s in scores.values()):
        raise ValueError("Invalid article check")


def identity():
    base = train.parent.verify()
    fit = json.loads(train.PIN.read_text())
    if (fit != json.loads((train.FIT/"record.json").read_text()) or fit["identity"] != train.identity()
            or fit["weights"] != digest(train.MODEL) or fit["lexicon"] != digest(train.SPEC)
            or fit["bytes"] != train.MODEL.stat().st_size+train.SPEC.stat().st_size):
        raise ValueError("Training identity changed")
    validate_curve(fit, json.loads(prepare.PIN.read_text()))
    paths = [Path(__file__), train.PIN, train.parent.PIN, prepare.PIN, Path(decoder.__file__),
             prepare.HERE/"__main__.py", prepare.ROOT/"model/nano/__main__.py"]
    return dict(weights=fit["weights"], lexicon=fit["lexicon"], parent=base["weights"],
                files=prepare.files(paths), checkpoint_bytes=fit["bytes"],
                shared_bytes=base["shared_bytes"]+base["checkpoint_bytes"],
                counts=dict(total=base["counts"]["total"]+fit["parameters"], trained=fit["parameters"]))


def verify():
    record = json.loads(PIN.read_text())
    if identity() != record:
        raise ValueError("Checkpoint files changed")
    return record


def build(mx, record):
    from .network import Joint
    spec = json.loads(train.SPEC.read_text())
    update = Joint(spec)
    update.load_weights(str(train.MODEL), strict=True)
    update.eval()
    mx.eval(update.parameters())
    net = decoder.Decoder(train.parent.load(), update, spec)
    if net.counts() != record["counts"]:
        raise ValueError("Parameter count mismatch")
    return net


def load():
    import mlx.core as mx
    record = verify()
    result = build(mx, record)
    if record != verify():
        raise ValueError("Model changed while loading")
    return result


def seal():
    from axiom_resources import Planner, model_session
    from model.nano import __main__ as nano
    record = identity()
    with model_session("benchmark", planner=Planner("eco")):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        mx.set_memory_limit(7*1024**3)
        mx.set_cache_limit(512*1024**2)
        net = build(mx, record)
        rows = prepare.load()["train"]
        for name in ("code", "account", "prior"):
            q = next(q for kind, q, _ in rows if kind == name)
            ids = nano.prompt_ids(net.tok, q, 96)
            inputs = mx.array([ids+[5,7],ids+[11,13]])
            full = net(inputs)[0]
            if (not mx.isfinite(full).all().item() or mx.max(mx.abs(mx.exp(full).sum(-1)-1)).item() > .0001
                    or mx.max(mx.abs(full[0,:len(ids)]-full[1,:len(ids)])).item() > .01):
                raise ValueError("Probability or causal boundary failure")
            cache = None
            for i, j in ((0,3), (3,len(ids)), (len(ids),len(ids)+1), (len(ids)+1,len(ids)+2)):
                last, cache = net(inputs[:,i:j], cache, only_last=True)
                if j >= len(ids) and mx.max(mx.abs(mx.exp(last[:,0])-mx.exp(full[:,j-1]))).item() > .025:
                    raise ValueError("Cache mismatch")
    if record != identity():
        raise ValueError("Changed model during checks")
    if not PIN.exists():
        save(PIN, record)
    print("Verified Nano 3.5", verify()["weights"])


if __name__ == "__main__":
    seal()
