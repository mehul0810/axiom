"""Compare trained tensor values to their starting values before exercising inference."""
from collections import Counter
from pathlib import Path

from . import runtime, prepare, train
from model.nano11.sources import digest
from evals.nano12_controls import save

PIN = prepare.HERE/"audit.json"


def measure(mx, name, record, row):
    from mlx.utils import tree_flatten
    from .network import Language
    path = runtime.path(name)
    if digest(path)!=record["weights"]:
        raise ValueError("Different trained weights")
    model = Language(name)
    model.eval()
    before = dict(tree_flatten(model.parameters()))
    decoder = model.restore(path)
    after = dict(tree_flatten(model.parameters()))
    allowed = set(dict(tree_flatten(model.trainable_parameters())))
    if set(before)!=set(after):
        raise ValueError("Changed architecture")
    sizes,changes = Counter(),Counter()
    for k,v in before.items():
        y = after[k]
        group = ".".join(k.split(".")[:3]) if k.startswith("core.layers.") else k.split(".")[0]
        if not mx.isfinite(y).all().item() or v.shape!=y.shape:
            raise ValueError("Invalid tensor")
        changes[group] += int((v!=y).sum().item())
        sizes[group] += v.size
        if k not in allowed and not mx.array_equal(v,y).item():
            raise ValueError("Frozen tensor was modified")
    blocks = [i for i in range(12) if changes[f"core.layers.{i}"]]
    if (sum(sizes.values())!=74_986_116 or blocks!=list(range(10 if name=="last_two" else 0,12))
            or not changes["output"] or not changes["correction"]):
        raise ValueError("Expected language blocks did not update")
    # The supervised target probability must also be visible through
    # the deployed cache-aware decoder after loading the checkpoint.
    tokens = mx.array(row[None,:],mx.int32)
    ids,y = tokens[:,:-1],tokens[:,1:]
    expected = model.probabilities(ids,y)
    out,_ = decoder(ids)
    actual = mx.take_along_axis(mx.exp(out),y[...,None],axis=-1)[...,0]
    if not mx.allclose(actual,expected,rtol=.002,atol=1e-6).item():
        raise ValueError("Mismatch between optimization and decoding")
    return dict(weights=record["weights"],total=dict(sizes),changed=dict(changes),blocks=blocks,
                max_target_difference=mx.max(mx.abs(actual-expected)).item())


def sources():
    return prepare.files([Path(__file__),train.PIN,prepare.PIN,Path(runtime.__file__),prepare.HERE/"network.py"])


def read():
    result = runtime.read(PIN)
    fit = runtime.read(train.PIN)
    if result["files"]!=sources() or set(result["arms"])!=set(train.ARM):
        raise ValueError("Different audit inputs")
    for name,s in result["arms"].items():
        if (s["weights"]!=fit["arms"][name]["weights"] or set(s["total"])!=set(s["changed"])
                or sum(s["total"].values())!=74_986_116 or not 0<=s["max_target_difference"]<.003
                or any(not 0<=n<=s["total"][k] for k,n in s["changed"].items())
                or s["blocks"]!=list(range(10 if name=="last_two" else 0,12))
                or [i for i in range(12) if s["changed"][f"core.layers.{i}"]]!=s["blocks"]):
            raise ValueError("Wrong layer footprint")
    return result


def audit():
    from axiom_resources import Planner,model_session
    initial = sources()
    fit = runtime.read(train.PIN)
    if fit["identity"]!=train.identity():
        raise ValueError("Changed inputs")
    row = next(r for r in prepare.load()["train"] if prepare.ASSISTANT in r)
    planner = Planner("eco")
    with model_session("benchmark",planner=planner):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        mx.set_memory_limit(7*1024**3)
        mx.set_cache_limit(512*1024**2)
        arms = {k:measure(mx,k,fit["arms"][k],row) for k in train.ARM}
    if initial!=sources():
        raise ValueError("Changed sources")
    if not PIN.exists():
        save(PIN,dict(files=initial,arms=arms))
    if read()["arms"]!=arms:
        raise ValueError("Different tensor changes")
    print({k:(v["blocks"],sum(v["changed"].values())) for k,v in arms.items()})


if __name__=="__main__":
    audit()
