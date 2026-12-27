"""Repeat the 3.5 first masked batch with identical parameters and an alternate lookup."""
import json
from pathlib import Path

from evals import nano35_stability as old
from evals.nano12_controls import save
from model.nano35 import train, prepare

PIN = Path(__file__).with_suffix(".json")


def run():
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten
    from model.nano35.network import Joint
    from model.nano36.embedding import DenseLookup

    model = json.loads(train.PIN.read_text())
    baseline = json.loads(old.REPORT.read_text())
    if train.identity() != model["identity"]:
        raise ValueError("Changed fit inputs")
    spec, batch = old.first_batch(prepare.load())
    if list(map(old.fingerprint, batch)) != baseline["inputs"]["batch"]:
        raise ValueError("Different first masked batch")
    planner = old.Planner("eco")
    with old.model_session("benchmark", planner=planner):
        mx.set_default_device(mx.gpu)
        mx.set_memory_limit(7*1024**3)
        mx.set_cache_limit(512*1024**2)
        mx.random.seed(prepare.SEED)
        net = Joint(spec)
        mx.eval(net.parameters())
        initial = old.public.digest({k:old.fingerprint(v) for k,v in tree_flatten(net.trainable_parameters())})
        if initial != baseline["inputs"]["initial"]:
            raise ValueError("Changed initial parameters")
        weights = net.embedding.weight
        inputs = [mx.array(a) for a in batch]
        target = net.embedding(inputs[0])
        lookup = DenseLookup(*weights.shape)
        lookup.weight = weights
        net.embedding = lookup
        if not mx.array_equal(lookup(inputs[0]), target).item():
            raise ValueError("Forward values differ")
        gradient = nn.value_and_grad(net, lambda *xs: 32*net.objective(*xs))
        evaluate = mx.compile(gradient, inputs=net.state, outputs=net.state)
        runs = []
        for _ in range(old.REPEATS):
            planner.before_load()
            loss, grads = evaluate(*inputs)
            mx.eval(loss, grads)
            runs.append({k:old.fingerprint(v) for k,v in [*tree_flatten(grads), ("loss", loss)]})
        result = dict(files=prepare.files([old.REPORT, train.PIN, Path(__file__), Path(old.__file__),
                                         prepare.ROOT/"model/nano36/embedding.py"]),
                      initial=initial, repeats=len(runs), forward_equal=True, **old.counts(runs))
        print(result, flush=True)
        if result["changed"] or "embedding.weight" not in runs[0]:
            raise ValueError("Unstable derivative")
    if not PIN.exists():
        save(PIN, result)
    if result != json.loads(PIN.read_text()):
        raise ValueError("Changed diagnostic")


if __name__ == "__main__":
    run()
