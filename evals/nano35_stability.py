"""Post-hoc GPU repeatability check. No optimizer, selection or weight writes."""
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from axiom_resources import Planner, model_session
from evals import public
from evals.nano12_controls import save
from model.nano35 import batches, features, prepare, train
from model.nano_lab import budget

REPORT = Path(__file__).with_suffix(".json")
REPEATS = 6
EMBEDDING = "embedding.weight"


def first_batch(data):
    spec = features.lexicon(data)
    language, _, _ = features.examples(dict(data, train=[]), spec)
    _, indices = next(budget.schedule(list(map(len, language)), batch=train.BATCH,
                                      epochs=1, seed=prepare.SEED))
    return spec, batches.masked([language[i] for i in indices], np.random.default_rng(prepare.SEED))


def probe_inputs():
    """Only the index collisions change. Both lookups return identical values."""
    rng = np.random.default_rng(prepare.SEED)
    table = np.tile(rng.standard_normal((8, 128), dtype=np.float32), (512, 1))
    upstream = rng.standard_normal(table.shape, dtype=np.float32)
    unique = np.arange(len(table), dtype=np.int32)
    return table, upstream, unique % 8, unique


def fingerprint(value):
    a = np.ascontiguousarray(value)
    if not np.isfinite(a).all():
        raise ValueError("Nonfinite input or derivative")
    return sha256(str((a.shape, a.dtype.str)).encode() + a.tobytes()).hexdigest()


def counts(runs):
    if len(runs) != REPEATS or not runs[0] or any(r.keys() != runs[0].keys() for r in runs):
        raise ValueError("Incomplete gradient comparison")
    return dict(leaves=len(runs[0]), changed=sum(len({r[k] for r in runs}) > 1 for k in runs[0]),
                distinct=len({public.digest(r) for r in runs}))


def measure(mx, planner, spec, batch):
    import mlx.nn as nn
    from mlx.utils import tree_flatten
    from model.nano35.network import Joint

    deadline = perf_counter() + 30

    def check():
        planner.before_load()
        if perf_counter() >= deadline:
            raise TimeoutError("Gradient diagnostic exceeded its budget")

    mx.random.seed(prepare.SEED)
    model = Joint(spec)
    mx.eval(model.parameters())

    def parameters():
        return public.digest({k: fingerprint(v) for k, v in tree_flatten(model.trainable_parameters())})

    initial = parameters()
    # Mirror fit_step's scaled objective and compilation, stopping before clipping or updates.
    grad = nn.value_and_grad(model, lambda *args: 32 * model.objective(*args))
    evaluate = mx.compile(grad, inputs=model.state, outputs=model.state)
    embeddings, others = [], []
    for _ in range(REPEATS):
        check()
        loss, gradients = evaluate(*(mx.array(a) for a in batch))
        mx.eval(loss, gradients)
        leaves = {k: fingerprint(v) for k, v in tree_flatten(gradients)}
        embeddings.append({EMBEDDING: leaves.pop(EMBEDDING)})
        others.append(leaves)
        if parameters() != initial or not np.isfinite(loss.item()):
            raise ValueError("Parameters changed or masked loss was nonfinite")

    table, upstream, repeated, unique = probe_inputs()
    gather = mx.compile(mx.grad(lambda w, ix, dy: (w[ix] * dy).sum(), argnums=0))
    probes = {}
    for key, index in (("repeated", repeated), ("unique", unique)):
        results = []
        for _ in range(REPEATS):
            check()
            derivative = gather(mx.array(table), mx.array(index), mx.array(upstream))
            mx.eval(derivative)
            results.append({"table": fingerprint(derivative)})
        probes[key] = counts(results)
    check()
    return dict(repeats=REPEATS, embedding=counts(embeddings), other=counts(others), gather=probes,
                inputs=dict(initial=initial, batch=list(map(fingerprint, batch)),
                            table=fingerprint(table), upstream=fingerprint(upstream),
                            repeated=fingerprint(repeated), unique=fingerprint(unique)))


def main():
    if REPORT.exists():
        raise FileExistsError(REPORT)
    reference = json.loads(train.PIN.read_text())
    if train.identity() != reference["identity"]:
        raise ValueError("Fit settings or dependencies changed")
    spec, batch = first_batch(prepare.load())
    if spec != json.loads(train.SPEC.read_text()) or train.digest(train.SPEC) != reference["lexicon"]:
        raise ValueError("Different training vocabulary")
    planner = Planner("eco")
    with model_session("benchmark", planner=planner):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        mx.set_memory_limit(7 * 1024**3)
        mx.set_cache_limit(512 * 1024**2)
        result = measure(mx, planner, spec, batch)
    result["files"] = prepare.files([Path(__file__), prepare.PIN, train.PIN, Path(train.__file__),
                                     prepare.HERE / "network.py", prepare.ROOT / "model/nano32/network.py",
                                     Path(batches.__file__), Path(features.__file__), Path(budget.__file__)])
    save(REPORT, result)
    print(result)


if __name__ == "__main__":
    main()
