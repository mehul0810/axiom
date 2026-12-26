"""Measure warm Nano 2.1 inference and separate fresh loads of frozen Nano 2.0."""
from collections import Counter
import gc
from importlib.metadata import version
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

from axiom_resources import Planner, model_session
from model.nano.data import BASE, ROOT
from model.nano.tokenizer import ASSISTANT, BOS, USER
from model.nano11.sources import digest
from model.nano20 import runtime
from . import apple

FOLDER = BASE / "experiment21" / "revised"
WEIGHTS = FOLDER / "model.safetensors"
META = FOLDER / "meta.json"
OUTPUT = ROOT / "evals" / "nano21_speed.json"
SIZES = (64, 512, 1500)
REPEATS = 8
STEPS = 32


def prompt(size):
    # Deterministic in-vocabulary synthetic IDs excluding the four control IDs.
    return [BOS, USER, *(260 + i * 2371 % (16384 - 260) for i in range(size - 3)), ASSISTANT]


def trial(mx, model, ids):
    """Fixed work even after a stop ID. Include array construction and greedy reads."""
    cache = None
    output = []
    mx.synchronize()
    start = perf_counter()
    for step in range(STEPS):
        logits, cache = model(mx.array([ids]), cache, only_last=True)
        token = int(mx.argmax(logits[0, 0]).item())
        if step == 0:
            first = perf_counter() - start
        output.append(token)
        ids = [token]
    mx.synchronize()
    total = perf_counter() - start
    if not 0 < first < total:
        raise ValueError("Invalid generation timing")
    return output, dict(first_ms=1000 * first, total_ms=1000 * total,
                        decode_tokens_per_second=(STEPS - 1) / (total - first))


def paired(mx, planner, models, size):
    ids = prompt(size)
    expected = None
    samples = {key: [] for key in models}
    for i in range(-1, REPEATS):
        planner(STEPS).check()
        order = list(models) if i % 2 == 0 else list(reversed(models))
        for key in order:
            tokens, timing = trial(mx, models[key], ids)
            if expected is None:
                expected = tokens
            if tokens != expected:
                raise ValueError(f"Greedy token mismatch for {size} input IDs, pair {i}, {key}")
            if i >= 0:
                samples[key].append(timing)
    medians = {key: {metric: median(row[metric] for row in rows) for metric in rows[0]}
               for key, rows in samples.items()}
    return dict(input_tokens=size, greedy_ids=expected, samples=samples, median=medians,
                total_speedup=medians["full"]["total_ms"] / medians["compact"]["total_ms"],
                compact_faster_pairs=sum(a["total_ms"] > b["total_ms"] for a, b in
                                         zip(samples["full"], samples["compact"], strict=True)))


def parameters(mx, models):
    from mlx.utils import tree_flatten
    arrays = {key: dict(tree_flatten(net.parameters())) for key, net in models.items()}
    if arrays["full"].keys() != arrays["compact"].keys():
        raise ValueError("Mismatched tensor names")
    for name, original in arrays["full"].items():
        current = arrays["compact"][name]
        expected = original.astype(mx.float16) if original.ndim == 2 else original
        if (original.dtype != mx.float32 or current.dtype != expected.dtype
                or not mx.array_equal(current, expected).item()):
            raise ValueError(f"Unexpected precision or values in {name}")
    return {key: sum(a.nbytes for a in params.values()) for key, params in arrays.items()}


def generation(mx, planner, sha):
    models = {}
    for key in ("full", "compact"):
        planner.before_load()
        models[key] = apple.language(WEIGHTS, sha, compact=key == "compact")
    return dict(parameter_bytes=parameters(mx, models), input_sizes=list(SIZES),
                pairs=REPEATS, warmup_pairs=1, first_in_timed_pairs="full then alternating",
                greedy_steps=STEPS, stop_at_eos=False, decode_excludes_first=True,
                results=[paired(mx, planner, models, size) for size in SIZES])


def fresh_load(mx, loader):
    """Finish the lazy bridge head in both arms before stopping the clock."""
    gc.collect()
    mx.synchronize()
    start = perf_counter()
    net = loader()
    mx.eval(net.previous.previous.parent.actions.head.parameters())
    mx.synchronize()
    return perf_counter() - start


def hash_work(mx, loader):
    """Count real SHA-256 reads only on an untimed warm-up in this thread."""
    counts = Counter()

    def count(frame, event, arg):
        if event == "call" and frame.f_code is digest.__code__:
            counts[frame.f_locals["path"]] += 1

    if sys.getprofile() is not None:
        raise RuntimeError("Cannot measure hashes while another profiler is active")
    try:
        sys.setprofile(count)
        fresh_load(mx, loader)
    finally:
        sys.setprofile(None)
    tensors = {str(p.relative_to(BASE)): n for p, n in counts.items() if p.suffix == ".safetensors"}
    return dict(files=len(counts), calls=sum(counts.values()), tensor_calls=sum(tensors.values()),
                tensors=tensors, bytes_hashed=sum(p.stat().st_size * n for p, n in counts.items()))


def loading(mx, planner):
    loaders = {"original": runtime.load, "scoped": apple.previous}
    work = {}
    for key, loader in loaders.items():
        planner.before_load()
        work[key] = hash_work(mx, loader)
    tensors = work["scoped"]["tensors"]
    if (len(tensors) != 5 or tensors.keys() != work["original"]["tensors"].keys()
            or set(tensors.values()) != {2}):
        raise ValueError("Incomplete dependency hashing")

    seconds = {key: [] for key in loaders}
    for order in (list(loaders), list(reversed(loaders))):
        for key in order:
            planner.before_load()
            seconds[key].append(fresh_load(mx, loaders[key]))
    elapsed = {key: median(rows) for key, rows in seconds.items()}
    return dict(scope="Nano 2.0 only, fresh model loads in a warm process, no disk cache flush",
                order=["original", "scoped", "scoped", "original"], warmup_hashes=work,
                seconds=seconds, median_seconds=elapsed, speedup=elapsed["original"] / elapsed["scoped"])


def sources():
    paths = (Path(__file__), Path(apple.__file__), Path(runtime.__file__), runtime.PIN,
             ROOT / "model" / "nano" / "model.py", META)
    return {str(p.relative_to(ROOT)): digest(p) for p in paths}


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    source = sources()
    meta = json.loads(META.read_text())
    if meta["arm"] != "revised" or len(meta["stages"]) != 2:
        raise ValueError("Expected the complete revised Nano 2.1 fit")
    sha = meta["stages"][-1]["sha256"]
    if digest(WEIGHTS) != sha:
        raise ValueError("Weight digest differs from revised fit")
    planner = Planner("eco")
    with model_session("benchmark", planner=planner) as plan:
        import mlx.core as mx
        if mx.default_device().type != mx.gpu:
            raise RuntimeError("A default MLX GPU device is required")
        before = apple.verify_previous()
        report = dict(sha256=sha, sources=source, mlx=version("mlx"), device=mx.device_info(),
                      power=plan.status, prior_weights=before["package"]["weights"])
        report["generation"] = generation(mx, planner, sha)
        report["loading"] = loading(mx, planner)
        if apple.verify_previous() != before or sources() != source or digest(WEIGHTS) != sha:
            raise ValueError("Model or measurement inputs changed during the run")

    from evals.nano12_controls import save
    json.dumps(report, allow_nan=False)
    save(OUTPUT, report)
    print(OUTPUT)


if __name__ == "__main__":
    main()
