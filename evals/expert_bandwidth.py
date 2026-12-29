"""Effective routed weight throughput, not a hardware DRAM counter."""
import json
from pathlib import Path
from statistics import median
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from axiom.runtime.backend import configure_offline_env
from axiom.runtime.moe import chat_options, supported
from axiom.runtime.residency import ExpertStore
from axiom_models import check_snapshot, resolve_model_path
from axiom_resources import Planner, model_session


def measure():
    configure_offline_env()
    import mlx.core as mx
    from mlx_lm.models.activations import swiglu

    _, path, spec = resolve_model_path("qwen35-35b-a3b", capability="chat")
    if not supported(chat_options(spec).get("inference_revision"), "gpu", mx):
        raise RuntimeError("Requires pinned M1 Max setup")
    planner = Planner()
    with model_session("benchmark", planner=planner):
        planner.before_load()
        check_snapshot(path, spec)
        count = 16
        ids = [mx.array([[[(i * 11 + j * 31) % 256 for j in range(8)]]], mx.uint32)
               for i in range(count)]
        states = [mx.random.normal((1, 1, 1, 1, 2048), dtype=mx.bfloat16, key=mx.random.key(i))
                  for i in range(count)]
        mx.eval(ids, states)
        selectors = []
        for direct in (False, True):
            store = ExpertStore(path, metal=True, adaptive=direct)
            selectors.append(store.layer(39, dict(expert_calls=0, expert_rows=0, direct_calls=0)))

        def batch(select):
            values = []
            for routes, x in zip(ids, states):
                project = select(routes, False)
                gate, up = mx.split(project(x, True), 2, axis=-1)
                values.append(project(swiglu(gate, up), False))
            mx.eval(values)
            return values

        baseline, candidate = [batch(select) for select in selectors]
        if not all(mx.array_equal(a.view(mx.uint8), b.view(mx.uint8)).item()
                   for a, b in zip(baseline, candidate, strict=True)):
            raise ValueError("Projection result mismatch")
        samples = [[], []]
        for i in range(12):
            for mode in (i % 2, 1 - i % 2):
                start = time.perf_counter()
                batch(selectors[mode])
                samples[mode].append(time.perf_counter() - start)
        # 3 projections x 8 experts. Include scales and biases per 64 weights.
        payload = count * 3 * 8 * 2048 * 512 * (0.5 + 4 / 64)
        return {name: dict(median_ms=1000 * median(times), effective_gb_s=payload / median(times) / 1e9)
                for name, times in zip(("staged", "direct"), samples, strict=True)}


if __name__ == "__main__":
    print(json.dumps(measure()))
