"""Offline Core ML routing qualification. No model substitution or user data."""
import json
from pathlib import Path
from statistics import median
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from axiom.runtime.backend import configure_offline_env, encode_chat, make_mlx_backend
from axiom.runtime.moe import chat_options
from axiom_models import check_snapshot, resolve_model_path
from axiom_resources import Planner, model_session


def elapsed_us(fn):
    for _ in range(3):
        fn()
    times = []
    for _ in range(30):
        start = time.perf_counter_ns()
        fn()
        times.append((time.perf_counter_ns() - start) / 1000)
    return round(median(times), 2)


def coreml_model(weights, tokens):
    import coremltools as ct
    from coremltools.converters.mil.mil import Builder as mb, types
    spec = mb.TensorSpec(shape=(1, 2048, 1, tokens), dtype=types.fp16)

    @mb.program(input_specs=[spec], opset_version=ct.target.macOS14)
    def router(hidden):
        return mb.conv(x=hidden, weight=weights.reshape(256, 2048, 1, 1), name="scores")

    return ct.convert(router, convert_to="mlprogram", minimum_deployment_target=ct.target.macOS14,
                      compute_units=ct.ComputeUnit.CPU_AND_NE, skip_model_load=True)


def eligible_for_routing(result):
    """A preferred device alone cannot establish correct or faster inference."""
    candidate = result["CPU_AND_NE"]
    return (candidate["preferred"] == ["MLNeuralEngineComputeDevice"]
            and candidate["same_top8"] == result["samples"] > 0
            and candidate["same_scores"] is True
            and 0 < candidate["roundtrip_us"] < result["mlx_us"])


def compare(gate, states, tokens):
    import coremltools as ct
    import mlx.core as mx
    import numpy as np
    from coremltools.models.compute_plan import MLComputePlan

    weights = mx.dequantize(gate.weight, gate.scales, gate.biases,
                            group_size=gate.group_size, bits=gate.bits)
    array = np.asarray(weights.astype(mx.float16))
    package = coreml_model(array, tokens)
    rows = states.shape[1]
    parts = [mx.contiguous(states[:, i:i+tokens]) for i in range(0, rows, tokens)]
    mx.eval(parts)
    expected = [gate(x) for x in parts]
    mx.eval(expected)

    def feed(x):
        return {"hidden": np.asarray(x.astype(mx.float16)).transpose(0, 2, 1)[:, :, None, :].copy()}

    inputs = [feed(x) for x in parts]
    result = {"tokens": tokens, "samples": rows, "mlx_us": elapsed_us(lambda: mx.eval(gate(parts[0])))}
    for units in (ct.ComputeUnit.CPU_ONLY, ct.ComputeUnit.CPU_AND_NE):
        model = ct.models.MLModel(package.get_spec(), weights_dir=package.weights_dir, compute_units=units)
        plan = MLComputePlan.load_from_path(model.get_compiled_model_path(), compute_units=units)
        ops = plan.model_structure.program.functions["main"].block.operations
        devices = []
        for op in ops:
            if op.operator_name.split(".")[-1] == "conv":
                usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
                devices.append(type(usage.preferred_compute_device).__name__ if usage else "unknown")

        def predict(feed):
            return next(iter(model.predict(feed).values())).reshape(256, tokens).T

        def roundtrip():
            scores = predict(feed(parts[0]))
            mx.eval(mx.array(scores).astype(mx.bfloat16))

        scores = np.concatenate([predict(feed) for feed in inputs])
        candidate = mx.array(scores).astype(mx.bfloat16)
        ref = mx.concatenate(expected, axis=1).reshape(rows, 256)

        def top(x):
            probs = mx.softmax(x, axis=-1, precise=True)
            return mx.sort(mx.argpartition(probs, kth=-8, axis=-1)[:, -8:], axis=-1)

        same = mx.all(top(candidate) == top(ref), axis=-1)
        result[units.name] = dict(preferred=devices or ["unknown"], predict_us=elapsed_us(lambda: predict(inputs[0])),
                                  roundtrip_us=elapsed_us(roundtrip),
                                  same_top8=mx.sum(same).item(), same_scores=mx.array_equal(ref, candidate).item())
    result["eligible_for_routing"] = eligible_for_routing(result)
    return result


def probe():
    sys.path.insert(0, str(ROOT / "local/ane-build"))
    configure_offline_env()
    import mlx.core as mx
    import mlx.nn as nn

    _, path, spec = resolve_model_path("qwen35-35b-a3b", capability="chat")
    planner = Planner()
    with model_session("benchmark", planner=planner):
        planner.before_load()
        check_snapshot(path, spec)
        load, release, _ = make_mlx_backend(path, **chat_options(spec))
        model, tokenizer = load()
        captured = []
        gate = model.model.layers[32].mlp.gate

        class Capture(nn.Module):
            def __call__(self, x):
                captured.append(x)
                return gate(x)

        model.model.layers[32].mlp.gate = Capture()
        text = " ".join(f"Train {i} leaves at noon. Calculate its distance after {i%7+1} hours."
                        for i in range(80))
        ids = encode_chat(tokenizer, [dict(role="user", content=text)])[:1024]
        cache = model.make_cache()
        for start in range(0, 1024, 128):
            planner(1).check()
            mx.eval(model(mx.array([ids[start:start+128]]), cache=cache))
        states = mx.concatenate(captured, axis=1)
        mx.eval(states)
        del model, tokenizer, cache, captured
        release()
        return [compare(gate, states[:, :max(128, n)], n) for n in (1, 128, 1024)]


if __name__ == "__main__":
    print(json.dumps(probe()))
