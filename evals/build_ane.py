"""Compile two bounded Core ML scorers offline, outside the MLX process."""
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "local/ane-build")]

import coremltools as ct
from coremltools.models import datatypes
from coremltools.models.compute_plan import MLComputePlan
from coremltools.models.neural_network import NeuralNetworkBuilder
import numpy as np

from evals.draft_features import training_pairs


def projection(net, source, name, weights, bias=None):
    channels, outputs = weights.shape
    net.add_convolution(name=name, kernel_channels=channels, output_channels=outputs,
                        height=1, width=1, stride_height=1, stride_width=1,
                        border_mode="valid", groups=1, W=weights.reshape(1, 1, channels, outputs),
                        b=bias, has_bias=bias is not None, input_name=source, output_name=name)


def context():
    # Unit-vector cosine, with a balanced reduction to limit FP16 roundoff.
    inputs = [(key, datatypes.Array(512, 1, 32)) for key in ("query", "data")]
    net = NeuralNetworkBuilder(inputs, [("scores", datatypes.Array(1, 1, 32))])
    net.add_elementwise(name="products", input_names=["query", "data"],
                        output_name="products", mode="MULTIPLY")
    projection(net, "products", "partial", np.repeat(np.eye(128), 4, axis=0))
    projection(net, "partial", "scores", np.ones((128, 1)))
    return net


def draft():
    # Fixed random features with a fitted ridge readout. Labels identify
    # exact local continuations, never responses from the public packet.
    rows, labels = zip(*training_pairs())
    x = np.asarray(rows)
    net = NeuralNetworkBuilder([("data", datatypes.Array(4, 1, 16))],
                               [("scores", datatypes.Array(1, 1, 16))])
    rng = np.random.default_rng(59)
    source = "data"
    for layer in ("features", "hidden"):
        weights = rng.normal(scale=(2 / x.shape[1]) ** 0.5, size=(x.shape[1], 384))
        bias = rng.normal(scale=0.1, size=384)
        projection(net, source, layer, weights, bias)
        source = layer + "_relu"
        net.add_activation(name=source, non_linearity="RELU", input_name=layer, output_name=source)
        x = np.maximum(x @ weights + bias, 0)
    readout = np.linalg.solve(x.T @ x + 0.01 * np.eye(384), x.T @ labels)
    if not np.isfinite(readout).all():
        raise ValueError("Invalid draft fit")
    projection(net, source, "scores", readout[:, None])
    print(f"Fitted continuation readout on {len(rows)} local candidate rows")
    return net


def compile_model(name, net, destination):
    ct.utils.convert_double_to_float_multiarray_type(net.spec)
    units = ct.ComputeUnit.CPU_AND_NE
    model = ct.models.MLModel(net.spec, compute_units=units)
    path = model.get_compiled_model_path()
    plan = MLComputePlan.load_from_path(path, compute_units=units)
    layers = plan.model_structure.neuralnetwork.layers
    print(name, [type(plan.get_compute_device_usage_for_neuralnetwork_layer(layer)
                      .preferred_compute_device).__name__ for layer in layers])
    shutil.copytree(path, destination / (name + ".mlmodelc"))


if __name__ == "__main__":
    if ct.__version__ != "9.0":
        raise SystemExit("Use coremltools 9.0 in local/ane-build")
    for builder in (context, draft):
        compile_model(builder.__name__, builder(), Path(sys.argv[1]))
