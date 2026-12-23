"""Bounded single-batch sanity test, using random weights in a fresh process."""
import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import time

from variant import activate, CONFIGS, hashes, parameter_count, prepare


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check(size):
    model = activate(size)
    from engine import Engine, limits, mx, nn
    from checkpoint import publish
    from unified import decoder
    from tokenizer import ASSISTANT, BOS, EOS, USER, Tokenizer
    from mlx.utils import tree_flatten
    import numpy as np

    mx.set_default_device(mx.cpu)
    limits()
    started = time.monotonic()
    e = Engine(seed=2601)
    net = e.net
    require(net.count() == parameter_count(size), "Wrong parameter count")
    require(model.CONTEXT == 2048, "Wrong context")
    t = Tokenizer()
    data = np.array([[BOS, USER, *t.encode("How do I make a paper fan from a sheet of paper?"),
                      ASSISTANT, *t.encode(" Fold the paper back and forth into narrow strips."), EOS]], dtype=np.int32)
    ids = mx.array(data)
    require(ids.shape[1] > 18, "Need a recall boundary")
    # The last allowed token must work, and the next must fail before attention.
    _, state = net(mx.zeros((1, 2048), mx.int32), only_last=True)
    mx.eval(state)
    require(state[0][0].shape == (1, model.KV, 2048, 64) and
            state[-1].shape == (1, 129, 256), "Wrong cache shape")
    try:
        net(ids[:, :1], state)
    except ValueError as exc:
        require("2048" in str(exc), "Unexpected overflow error")
    else:
        raise ValueError("Overflow not rejected")
    del state
    z = net(ids)[0]
    changed = mx.concatenate([ids[:, :17], mx.zeros_like(ids[:, 17:])], axis=1)
    drift = mx.max(mx.abs(z[:, :17] - net(changed)[0][:, :17])).item()
    require(drift < 1e-5, "Future information leaked")
    state = None
    pieces = []
    for i, j in ((0, 15), (15, 16), (16, 17), (17, ids.shape[1])):
        part, state = net(ids[:, i:j], state)
        pieces.append(part)
    cache_error = mx.max(mx.abs(mx.concatenate(pieces, axis=1) - z)).item()
    require(cache_error < .05, "FP16 cache mismatch")
    value, grad = nn.value_and_grad(net, model.loss)(net, ids)
    norms = {name: mx.max(mx.abs(g)) for name, g in tree_flatten(grad)}
    mx.eval(norms)
    maxima = {k: v.item() for k, v in norms.items()}
    require(all(math.isfinite(v) for v in maxima.values()), "Nonfinite gradient")
    watched = ("embed.weight", "layers.0.qkv.weight", "recall.output.weight",
               "recall.query.weight", "layers.11.down.weight")
    require(all(maxima[k] > 0 for k in watched), "Missing gradient path")
    del grad, norms
    curve = [value.item()]
    for _ in range(3):
        e.step(data, 0.00005)
        curve.append(model.loss(net, ids).item())
    require(all(map(math.isfinite, curve)) and curve[-1] < curve[0], "Tiny learning check failed")
    expected = net(ids, only_last=True)[0]
    mx.eval(expected)
    # Exercise the same publisher and strict raw decoder as the archived inference CLI.
    with TemporaryDirectory(dir=prepare(size).parent) as tmp:
        path = Path(tmp)/"checkpoint"
        publish(path, e, {"spec": {"hashes": hashes(size)}, "params": net.count()})
        del net, e
        reloaded = decoder(path, attach=False)
        reload_error = mx.max(mx.abs(expected - reloaded(ids, only_last=True)[0])).item()
        require(reload_error == 0, "Reloaded logits differ")
    return dict(size=size, config=CONFIGS[size], parameters=parameter_count(size),
                cpu=True, context=model.CONTEXT, max_prefix_error=drift,
                fp16_cache_error=cache_error, reload_error=reload_error,
                gradient_maxima={k:maxima[k] for k in watched}, repeated_batch_loss=curve,
                elapsed_seconds=time.monotonic()-started, peak_mlx_bytes=mx.get_peak_memory())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("size", choices=CONFIGS)
    print(json.dumps(check(parser.parse_args().size), indent=2))
