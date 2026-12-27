"""Two matched training runs on immutable splits. Save only the selected incremental weights."""
from importlib.metadata import version
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from axiom_resources import Planner, model_session
from evals import public
from evals.nano12_controls import save
from model.nano.tokenizer import Tokenizer
from model.nano11.sources import digest
from model.nano21 import apple
from model.nano29 import runtime as parent
from model.nano_lab import budget, storage
from model.nano_lab.encoding import encode_pairs
from . import check, measure, prepare

FIT = prepare.RUN/"fit"
PIN = prepare.HERE/"fit.json"
SEED = prepare.SEED
BATCH = 16
ARMS = ("frozen", "last_two")


def identity():
    paths = [prepare.ROOT/f"model/{m}.py" for m in ("nano/engine", "nano/model", "nano/tokenizer",
             "nano_lab/budget", "nano_lab/encoding", "nano_lab/engine", "nano_lab/curriculum",
             "nano21/apple", "nano29/runtime", "nano30/check", "nano30/train", "nano30/network",
             "nano30/measure", "nano30/prepare")]
    files = prepare.prior.prior.prior.old.files(paths + [prepare.PLAN, prepare.PIN, parent.PIN])
    return dict(parent=parent.verify()["parent"], files=files, seed=SEED, mlx=version("mlx"), batch=BATCH)


def qualifies(run):
    last = run["curve"][-1]
    return last["ranked"]*5 >= 128*4 and last["both"] >= 32


def select(arms):
    def priority(key):
        run = arms[key]
        return (qualifies(run), sum(Fraction(a, b) for a,b in run["development"].values()),
                -run["counts"]["trained"])
    if set(arms) != set(ARMS) or arms[ARMS[0]]["schedule"] != arms[ARMS[1]]["schedule"]:
        raise ValueError("Incomplete or unmatched training comparison")
    return max(ARMS, key=priority)


def trainer(mx, net):
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_map

    def adam():
        return optim.AdamW(.0005, betas=[.9,.95], weight_decay=.01)
    output, inherited = adam(), adam()
    opt = optim.MultiOptimizer([output, inherited], [lambda path, _: path.startswith("output.")]) if net.update else output
    opt.init(net.tail.trainable_parameters())
    state = [net.tail.state, opt.state]

    def objective(x, ids, weight, pos, target, mask):
        nll = net.tail.predictions(x, ids, weight, pos, target)
        # A long code answer and a one-word answer each count as one turn.
        return 32 * ((nll*mask).sum(1)/mask.sum(1)).mean()

    grad = nn.value_and_grad(net.tail, objective)

    def step(x, ids, weight, pos, target, mask, rate):
        output.learning_rate = rate
        if net.update:
            inherited.learning_rate = .12 * rate
        value, gradients = grad(x, ids, weight, pos, target, mask)
        clipped, norm = optim.clip_grad_norm(tree_map(lambda x: x/32., gradients), 1.)
        opt.update(net.tail, clipped)
        return value/32, norm
    return mx.compile(step, inputs=state, outputs=state), opt, output


def update(mx, net, step, seqs, lr):
    ids, pos, target, valid = measure.batch(seqs)
    tokens = mx.array(ids)
    fixed, _ = net.prefix(tokens)
    loss, norm = step(fixed, tokens, net.embed.weight, mx.array(pos), mx.array(target),
                      mx.array(valid), mx.array(lr))
    mx.eval(loss, norm, net.tail.parameters())
    if not math.isfinite(loss.item()+norm.item()):
        raise ArithmeticError("Nonfinite loss or gradient")
    return float(loss.item()), int(valid.sum())


def phase(mx, net, planner, rows, epochs, peak, checkpoints, probes):
    from model.nano.engine import rate
    step, opt, output = trainer(mx, net)
    batches = list(budget.schedule(list(map(len, rows)), batch=BATCH, epochs=epochs, seed=SEED))
    curve, sums, targets = [], [], 0
    for i, (epoch, indices) in enumerate(batches):
        if i % 16 == 0:
            planner.before_load()
        lr = peak * rate(i, len(batches)) / .0005
        loss, n = update(mx, net, step, [rows[j] for j in indices], lr)
        sums.append(loss)
        targets += n
        end_epoch = i+1 == len(batches) or batches[i+1][0] != epoch
        if end_epoch and epoch+1 in checkpoints:
            mx.eval(opt.state)
            stats = measure.micro(mx, net, probes)
            print("pass", epoch+1, "turn loss", round(sum(sums)/len(sums), 4), stats, flush=True)
            curve.append(dict(epoch=epoch+1, loss=sum(sums)/len(sums), **stats))
        if end_epoch:
            sums.clear()
    if output.step.item() != len(batches) or (net.update and opt.optimizers[1].step.item() != len(batches)):
        raise ValueError("Incomplete optimization")
    return curve, dict(steps=len(batches), epochs=epochs, targets=targets, peak=peak, order=public.digest(batches))


def arm(mx, planner, key, rows, dev, path, stamp, smoke=False):
    import numpy as np
    from mlx.utils import tree_flatten
    from .network import Decoder
    mx.reset_peak_memory()
    trunk = apple.language(parent.PARENT, stamp["parent"])
    mx.random.seed(SEED)
    net = Decoder(trunk, key == "last_two")
    counts = net.counts()
    tok = Tokenizer()
    seqs = list(encode_pairs(tok, ((q,a) for _,q,a in rows)))
    probes = measure.micro_sequences(tok, rows[:128])
    if smoke:
        step, opt, _ = trainer(mx, net)
        before = net.tail.layers[-1].out.weight
        loss, _ = update(mx, net, step, seqs[:BATCH], .0005)
        mx.eval(opt.state)
        changed = (net.tail.layers[-1].out.weight != before).any().item()
        if changed != net.update:
            raise ValueError("Incorrect gradient boundary")
        print(key, loss, check.verify(mx, net), "inherited layers updated", changed, flush=True)
        return
    begin = perf_counter()
    print("Training", key, counts, flush=True)
    initial = hashlib.sha256()
    for name, tensor in sorted(tree_flatten(net.tail.parameters())):
        initial.update(name.encode())
        initial.update(np.asarray(tensor.astype(mx.float32)).tobytes())
    start = measure.micro(mx, net, probes)
    curve, small = phase(mx, net, planner, seqs[:128], 24, .0008, [1, 4, 12, 24], probes)
    mixed, full = phase(mx, net, planner, seqs, 3, .00045, [1, 2, 3], probes)
    elapsed = perf_counter()-begin
    peak = mx.get_peak_memory()
    validation = measure.development(mx, net, tok, *dev, planner)
    print("Development", key, validation, flush=True)
    checked = check.verify(mx, net)
    net.payload().save_weights(str(path))
    return dict(counts=counts, initial=initial.hexdigest(), before=start, curve=curve, mixed=mixed, development=validation,
                schedule=[small,full], training_seconds=elapsed, peak_mlx_bytes=peak,
                weights=digest(path), bytes=path.stat().st_size, smoke=checked)


def main(smoke=False, reproduce=False):
    if not (smoke or reproduce) and (PIN.exists() or FIT.exists()):
        raise FileExistsError("Existing sealed fit")
    stamp = identity()
    if reproduce and json.loads(PIN.read_text())["identity"] != stamp:
        raise ValueError("Changed training conditions")
    rows, dev = prepare.training(), prepare.development()
    if public.digest(dev) != json.loads(prepare.PIN.read_text())["development"]:
        raise ValueError("Changed development set")
    planner, arms = Planner("eco"), {}
    prepare.RUN.mkdir(mode=0o700, parents=True, exist_ok=True)
    storage.require_space(prepare.RUN, 192*1024**2)
    with TemporaryDirectory(dir=prepare.RUN) as tmp:
        folder = Path(tmp)/"fit"
        folder.mkdir()
        with model_session("training", planner=planner):
            import mlx.core as mx
            mx.set_default_device(mx.gpu)
            mx.set_memory_limit(7*1024**3)
            mx.set_cache_limit(512*1024**2)
            for key in ARMS:
                arms[key] = arm(mx, planner, key, rows, dev, Path(tmp)/(key+".safetensors"), stamp, smoke)
                mx.synchronize()
                mx.clear_cache()
        if smoke:
            return
        a,b = (arms[key] for key in ARMS)
        if (stamp != identity() or a["initial"] != b["initial"]
                or any(a["before"][k] != b["before"][k] for k in a["before"] if k != "nll")
                or not math.isclose(a["before"]["nll"], b["before"]["nll"], abs_tol=1e-5)):
            raise ValueError("Sources or initial conditions changed")
        chosen = select(arms)
        record = dict(identity=stamp, arms=arms, selected=chosen, learned=qualifies(arms[chosen]))
        if reproduce:
            old = json.loads(PIN.read_text())
            if chosen != old["selected"] or any(arms[k]["weights"] != old["arms"][k]["weights"] for k in ARMS):
                raise ValueError("Exact weight reproduction failed. Original evidence is unchanged.")
            print("Reproduced both weight digests and the selection")
            return
        (Path(tmp)/(chosen+".safetensors")).rename(folder/"model.safetensors")
        save(folder/"record.json", record)
        folder.rename(FIT)
        save(PIN, record)
        print("Selected", chosen, "passed learning threshold", record["learned"])


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--smoke", action="store_true")
    modes.add_argument("--reproduce", action="store_true")
    main(**vars(parser.parse_args()))
