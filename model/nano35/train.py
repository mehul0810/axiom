"""One masked pass followed by a fixed schedule of joint supervision."""
import argparse
from importlib.metadata import version
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from axiom_resources import Planner, model_session
from evals import public
from evals.nano12_controls import save
from model.nano11.sources import digest
from model.nano31 import train as optimizer
from model.nano34 import runtime as parent
from model.nano_lab import budget, storage
from . import batches, features as f, prepare

PIN = prepare.HERE / "fit.json"
FIT = prepare.RUN / "fit"
MODEL = FIT / "model.safetensors"
SPEC = FIT / "lexicon.json"
BATCH, EPOCHS, RATE = 48, 6, .0012


def identity():
    paths = [Path(__file__), prepare.PLAN, prepare.PIN, parent.PIN, Path(parent.__file__),
             Path(optimizer.__file__), Path(budget.__file__), Path(f.__file__), Path(batches.__file__),
             prepare.HERE/"network.py", prepare.ROOT/"model/nano32/network.py"]
    return dict(files=prepare.files(paths), parent=parent.verify()["weights"], seed=prepare.SEED,
                batch=BATCH, epochs=EPOCHS, peak=RATE, mlx=version("mlx"), numpy=np.__version__)


def choice_rows(articles, vocab):
    result = []
    for _, q, a in articles:
        raw, ids, shape = f.words(q, vocab)
        result.append((ids, shape, f.READ, raw.index(a)+1, []))
    return result


def inspect(mx, model, rows, planner):
    """Count mistakes on fixed prompts. Never choose an update using these diagnostics."""
    errors = []
    lengths = [len(r[0]) for r in rows]
    for j, (_, ix) in enumerate(budget.schedule(lengths, batch=BATCH, epochs=1, seed=prepare.SEED)):
        if j % 16 == 0:
            planner.before_load()
        batch = [rows[i] for i in ix]
        w = max(map(lambda row:len(row[0]), batch))
        ids = np.zeros((len(ix), w), np.int32)
        shape = np.zeros((*ids.shape, f.WIDTH), np.float32)
        for i, (x, s, *_) in enumerate(batch):
            ids[i,:len(x)], shape[i,:len(x)] = x, s
        feats = mx.array(shape)
        h = model.hidden(mx.array(ids), feats, mx.array([lengths[i] for i in ix]))
        routes, spans = model.scores(h, feats)
        selected = mx.where(mx.array([rows[i][2] == f.READ for i in ix]),
                            spans.argmax(-1), routes.argmax(-1)).tolist()
        errors.extend(i for i,p in zip(ix,selected,strict=True) if p != rows[i][3])
    return dict(total=len(rows), errors=len(errors), positions=public.digest(sorted(errors)))


def phase(mx, planner, model, rows, supervised, guard, smoke):
    step, opt = optimizer.fit_step(mx, SimpleNamespace(update=model))
    lengths = [len(x)+len(y) for x, _, _, _, y in rows] if supervised else list(map(len, rows))
    order = list(budget.schedule(lengths, batch=BATCH, epochs=EPOCHS if supervised else 1, seed=prepare.SEED))
    rng = np.random.default_rng(prepare.SEED+int(supervised))
    curve, losses, targets, tokens, spans = [], [], 0, 0, 0
    start = perf_counter()
    for i, (epoch, idx) in enumerate(order):
        if i % 16 == 0:
            planner.before_load()
        part = [rows[k] for k in idx]
        if supervised:
            arrays = batches.joint(part, model.size, rng)
            spans += int((arrays[3] == f.READ).sum())
            targets += int((arrays[-1] >= 0).sum())
        else:
            arrays = batches.masked(part, rng)
            targets += int((arrays[-1] > 0).sum())
        tokens += sum(lengths[k] for k in idx)
        warm = min(1., (i+1)/min(100, len(order)*.1))
        lr = RATE * warm * (.55+.45*math.cos(math.pi*i/len(order)))
        loss, norm = step(mx.array(lr), *(mx.array(a) for a in arrays))
        mx.eval(loss, norm, model.parameters())
        if not math.isfinite(loss.item()+norm.item()):
            raise ValueError("Nonfinite optimization")
        losses.append(loss.item())
        if smoke and i >= 2:
            print("Smoke", supervised, losses, flush=True)
            return
        if i+1 == len(order) or order[i+1][0] != epoch:
            result = dict(epoch=epoch+1, steps=i+1, loss=sum(losses)/len(losses),
                          positions=tokens, token_targets=targets, words=spans)
            if supervised:
                result["rehearsal"] = inspect(mx, model, guard, planner)
            print(result, flush=True)
            curve.append(result)
            losses.clear()
    mx.eval(opt.state)
    if opt.step.item() != len(order):
        raise ValueError("Optimizer step count changed")
    return dict(seconds=perf_counter()-start, order=public.digest(order), curve=curve)


def run(mx, planner, stage, spec, language, tasks, articles, smoke):
    from .network import Joint
    mx.random.seed(prepare.SEED)
    model = Joint(spec)
    mx.eval(model.parameters())
    mx.reset_peak_memory()
    before = inspect(mx, model, articles, planner)
    base = phase(mx, planner, model, language, False, [], smoke)
    masked = inspect(mx, model, articles, planner)
    rehearsal = [r for r in tasks if r[2] == f.PRESERVE]
    fit = phase(mx, planner, model, tasks, True, rehearsal, smoke)
    if smoke:
        return
    final = inspect(mx, model, articles, planner)
    model.save_weights(str(stage/MODEL.name))
    save(stage/SPEC.name, spec)
    return dict(masked=base, joint=fit, article_selection=dict(initial=before, masked=masked, final=final),
                weights=digest(stage/MODEL.name), lexicon=digest(stage/SPEC.name),
                parameters=model.count(), peak_mlx_bytes=mx.get_peak_memory(),
                bytes=sum((stage/p.name).stat().st_size for p in (MODEL,SPEC)))


def main(smoke=False, reproduce=False):
    if not (smoke or reproduce) and (FIT.exists() or PIN.exists()):
        raise FileExistsError("First fit is immutable")
    stamp = identity()
    storage.require_space(prepare.RUN, 128*1024**2)
    data = prepare.load()
    spec = f.lexicon(data)
    articles = choice_rows(data["articles"], spec["vocab"])
    language, tasks, excluded = f.examples(data, spec)
    print("Encoded", len(language), len(tasks), "excluded", excluded, flush=True)
    planner = Planner("eco")
    with TemporaryDirectory(dir=prepare.RUN) as folder:
        stage = Path(folder)/"fit"
        stage.mkdir()
        with model_session("training", planner=planner):
            import mlx.core as mx
            mx.set_default_device(mx.gpu)
            mx.set_memory_limit(7*1024**3)
            mx.set_cache_limit(512*1024**2)
            record = run(mx, planner, stage, spec, language, tasks, articles, smoke)
        if smoke:
            return
        record.update(identity=stamp, excluded=excluded)
        if identity() != stamp:
            raise ValueError("Training inputs changed")
        if reproduce:
            original = json.loads(PIN.read_text())
            for item in (record, original):
                for key in ("masked","joint"):
                    item[key].pop("seconds")
                item.pop("peak_mlx_bytes")
            if original != record:
                raise ValueError("Fit differs")
            print("Reproduced weights, order, diagnostics and losses")
            return
        save(stage/"record.json",record)
        stage.rename(FIT)
        save(PIN,record)
        print("Trained",record["weights"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--smoke", action="store_true")
    action.add_argument("--reproduce", action="store_true")
    main(**vars(parser.parse_args()))
