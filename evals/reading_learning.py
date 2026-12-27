"""Measure fit to the training contrasts, without any additional optimization."""
import json
import math
from pathlib import Path

import numpy as np

from axiom_resources import Planner, model_session
from evals import reading_audit as audit
from evals.nano12_controls import save
from model.nano.tokenizer import ASSISTANT, EOS, Tokenizer
from model.nano11.sources import digest
from model.nano29 import prepare
from model.nano_lab import budget, reading_fit as fit, reading_pairs

REPORT = Path(__file__).with_name("reading_learning.json")


def summary(costs):
    """Costs in each row are correct, alternate, correct, alternate for a pair."""
    values = np.asarray(costs, dtype=float)
    if (values.ndim != 2 or values.shape[1] != 4 or not len(values)
            or not np.isfinite(values).all() or (values < 0).any()):
        raise ValueError("Invalid training costs")
    margin = values[:, 1::2] - values[:, ::2]
    hits = margin > 0
    return dict(pairs=len(values), correct=int(hits.sum()), ties=int((margin == 0).sum()),
                both=int(hits.all(axis=1).sum()), direction=int((margin.sum(axis=1) > 0).sum()),
                mean_ranking_loss=round(float(np.logaddexp(0, -margin).mean()), 6))


def measure(mx, nn, net, sequences):
    x, pos, target, valid = reading_pairs.batch(sequences)
    h, _ = net.hidden(mx.array(x[:, :-1]))
    z = h[mx.arange(len(x))[:, None], mx.array(pos)]
    logits = (z @ net.embed.weight.astype(net.dtype).T).astype(mx.float32)
    nll = nn.losses.cross_entropy(logits, mx.array(target))
    mask = mx.array(valid * (target != EOS))
    return ((nll * mask).sum(axis=1)/mask.sum(axis=1)).reshape(-1, 4).tolist()


def check(mx, nn, net, group):
    """Check a real pair against direct, unpadded, full-vocabulary model calls."""
    direct = []
    for seq in group:
        start = seq.tolist().index(ASSISTANT)
        logits = net(mx.array(seq[None, :-1]))[0][:, start:-1].astype(mx.float32)
        direct.append(nn.losses.cross_entropy(logits, mx.array(seq[None, start+1:-1])).mean().item())
    batched = measure(mx, nn, net, [group])[0]
    if not all(math.isclose(a, b, abs_tol=.025) for a, b in zip(direct, batched, strict=True)):
        raise ValueError("Inconsistent answer likelihood")


def main():
    if REPORT.exists():
        raise FileExistsError(REPORT)
    audit.audit()
    record = fit.verify()
    groups = list(reading_pairs.contrasts(prepare.read()["train_language"]))
    seqs = reading_pairs.encode(Tokenizer(), groups)
    schedule = list(budget.schedule([max(map(len, g)) for g in seqs],
                                    batch=fit.BATCH, epochs=1, seed=fit.SEED))
    results = {}
    planner = Planner("eco")
    with model_session("benchmark", planner=planner):
        import mlx.core as mx
        import mlx.nn as nn
        mx.set_default_device(mx.gpu)
        mx.set_memory_limit(7*1024**3)
        mx.set_cache_limit(512*1024**2)
        copy, _ = fit.load("copy")
        contrast, _ = fit.load("contrast")
        for key, net in (("nano-2.8", copy.base), ("copy", copy), ("contrast", contrast)):
            check(mx, nn, net, seqs[0])
            costs = []
            for i, (_, indices) in enumerate(schedule):
                if i % 16 == 0:
                    planner.before_load()
                costs.extend(measure(mx, nn, net, [seqs[j] for j in indices]))
            if len(costs) != len(groups):
                raise ValueError("Incomplete measurement")
            results[key] = summary(costs)
            print(key, results[key], flush=True)
    if fit.verify() != record:
        raise ValueError("Training evidence changed")
    save(REPORT, dict(fit=digest(fit.PIN), code=digest(Path(__file__)),
                      audit=digest(Path(audit.__file__)), results=results))


if __name__ == "__main__":
    main()
