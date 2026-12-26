"""Fit a span model once. Set the blend and decision margin on development only."""
import json
from pathlib import Path

from axiom_resources import Planner, model_session
from model.nano import __main__ as nano
from model.nano11.sources import digest
from model.nano25 import reader, runtime as prior
from . import prepare, selector

PIN = prepare.HERE / "reader_fit.json"
PARAMS = prepare.RUN / "selector.json"


def identity():
    prior.verify()
    return prepare.files([Path(__file__), Path(selector.__file__), Path(reader.__file__),
                          prior.PIN, prepare.DATA, prepare.REVIEW, prepare.controls.PINS])


def evaluate(tok, params, examples):
    stats = dict(proposals=0, changed=0, exact=0, pairs=0, losses=0, abstained=0,
                 gained=0, first_tokens=0, extra_tokens=0)
    hits = []
    for options, before, answer in examples:
        choice = selector.propose(params, options)
        after = selector.apply(tok, before, choice, 384)
        hits.append(after[0].strip() == answer and after[1])
        prior_hit = before[0].strip() == answer and before[1]
        stats["proposals"] += choice is not None
        stats["changed"] += before != after
        stats["abstained"] += after[3] == "abstain"
        stats["losses"] += prior_hit and not hits[-1]
        stats["gained"] += not prior_hit and hits[-1]
        stats["first_tokens"] += before[2]
        stats["extra_tokens"] += after[2] - before[2]
    stats["exact"] = sum(hits)
    stats["pairs"] = sum(a and b for a, b in zip(hits[::2], hits[1::2], strict=True))
    return stats


def calibrate(tok, examples, old, new):
    trials = []
    for blend in (0., .25, .5, .75, 1.):
        weights = [(1-blend)*a + blend*b for a, b in zip(old, new, strict=True)]
        for margin in (0., .25, .5, 1., 2., 4.):
            params = dict(weights=weights, margin=margin)
            row = dict(blend=blend, margin=margin, **evaluate(tok, params, examples))
            trials.append((row, params))
    eligible = [(r, p) for r, p in trials if r["losses"] == 0]
    if not eligible:
        raise ValueError("No selector preserves development answers")
    best, params = min(eligible, key=lambda t: (-t[0]["pairs"], -t[0]["exact"], t[0]["changed"],
                                                -t[0]["margin"], -t[0]["blend"]))
    return best, params, [r for r, p in trials]


def main():
    if PIN.exists():
        raise FileExistsError(PIN)
    stamp = identity()
    pool = prepare.read()
    rows = list(selector.eligible(pool["diverse"]))
    if len(rows) < 2000 or len({k for k, _, _ in rows}) != 12:
        raise ValueError("Inadequate span coverage")
    trained = reader.fit(rows)["weights"]
    previous = json.loads(prior.PARAMS.read_text())["weights"]
    planner, tok = Planner("eco"), nano.Tokenizer()
    examples = []
    with model_session("benchmark", planner=planner):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        policy = prior.load()
        for _, text, answer in pool["dev"]:
            if planner(384).check().max_tokens < 384:
                raise ValueError("Insufficient response budget")
            ids = nano.prompt_ids(tok, text, 384)
            before = policy.generate(mx, tok, ids, 384)
            examples.append((selector.scores(tok.decode(ids[2:-1])), before, answer))
    baseline = evaluate(tok, {}, [(None, b, a) for _, b, a in examples])
    best, params, trials = calibrate(tok, examples, previous, trained)
    if identity() != stamp:
        raise ValueError("Calibration inputs changed")
    if not PARAMS.exists():
        prepare.save(PARAMS, params)
    if PARAMS.read_bytes() != json.dumps(params, indent=2).encode():
        raise ValueError("An interrupted selection contains different parameters")
    record = dict(identity=stamp, params=digest(PARAMS), fit=len(rows), pool=len(pool["diverse"]),
                  development=len(examples), before=baseline, best=best, trials=trials)
    prepare.save(PIN, record)
    print("Development", baseline, best)


if __name__ == "__main__":
    main()
