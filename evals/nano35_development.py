"""Compare free answers on article holdouts and the original 3.4 development controls."""
import argparse
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path

from axiom_resources import Planner, model_session
from evals import nano34_development as prior, public, public_worker
from evals.nano12_controls import save
from model.nano import __main__ as nano
from model.nano11.sources import digest, normal
from model.nano35 import prepare

BASE, KEY = prior.KEY, "nano-3.5"
REPORT = Path(__file__).with_suffix(".json")
FIRST = REPORT.with_name("nano35_development_first.json")
ARTICLES = REPORT.with_name("nano35_development_articles.json")
RUN = prepare.RUN / "development"
LIMIT = 32
FIELDS = ("prompt", "control", "missing")


def article_rows():
    rows = prepare.load()["articles"]
    if (len(rows) != 128 or any(kind != "article" or not q.strip() or not a.isalpha() or a not in q
                                for kind, q, a in rows)
            or len({normal(q) for _, q, _ in rows}) != 128):
        raise ValueError("Incomplete article holdout")
    return rows


def generate(key, prompts):
    if (key not in (BASE, KEY) or len(prompts) != (128 if key == BASE else 1088)
            or any(type(q) is not str or not q.strip() for q in prompts)):
        raise ValueError("Expected only unlabeled development prompts")
    if key == BASE:
        runtime = prior.runtime
    else:
        from model.nano35 import runtime
    planner = Planner("eco")
    answers = []
    with model_session("benchmark", planner=planner):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        mx.set_memory_limit(7 * 1024**3)
        mx.set_cache_limit(512 * 1024**2)
        net, tok = runtime.load(), nano.Tokenizer()
        for i, prompt in enumerate(prompts, 1):
            if planner(LIMIT).check().max_tokens < LIMIT:
                raise ValueError("Insufficient generation budget")
            ids = nano.prompt_ids(tok, prompt, LIMIT)
            answers.append(list(nano.generate_counted(mx, net, tok, ids, LIMIT)))
            if i % 200 == 0 or i == len(prompts):
                print(key, i, "of", len(prompts), flush=True)
    return answers


def validate(outputs, size):
    if len(outputs) != size or any(type(text) is not str or type(stop) is not bool or type(n) is not int
                                   or not 1 <= n <= LIMIT or not stop and n != LIMIT for text, stop, n in outputs):
        raise ValueError("Invalid development generation")
    return outputs


def responses(key, prompts, stamp, seal, collect):
    path = RUN / (key+".json")
    if collect:
        RUN.mkdir(mode=0o700, parents=True, exist_ok=True)
        if not seal.exists() and not path.exists():
            save(path, dict(identity=stamp, answers=generate(key, prompts)))
    first = json.loads(seal.read_text()) if seal.exists() or not collect else None
    sha = first["answers"] if first is not None else digest(path)
    raw = json.loads(public_worker.verified(path, sha))
    if raw["identity"] != stamp or (first is not None and first != dict(identity=stamp, answers=sha)):
        raise ValueError("Changed development responses")
    answers = validate(raw["answers"], len(prompts))
    if first is None:
        save(seal, dict(identity=stamp, answers=sha))
    return answers


def article_stamp(rows):
    paths = [Path(__file__), Path(nano.__file__), Path(prior.runtime.__file__), prior.runtime.PIN,
             prepare.PIN, prepare.PLAN, Path(prepare.__file__)]
    return dict(files=prepare.files(paths), inputs=public.digest(rows), model=prior.runtime.verify()["weights"],
                limit=LIMIT, decoding="greedy")


def earlier(rows, weight):
    """Accept only the first 3.4 answers on the exact original prompts and decoding."""
    with redirect_stdout(StringIO()):
        original = prior.run()
    first = json.loads(public_worker.verified(prior.FIRST, original["first"]))
    raw = json.loads(public_worker.verified(prior.PRIVATE, first["answers"]))
    stamp = first["identity"]
    if (raw["identity"] != stamp or stamp["model"] != weight or stamp["inputs"] != public.digest(rows)
            or stamp["limit"] != LIMIT or stamp["decoding"] != "greedy"):
        raise ValueError("Unmatched 3.4 development controls")
    return validate(raw["answers"][BASE], 960), original["scores"][BASE]


def identity(rows, articles, weight):
    from model.nano35 import runtime
    pin = runtime.verify()
    if pin["parent"] != weight:
        raise ValueError("Different 3.4 parent")
    paths = [Path(__file__), Path(prior.__file__), prior.FIRST, prior.REPORT, ARTICLES, prepare.PLAN,
             prepare.PIN, Path(runtime.__file__), runtime.PIN]
    return dict(files=prepare.files(paths), inputs=public.digest((articles, rows)), model=pin["weights"],
                parent=weight, limit=LIMIT, decoding="greedy")


def flags(rows, articles, outputs):
    article = [text.strip() == a for (_, _, a), (text, _, _) in zip(articles, outputs[:128], strict=True)]
    fields = [(i, field) for i, row in enumerate(rows) for field in FIELDS if field in row]
    answers = {key: text.strip() for key, (text, _, _) in zip(fields, outputs[128:], strict=True)}
    exact = [answers[i, "prompt"] == row["expected"] for i, row in enumerate(rows)]
    control = [answers[i, "control"] == row["expected"] for i, row in enumerate(rows)]
    missing = [answers[i, "missing"] == "unknown" for i, row in enumerate(rows) if "missing" in row]
    pairs = [a and b for a, b in zip(exact[::2], exact[1::2], strict=True)]
    by_kind = {k: [hit for row, hit in zip(rows, exact, strict=True) if row["kind"] == k]
               for k in ("direct", "join")}
    if len(exact) != 384 or any(len(group) != 192 for group in (missing, *by_kind.values())):
        raise ValueError("Incomplete structured controls")
    return dict(article=article, correct=exact, without=control, pairs=pairs, missing=missing, **by_kind)


def compare(rows, articles, outputs):
    if set(outputs) != {BASE, KEY}:
        raise ValueError("Unmatched development models")
    hits, scores = {}, {}
    for key, answers in outputs.items():
        groups = flags(rows, articles, validate(answers, 1088))
        hits[key] = groups
        delta = [int(a)-int(b) for a, b in zip(groups["correct"], groups["without"], strict=True)]
        scores[key] = dict({name: sum(values) for name, values in groups.items()},
                           advantage_ci95=prior.scores.paired_interval(delta))
    changes = {}
    for name, before in hits[BASE].items():
        after = hits[KEY][name]
        changes[name] = dict(gains=sum(b and not a for a, b in zip(before, after, strict=True)),
                             losses=sum(a and not b for a, b in zip(before, after, strict=True)))
    return dict(scores=scores, changes=changes)


def run(collect=False, articles=False):
    if (collect or articles) and REPORT.exists():
        raise FileExistsError(REPORT)
    holdout = article_rows()
    prompts = [q for _, q, _ in holdout]
    base = article_stamp(holdout)
    old = responses(BASE, prompts, base, ARTICLES, collect or articles)
    if base != article_stamp(holdout):
        raise ValueError("Changed article control inputs")
    if articles:
        print("Verified", BASE, "article responses", digest(ARTICLES))
        return
    rows = prior.packet()
    prior_answers, original = earlier(rows, base["model"])
    stamp = identity(rows, holdout, base["model"])
    combined = prompts + [row[k] for row in rows for k in FIELDS if k in row]
    new = responses(KEY, combined, stamp, FIRST, collect)
    result = dict(first=digest(FIRST), **compare(rows, holdout, {BASE: old + prior_answers, KEY: new}))
    if (original != {k: v for k, v in result["scores"][BASE].items() if k != "article"}
            or stamp != identity(rows, holdout, base["model"])):
        raise ValueError("Changed baseline or comparison inputs")
    if collect:
        save(REPORT, result)
    if json.loads(REPORT.read_text()) != result:
        raise ValueError("Different development recount")
    print(result["scores"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--collect", action="store_true", help="collect both arms once and score")
    actions.add_argument("--articles", action="store_true", help="seal only the 3.4 article responses")
    run(**vars(parser.parse_args()))
