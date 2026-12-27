"""Measure word selection with and without pretraining. No candidate selection or new answers."""
from collections import Counter, defaultdict
import json
from pathlib import Path

from axiom_resources import Planner, model_session
from evals import nano35_reading as reading
from evals.nano12_controls import save
from model.nano35 import corpus, decoder, features, prepare, runtime, train

REPORT = Path(__file__).with_suffix(".json")


def coverage(data, articles):
    """Count only titles actually represented after all screens and the development cap."""
    titles = defaultdict(set)
    for split, title, passage, _ in articles:
        titles[passage].add((split,title))
    result = {}
    for source, split in (("train","train"), ("articles","dev")):
        distinct = set()
        for k,q,_ in data[source]:
            if k != "article":
                continue
            matches = set().union(*(titles.get(line, set()) for line in q.splitlines()))
            if len(matches) != 1:
                raise ValueError("Missing or ambiguous source document")
            actual,title = matches.pop()
            if split != actual:
                raise ValueError("Wrong title partition")
            distinct.add(title)
        result[split] = distinct
    if result["train"] & result["dev"]:
        raise ValueError("Shared article")
    return {k:len(v) for k,v in result.items()}


def selected(mx, model, vocab, rows):
    """No answer options or parent outputs enter this forward pass."""
    stats = Counter()
    hits = []
    for q, expected in rows:
        raw, ids, shape = features.words(q, vocab)
        feats = mx.array(shape[None])
        h = model.hidden(mx.array(ids[None]), feats, mx.array([len(ids)]))
        routes, energy = model.scores(h, feats)
        route = mx.softmax(routes[0])[features.READ].item()
        p = mx.softmax(energy[0])
        position = int(p.argmax().item())
        valid = bool(shape[position,0])
        confident = valid and route >= decoder.MIN_ROUTE and p[position].item() >= decoder.MIN_WORD
        correct = valid and raw[position-1] == expected
        available = any(w == expected and shape[i,0] for i,w in enumerate(raw,1))
        hits.append(correct)
        stats.update(total=1, available=int(available), preferred=int(correct),
                     confident=int(confident), confident_correct=int(correct and confident))
    return dict(stats), hits


def compare(before, after):
    pairs = list(zip(before, after, strict=True))
    return dict(gains=sum(not a and b for a,b in pairs), losses=sum(a and not b for a,b in pairs))


def run():
    if REPORT.exists():
        raise FileExistsError(REPORT)
    paths = [Path(__file__), train.PIN, runtime.PIN, prepare.PIN, reading.FIRST, reading.REPORT]
    stamp = prepare.files(paths)
    model = runtime.verify()
    fit = json.loads(train.PIN.read_text())
    data = prepare.load()
    titles = coverage(data, corpus.articles())
    spec = features.lexicon(data)
    if spec != json.loads(train.SPEC.read_text()):
        raise ValueError("Changed vocabulary")
    _, tasks, excluded = features.examples(data, spec)
    if excluded != fit["excluded"]:
        raise ValueError("Different supervised inputs")
    # Load the held panel only after the comparison has been collected and frozen.
    fresh, _, _, _, _ = reading.reader.control_inputs()
    if (prepare.public.digest(fresh) != json.loads(prepare.PIN.read_text())["held"]
            or json.loads(reading.FIRST.read_text())["models"][reading.KEY]["weights"] != model["weights"]):
        raise ValueError("Mismatched comparison")
    panels = dict(articles=[(q,a) for _,q,a in data["articles"]],
                  primary=[(r["prompt"],r["expected"]) for r in fresh[:80]],
                  crossover=[(r["prompt"],r["expected"]) for r in fresh[80:]])
    planner = Planner("eco")
    with model_session("training", planner=planner):
        import mlx.core as mx
        from model.nano35.network import Joint
        mx.set_default_device(mx.gpu)
        mx.set_memory_limit(7*1024**3)
        mx.set_cache_limit(512*1024**2)
        mx.random.seed(prepare.SEED)
        control = Joint(spec)
        mx.eval(control.parameters())
        articles = train.choice_rows(data["articles"],spec["vocab"])
        if train.inspect(mx,control,articles,planner) != fit["article_selection"]["initial"]:
            raise ValueError("Different initialization")
        guards = [r for r in tasks if r[2] == features.PRESERVE]
        schedule = train.phase(mx, planner, control, tasks, True, guards, False)
        if schedule["order"] != fit["joint"]["order"]:
            raise ValueError("Different supervised schedule")
        candidate = Joint(spec)
        candidate.load_weights(str(train.MODEL), strict=True)
        result = {}
        for name, rows in panels.items():
            planner.before_load()
            baseline, before = selected(mx, control, spec["vocab"], rows)
            trained, after = selected(mx, candidate, spec["vocab"], rows)
            result[name] = dict(supervised_only=baseline, pretrained=trained, **compare(before,after))
        if result["articles"]["pretrained"]["preferred"] != 128-fit["article_selection"]["final"]["errors"]:
            raise ValueError("Incorrect article comparison")
    if stamp != prepare.files(paths) or runtime.verify() != model:
        raise ValueError("Changed inputs")
    save(REPORT,dict(files=stamp, titles=titles, supervised_schedule=schedule, selection=result))
    print("Matched selection diagnostic",result)


if __name__ == "__main__":
    run()
