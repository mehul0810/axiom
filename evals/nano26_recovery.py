"""Replay the original numeric-answer protection. All of these cases are exposed."""
import json
from pathlib import Path

from evals import nano26 as primary, nano26_confirmation as confirmation
from evals import nano26_history as history, nano26_collect as collect
from evals import nano26_grades as grades, nano26_worker as worker, public_worker, unseen22
from evals.nano12_controls import save
from model.nano11.sources import digest
from model.nano26 import guarded, runtime

BASE, KEY = worker.BASE, worker.KEY
REPORT = Path(__file__).with_suffix(".json")


def restore(text, before, after):
    draft = (before["answer"], before["finish_reason"] == "stop",
             before["generation_tokens"], before["route"])
    return before if guarded.preserved.protect(text, draft) else after


def apply(groups, arms):
    """Choose only between sealed replies, then check against the new serving code."""
    base, trial = arms[BASE], arms[KEY]
    result = dict(arms)
    result[KEY] = {}
    tok = worker.nano.Tokenizer()
    for name, cases in groups.items():
        replies = []
        for case, a, b in zip(cases, base[name], trial[name], strict=True):
            ids = worker.nano.prompt_ids(tok, case["prompt"], worker.CAP)
            replies.append(restore(tok.decode(ids[2:-1]), a, b))
        result[KEY][name] = replies
    collect.replay(groups, result, guarded.Decoder(None, json.loads(runtime.PARAMS.read_text())))
    return result


def literal(rows, arms, group="reading"):
    if any(c["suite"] != "instruction" or c["form"] != "literal" for c in rows):
        raise ValueError("Expected literal grading")
    items = []
    for i, case in enumerate(rows):
        answers = {key: dict(id=case["id"], suite="instruction",
                             passed=unseen22.grade(case, data[group][i]["answer"]))
                   for key, data in arms.items()}
        items.append((case, answers))
    return grades._report(items, paired=True)


def replay_history(pins, original):
    record = json.loads(public_worker.verified(history.path(), pins["history"]))
    groups = history.inputs()
    tasks = history.packet(groups)
    if record["identity"] != pins["identity"] or record["packet"] != history.public.digest(tasks):
        raise ValueError("Changed prior decisions")
    params = json.loads(runtime.PARAMS.read_text())
    prior = history.replay(tasks, record["proposals"], runtime.Decoder(None, params))
    tok = worker.nano.Tokenizer()
    rows = []
    for r in record["proposals"]:
        case = tasks[r["index"]][1]
        ids = worker.nano.prompt_ids(tok, case["prompt"], history.cap(case))
        rows.append(dict(r, after=restore(tok.decode(ids[2:-1]), r["before"], r["after"])))
    changes = history.replay(tasks, rows, guarded.Decoder(None, params))
    if any(history.is_code(c) for _,c,r in prior):
        raise ValueError("Changed code requires separate verified grading")
    baseline = json.loads(history.trial.REPORT.read_text())["history"]
    trial = history.summarize(tasks, prior, baseline, {})
    if any(original[k] != value for k,value in trial.items()):
        raise ValueError("Original transition counts did not reproduce")
    numeric = [[c.get("group") if name == "extra" else name, c["id"]] for name,c,row in prior
               if any(d.isdigit() for d in row["before"]["answer"])]
    repaired = history.summarize(tasks, changes, baseline, {})
    return dict(repaired, numeric_changes=len(numeric),
                previous_numeric_losses=sum(k in numeric for k in original["lost_ids"]))


def recount():
    stamp = guarded.verify()
    tasks, arms, _, pins = collect.read()
    previous = json.loads(primary.REPORT.read_text())
    if previous["first"] != digest(collect.PINS):
        raise ValueError("Changed primary report")
    original = previous["history"]
    restored = apply(tasks, arms)
    verdicts = json.loads(public_worker.verified(primary.VERDICTS, previous["verdicts"]))
    if grades.submissions(tasks, arms) != grades.submissions(tasks, restored):
        raise ValueError("Cannot transfer verdicts to different submissions")
    scores = grades.score(tasks, restored, verdicts["answers"])
    earlier = replay_history(pins, original)
    primary.check_public(scores, earlier)
    extra = confirmation.confirm26.cases()
    if confirmation.score(extra) != json.loads(confirmation.REPORT.read_text()):
        raise ValueError("Changed second assessment")
    reference = confirmation.verified(extra, json.loads(confirmation.PINS.read_text()))
    repeated = literal(extra, apply(dict(reading=extra), reference))
    if guarded.verify() != stamp:
        raise ValueError("Recovery changed")
    return dict(guarded=stamp, source=digest(Path(__file__)), original=digest(primary.REPORT),
                confirmation=digest(confirmation.REPORT), history=earlier,
                public=scores["public"], reading=scores["reading"], broad=scores["broad"],
                fresh=scores["fresh"], repeat=repeated, exposed=True, promote=False)


if __name__ == "__main__":
    report = recount()
    if not REPORT.exists():
        save(REPORT, report)
    if json.loads(REPORT.read_text()) != report:
        raise ValueError("Recovery differs from the saved report")
    print("History", {k: report["history"][k] for k in ("gains","losses","pending","rerouted")})
    for k in ("public","reading","broad","fresh","repeat"):
        print(k, report[k]["counts"][KEY], report[k].get("complete", {}).get(KEY))
