"""Compare first recordings to a new collection after the command-line presentation fix."""
import json
import math
from pathlib import Path

from evals import nano35_tasks as tasks, nano35_replay as replay, nano35_report as report
from evals.nano12_controls import save
from model.nano11.sources import digest
from model.nano35 import prepare

PIN = Path(__file__).with_suffix(".json")
FIRST = prepare.RUN / "first"
INPUTS = (tasks.PIN, tasks.REPORT, replay.PIN, replay.REPORT, report.PIN)


def require(test, message):
    if not test:
        raise ValueError(message)


def read(path, expected):
    require(digest(path) == expected, "Changed recording")
    return json.loads(path.read_text())


def relative(path):
    return str(path.relative_to(prepare.ROOT))


def verify_stamp(before, after, script):
    """Only allow the documented change to the command-line call site."""
    name = relative(script)
    old, new = FIRST/script.name, script
    require(digest(old) == before["files"][name] and digest(new) == after["files"][name],
            "Changed source identities")
    tail = '    worker.actions.cli(__doc__, PIN, read, assess)\n'
    revised = '    from evals.nano35_cli import cli\n    cli(__doc__, PIN, read, assess, KEY)\n'
    require(old.read_text().endswith(tail) and old.read_text().removesuffix(tail)+revised == new.read_text(),
            "Other execution changes")
    require(dict(before, files={**before["files"], name:digest(new)}) == after,
            "Different model or task setup")


def equal(left, right, omit=()):
    visible = lambda value:{k:v for k,v in value.items() if k not in omit}
    require(visible(left) == visible(right), "Different observations")


def compare_votes(left, right, field):
    equal(left, right, ("identity",))
    equal(left["identity"], right["identity"], (field,))


def compare_retention(original, current):
    """Require identical sequence outcomes. Record even a one-bit prose difference."""
    first, second = original["retention"], current["retention"]
    equal(first, second, ("updated",))
    left, right = (d["past"]["retention"] for d in (original, current))
    equal(left, right, ("prose",))
    equal(left["prose"], right["prose"], ("after",))
    for raw, summary in ((first, left["prose"]), (second, right["prose"])):
        require(len(raw["updated"]) == len(raw["lengths"]) == summary["rows"]
                and sum(raw["lengths"]) == summary["targets"] > 0
                and all(math.isfinite(x) and x >= 0 for x in raw["updated"])
                and sum(raw["updated"])/summary["targets"] == summary["after"],
                "Inconsistent prose measurement")
    delta = [abs(a-b) for a,b in zip(first["updated"], second["updated"], strict=True)]
    return dict(rows=len(delta), changed=sum(d != 0 for d in delta), max_absolute=max(delta),
                first=left["prose"]["after"], second=right["prose"]["after"])


def require_match(result):
    require(result["matched"] and not result["prose"]["changed"], "Exact prose measurements differ")


def evidence(first):
    folder = FIRST if first else prepare.RUN
    location = lambda path: FIRST/path.name if first else path
    expected = json.loads((FIRST/"manifest.json").read_text())["report"] if first else digest(report.PIN)
    summary = read(location(report.PIN), expected)
    files = summary["files"]
    for name, sha in files.items():
        path = prepare.ROOT/name
        if first and (path in INPUTS or path in (Path(tasks.__file__),Path(replay.__file__))):
            path = FIRST/path.name
        require(digest(path) == sha, "Changed comparison dependency "+name)
    load = lambda p:read(location(p), files[relative(p)])
    pin, scores = load(tasks.PIN), load(tasks.REPORT)
    submissions = read(folder/"tasks/answers.json", pin["answers"])
    equal(submissions["inputs"], {k:v for k,v in pin.items() if k != "answers"})
    grades = read(folder/"tasks/verdicts.json", scores["verdicts"])
    require(grades["identity"]["first"] == scores["first"] == files[relative(tasks.PIN)],
            "Mismatched exercise grades")
    history, past = load(replay.PIN), load(replay.REPORT)
    votes = read(folder/"replay/verdicts.json", past["verdicts"])
    equal(votes["identity"]["files"], past["files"])
    require(past["files"][relative(replay.PIN)] == files[relative(replay.PIN)], "Mismatched replay grades")
    records = {}
    for name in ("generation","retention"):
        payload = read(folder/"replay"/(name+".json"),history["runs"][name])
        equal(payload["identity"], history["identity"])
        records[name] = payload["run"]
    return dict(top=summary, tasks=pin, scores=scores, exercises=submissions["arm"], grades=grades,
                history=history, past=past, votes=votes, **records)


def compare():
    original, current = evidence(True), evidence(False)
    for kind, module in (("tasks",tasks), ("history",replay)):
        verify_stamp(original[kind]["identity"], current[kind]["identity"], Path(module.__file__))
    equal(original["tasks"],current["tasks"],("identity","answers"))
    equal(original["exercises"], current["exercises"])
    prose = compare_retention(original, current)
    equal(original["generation"],current["generation"],("metrics",))
    equal(original["generation"]["metrics"],current["generation"]["metrics"],
          ("peak_mlx_bytes","generation_seconds"))
    compare_votes(original["grades"], current["grades"], "first")
    compare_votes(original["votes"], current["votes"], "files")
    equal(original["scores"],current["scores"],("first","verdicts"))
    equal(original["past"],current["past"],("files","verdicts","metrics","retention"))
    equal(original["past"]["files"],current["past"]["files"],
          (relative(replay.PIN), relative(Path(replay.__file__))))
    equal(original["top"],current["top"],("files",))
    updated = [*INPUTS[:-1], Path(tasks.__file__), Path(replay.__file__)]
    equal(original["top"]["files"],current["top"]["files"],tuple(map(relative,updated)))
    result = dict(files=prepare.files([*INPUTS, Path(__file__), prepare.ROOT/"evals/nano35_cli.py"]),
                  original=json.loads((FIRST/"manifest.json").read_text()),
                  exercises=len(original["exercises"]["rows"]),
                  generated=len(original["generation"]["cases"]), prose=prose,
                  sequences=original["past"]["retention"]["total"], matched=prose["changed"] == 0)
    if not PIN.exists():
        save(PIN,result)
    require(json.loads(PIN.read_text()) == result, "Changed comparison")
    print(result["exercises"],"exercise and",result["generated"],"replay outputs matched")
    print(result["sequences"],"sequence decisions matched. Prose",prose)
    require_match(result)


if __name__ == "__main__":
    compare()
