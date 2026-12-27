"""Grade 24 paired programs on the withheld predicate. Only --collect runs submissions."""
import argparse
from collections import Counter
import json
from pathlib import Path

from axiom.tools import checks
from evals import nano30_tasks as grader, nano35_worker as worker, public, public_worker
from evals.nano12_controls import save
from model.nano.data import BASE as STORAGE
from model.nano11.sources import digest, normal
from model.nano35 import coding

BASE, KEY = "nano-3.4", worker.KEY
MODELS = BASE, KEY
STYLES = "specification", "email"
PIN = Path(__file__).with_name("nano35_code_dev_first.json")
REPORT = Path(__file__).with_suffix(".json")
RUN = STORAGE / "experiment35" / "code_dev"


def packet():
    rows = coding.development_cases()
    if (len(rows) != 48 or any(row["suite"] != "code" for row in rows)
            or len({r["id"] for r in rows}) != 48 or len({normal(r["prompt"]) for r in rows}) != 48
            or len({r["expected"] for r in rows}) != 24 or len({r["tests"] for r in rows}) != 24):
        raise ValueError("Incomplete Python development set")
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        if ((a["style"], b["style"]) != STYLES or a["expected"] != b["expected"]
                or a["tests"] != b["tests"]):
            raise ValueError("Unmatched development instructions")
    return rows


def identity(cases):
    parent = worker.decoder(BASE)
    files = worker.sources(Path(__file__), Path(grader.__file__), Path(checks.__file__),
                           Path(coding.__file__), Path(coding.programs.__file__), Path(coding.prior.__file__),
                           Path(parent.__file__), parent.PIN)
    models = {k: dict(worker.model(k), format="roles") for k in MODELS}
    if models[BASE]["weights"] != models[KEY]["parent"]:
        raise ValueError("Unexpected parent checkpoint")
    return dict(files=files, cases=public.digest(cases), models=models, cap=grader.CAP,
                context=grader.CONTEXT, decoding="greedy")


def responses(cases, stamp, collect):
    if collect:
        RUN.mkdir(mode=0o700, parents=True, exist_ok=True)
    first = json.loads(PIN.read_text()) if PIN.exists() or not collect else None
    if first is not None and first["identity"] != stamp:
        raise ValueError("Changed Python development inputs")
    prompts = [row["prompt"] for row in cases]
    tok = worker.nano.Tokenizer()
    lengths = [len(worker.nano.prompt_ids(tok, p, grader.CAP)) for p in prompts]
    outputs, runs = {}, {}
    for key in MODELS:
        path = RUN / (key+".json")
        if first is None and not path.exists():
            print("Generating", key, len(prompts), flush=True)
            save(path, dict(identity=stamp, arm=worker.run_prompts(prompts, key=key)))
        runs[key] = digest(path) if first is None else first["runs"][key]
        data = json.loads(public_worker.verified(path, runs[key]))
        rows = grader.validate(data["arm"], key, stamp["models"][key])
        if data["identity"] != stamp or [r["prompt_tokens"] for r in rows] != lengths:
            raise ValueError("Changed Python development responses")
        outputs[key] = rows
    seal = dict(identity=stamp, runs=runs)
    if first is None:
        save(PIN, seal)
    if json.loads(PIN.read_text()) != seal:
        raise ValueError("Different first responses")
    return outputs


def compare(hits):
    before, after = hits[BASE], hits[KEY]
    return dict(total=len(before), counts={k: sum(v) for k, v in hits.items()},
                gains=sum(b and not a for a, b in zip(before, after, strict=True)),
                losses=sum(a and not b for a, b in zip(before, after, strict=True)))


def summarize(cases, outputs, batches):
    if set(batches) != set(STYLES) or set(outputs) != set(MODELS):
        raise ValueError("Missing Python comparison")
    statuses = {k: Counter() for k in MODELS}
    hits = {}
    for i, name in enumerate(STYLES):
        group, votes = cases[i::2], batches[name]
        if len(group) != 24 or votes["positive_controls"] != 24 or set(votes["decisions"]) != set(MODELS):
            raise ValueError("Incomplete Python controls")
        hits[name] = {k: [] for k in MODELS}
        for key, decisions in votes["decisions"].items():
            if set(decisions) != {r["id"] for r in group}:
                raise ValueError("Unmatched Python decisions")
            for row, output in zip(group, outputs[key][i::2], strict=True):
                status = decisions[row["id"]]
                if status not in ("passed", "failed", "rejected") or (
                        (status == "rejected") != (grader.admissible(output["answer"]) is None)):
                    raise ValueError("Invalid Python verdict")
                statuses[key][status] += 1
                hits[name][key].append(status == "passed")
    a, b = (hits[name] for name in STYLES)
    hits["both"] = {k: [x and y for x, y in zip(a[k], b[k], strict=True)] for k in MODELS}
    hits["overall"] = {k: a[k]+b[k] for k in MODELS}
    return dict(scores={name: compare(row) for name, row in hits.items()},
                code_status={k: dict(v) for k, v in statuses.items()}, positive_controls=len(cases))


def assess(collect=False):
    if collect and REPORT.exists():
        raise FileExistsError(REPORT)
    expected = None if collect else json.loads(REPORT.read_text())
    cases = packet()
    stamp = identity(cases)
    answers = responses(cases, stamp, collect)
    first = digest(PIN)
    path = RUN / "verdicts.json"
    if collect and not path.exists():
        votes = {}
        for i, name in enumerate(STYLES):
            print("Checking", name, flush=True)
            votes[name] = grader.grade_code(cases[i::2], {k: v[i::2] for k, v in answers.items()})
        save(path, dict(first=first, batches=votes))
    sha = digest(path) if collect else expected["verdicts"]
    evidence = json.loads(public_worker.verified(path, sha))
    if evidence["first"] != first or digest(PIN) != first or stamp != identity(cases):
        raise ValueError("Changed development grading inputs")
    result = dict(first=first, verdicts=sha, **summarize(cases, answers, evidence["batches"]))
    if collect:
        save(REPORT, result)
    if result != json.loads(REPORT.read_text()):
        raise ValueError("Different development recount")
    for name, row in result["scores"].items():
        print(name, "of", row["total"], row["counts"], "gains", row["gains"], "losses", row["losses"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", action="store_true", help="generate once and grade in isolation")
    assess(parser.parse_args().collect)
