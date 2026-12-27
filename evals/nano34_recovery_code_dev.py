"""Check the recovery and a new 3.3 run on the original development programs."""
import argparse
import json
from pathlib import Path

from evals import nano34_code_dev as original, nano34_recovery_worker as worker
from evals.nano34_code_dev import BASE, digest, grader, nano, public, public_worker, save
from model.nano34 import prepare

KEY = worker.KEY
MODELS = (BASE, KEY)
PIN = Path(__file__).with_name("nano34_recovery_code_dev_first.json")
REPORT = Path(__file__).with_suffix(".json")
RUN = prepare.RUN / "recovery_code_dev"


def relabel(value, source=KEY, target=original.KEY):
    """Change model slots only in memory, rejecting stale or mixed labels."""
    if isinstance(value, dict):
        if target in value:
            raise ValueError("Unexpected comparison slot")
        return {target if k == source else k: relabel(v, source, target) for k, v in value.items()}
    if isinstance(value, list):
        return [relabel(v, source, target) for v in value]
    return value


def restore(result):
    return relabel(result, original.KEY, KEY)


def identity(cases):
    candidate = dict(worker.model(), format="roles")
    parent = original.model(BASE)
    baseline = original.model_id(BASE)
    if baseline["weights"] != candidate["parent"]:
        raise ValueError("Unexpected recovery parent")
    stamp = worker.sources(Path(__file__), Path(original.__file__), Path(grader.__file__),
                           Path(original.checks.__file__), Path(nano.__file__), Path(original.coding.__file__),
                           Path(original.coding.programs.__file__), Path(parent.__file__), parent.PIN)
    return dict(files=stamp, cases=public.digest(cases), models={BASE: baseline, KEY: candidate},
                cap=grader.CAP, context=grader.CONTEXT, decoding="greedy")


def generate(key, prompts):
    if key not in MODELS or len(prompts) != 96 or any(type(q) is not str or not q.strip() for q in prompts):
        raise ValueError("Expected only unlabeled recovery prompts")
    return original.generate(key, prompts) if key == BASE else worker.run_prompts(prompts)


def responses(cases, stamp, collect):
    if collect:
        RUN.mkdir(mode=0o700, parents=True, exist_ok=True)
    first = json.loads(PIN.read_text()) if PIN.exists() or not collect else None
    if first is not None and first["identity"] != stamp:
        raise ValueError("Changed recovery inputs")
    prompts = [r["prompt"] for r in cases]
    tok = nano.Tokenizer()
    lengths = [len(nano.prompt_ids(tok, p, grader.CAP)) for p in prompts]
    outputs, runs = {}, {}
    for key in MODELS:
        path = RUN / (key+".json")
        if first is None and not path.exists():
            print("Generating", key, len(prompts), flush=True)
            save(path, dict(identity=stamp, arm=generate(key, prompts)))
        runs[key] = digest(path) if first is None else first["runs"][key]
        data = json.loads(public_worker.verified(path, runs[key]))
        arm = data["arm"]
        if data["identity"] != stamp or [r["prompt_tokens"] for r in arm["rows"]] != lengths:
            raise ValueError("Unmatched recovery answers")
        for i in (0, 48):
            grader.validate(dict(arm, rows=arm["rows"][i:i+48]), key, stamp["models"][key])
        outputs[key] = arm["rows"]
    seal = dict(identity=stamp, runs=runs)
    if first is None:
        save(PIN, seal)
    if seal != json.loads(PIN.read_text()):
        raise ValueError("Changed recovery responses")
    return outputs


def assess(collect=False):
    if collect and REPORT.exists():
        raise FileExistsError(REPORT)
    previous = None if collect else json.loads(REPORT.read_text())
    cases = original.packet()
    stamp = identity(cases)
    answers = responses(cases, stamp, collect)
    first = digest(PIN)
    path = RUN / "verdicts.json"
    if collect and not path.exists():
        votes = []
        for i in range(0, 96, 24):
            print("Checking", i+24, "of 96", flush=True)
            votes.append(grader.grade_code(cases[i:i+24], {k: v[i:i+24] for k, v in answers.items()}))
        save(path, dict(first=first, batches=votes))
    sha = digest(path) if collect else previous["verdicts"]
    evidence = json.loads(public_worker.verified(path, sha))
    if evidence["first"] != first or digest(PIN) != first or stamp != identity(cases):
        raise ValueError("Changed recovery grading inputs")
    summary = original.summarize(cases, relabel(answers), relabel(evidence["batches"]))
    result = dict(first=first, verdicts=sha, **restore(summary))
    if collect:
        save(REPORT, result)
    if result != json.loads(REPORT.read_text()):
        raise ValueError("Changed development recount")
    for name, row in result["scores"].items():
        print(name, "of", row["total"], row["counts"], "gains", row["gains"], "losses", row["losses"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", action="store_true", help="generate once and grade in isolation")
    assess(parser.parse_args().collect)
