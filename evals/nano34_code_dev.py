"""Compare 32 reserved programs in three new phrasings. Only --collect generates and grades."""
import argparse
from collections import Counter
import json
from pathlib import Path

from axiom.tools import checks
from evals import nano30_tasks as grader, public, public_worker
from evals.nano12_controls import save
from model.nano import __main__ as nano
from model.nano.data import BASE as STORAGE
from model.nano11.sources import digest
from model.nano26.prepare import files
from model.nano34 import coding

BASE, KEY = "nano-3.3", "nano-3.4"
MODELS = (BASE, KEY)
PIN = Path(__file__).with_name("nano34_code_dev_first.json")
REPORT = Path(__file__).with_suffix(".json")
RUN = STORAGE / "experiment34" / "code_dev"


def packet():
    cases = coding.development_cases()
    if (len(cases) != 96 or len({r["id"] for r in cases}) != 96
            or len({r["prompt"] for r in cases}) != 96 or len({r["expected"] for r in cases}) != 32):
        raise ValueError("Incomplete development packet")
    for i in range(0, len(cases), 3):
        group = cases[i:i+3]
        if ([r["style"] for r in group] != [0, 1, 2] or len(group[0]["tests"]) != 10
                or any(r["tests"] != group[0]["tests"] or r["expected"] != group[0]["expected"]
                       for r in group)):
            raise ValueError("Mismatched development instructions")
        # These literals come only from the authored integer-list oracle.
        assertions = []
        for (values,), expected in group[0]["tests"]:
            assertions.append(f"actual = process({values!r})\nassert type(actual) is {type(expected).__name__} "
                              f"and actual == {expected!r}")
        for row in group:
            row["tests"] = "\n".join(assertions)
    return cases


def model(key):
    from model.nano33 import runtime as prior
    from model.nano34 import runtime
    return {BASE: prior, KEY: runtime}[key]


def model_id(key):
    record = model(key).verify()
    return dict(weights=record["weights"], parent=record["parent"], format="roles")


def identity(cases):
    from model.nano34 import prepare
    paths = [Path(__file__), Path(grader.__file__), Path(checks.__file__), Path(nano.__file__),
             Path(coding.__file__), Path(coding.programs.__file__), prepare.PLAN, prepare.PIN]
    for key in MODELS:
        paths.extend((Path(model(key).__file__), model(key).PIN))
    models = {k: model_id(k) for k in MODELS}
    if models[KEY]["parent"] != models[BASE]["weights"]:
        raise ValueError("Unexpected parent checkpoint")
    return dict(files=files(paths), cases=public.digest(cases), models=models, cap=grader.CAP,
                context=grader.CONTEXT, decoding="greedy")


def generate(key, prompts):
    """Each model sees only prompt strings, with each cache starting empty."""
    if key not in MODELS or len(prompts) != 96 or any(type(q) is not str or not q.strip() for q in prompts):
        raise ValueError("Expected only unlabeled development prompts")
    planner = grader.Planner("eco")
    with grader.model_session("benchmark", planner=planner):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        mx.set_memory_limit(7 * 1024**3)
        mx.set_cache_limit(512 * 1024**2)
        info, tok, net = model_id(key), nano.Tokenizer(), model(key).load()
        rows = []
        for i, text in enumerate(prompts):
            if planner(grader.CAP).check().max_tokens < grader.CAP:
                raise ValueError("Insufficient generation budget")
            ids = nano.prompt_ids(tok, text, grader.CAP)
            answer, stop, count = nano.generate_counted(mx, net, tok, ids, grader.CAP)
            rows.append(dict(index=i % 48, prompt_tokens=len(ids), generation_tokens=count,
                             answer=answer, stopped=stop))
    return dict(key=key, info=info, rows=rows)


def responses(cases, stamp, collect):
    if collect:
        RUN.mkdir(mode=0o700, parents=True, exist_ok=True)
    initial = json.loads(PIN.read_text()) if PIN.exists() or not collect else None
    if initial is not None and initial["identity"] != stamp:
        raise ValueError("Changed development inputs")
    outputs, runs = {}, {}
    prompts = [r["prompt"] for r in cases]
    tok = nano.Tokenizer()
    lengths = [len(nano.prompt_ids(tok, p, grader.CAP)) for p in prompts]
    for key in MODELS:
        path = RUN / (key+".json")
        if initial is None and not path.exists():
            print("Generating", key, len(prompts), flush=True)
            save(path, dict(identity=stamp, arm=generate(key, prompts)))
        runs[key] = digest(path) if initial is None else initial["runs"][key]
        data = json.loads(public_worker.verified(path, runs[key]))
        arm = data["arm"]
        if data["identity"] != stamp or len(arm["rows"]) != 96:
            raise ValueError("Changed development answers")
        for i in (0, 48):
            grader.validate(dict(arm, rows=arm["rows"][i:i+48]), key, stamp["models"][key])
        if [r["prompt_tokens"] for r in arm["rows"]] != lengths:
            raise ValueError("Changed development tokenization")
        outputs[key] = arm["rows"]
    seal = dict(identity=stamp, runs=runs)
    if initial is None:
        save(PIN, seal)
    if seal != json.loads(PIN.read_text()):
        raise ValueError("Changed first responses")
    return outputs


def compare(hits):
    earlier, current = hits[BASE], hits[KEY]
    return dict(total=len(earlier), counts={k: sum(v) for k, v in hits.items()},
                gains=sum(b and not a for a, b in zip(earlier, current, strict=True)),
                losses=sum(a and not b for a, b in zip(earlier, current, strict=True)))


def summarize(cases, outputs, batches):
    if len(batches) != 4 or set(outputs) != set(MODELS):
        raise ValueError("Incomplete Python comparison")
    statuses = {k: [] for k in MODELS}
    for i, votes in enumerate(batches):
        part = slice(24*i, 24*i+24)
        if votes["positive_controls"] != 24 or set(votes["decisions"]) != set(MODELS):
            raise ValueError("Missing Python controls")
        for key, verdicts in votes["decisions"].items():
            if set(verdicts) != {r["id"] for r in cases[part]}:
                raise ValueError("Unmatched Python verdicts")
            for row, answer in zip(cases[part], outputs[key][part], strict=True):
                status = verdicts[row["id"]]
                if status not in ("passed", "failed", "rejected") or (
                        (status == "rejected") != (grader.admissible(answer["answer"]) is None)):
                    raise ValueError("Invalid execution status")
                statuses[key].append(status)
    hits = {k: [v == "passed" for v in values] for k, values in statuses.items()}
    scores = {f"style_{i}": compare({k: v[i::3] for k, v in hits.items()}) for i in range(3)}
    scores["overall"] = compare(hits)
    scores["complete"] = compare({k: [all(v[i:i+3]) for i in range(0, 96, 3)] for k, v in hits.items()})
    return dict(scores=scores, code_status={k: dict(Counter(v)) for k, v in statuses.items()},
                positive_controls=96)


def assess(collect=False):
    if collect and REPORT.exists():
        raise FileExistsError(REPORT)
    previous = None if collect else json.loads(REPORT.read_text())
    cases = packet()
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
        raise ValueError("Changed grading inputs")
    result = dict(first=first, verdicts=sha, **summarize(cases, answers, evidence["batches"]))
    if collect:
        save(REPORT, result)
    if result != json.loads(REPORT.read_text()):
        raise ValueError("Development recount differs")
    for name, row in result["scores"].items():
        print(name, "of", row["total"], row["counts"], "gains", row["gains"], "losses", row["losses"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", action="store_true", help="generate once and grade in isolation")
    assess(parser.parse_args().collect)
