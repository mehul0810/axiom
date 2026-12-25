"""Public pilot comparing raw Axiom 65M and 156M with raw Qwen3.5-4B as an external reference."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from evals import public_code, public_repoqa, public_tasks, public_worker

CACHE = public_worker.LOCAL / "public"
ROLES = {"axiom65": "raw_baseline", "axiom156": "raw_candidate", "qwen35-4b": "external_reference"}
SUITES = {
    "humanevalplus": public_code, "mbppplus": public_code, "polyglot": public_code,
    "repoqa": public_repoqa, "ifeval": public_tasks, "bfcl": public_tasks, "gsm8k": public_tasks,
}


def packet(cache, prepare=False):
    cases = []
    for module in dict.fromkeys(SUITES.values()):
        if prepare:
            module.prepare(cache)
        cases.extend(module.cases(cache))
    if (Counter(c["suite"] for c in cases) != {s: 3 for s in SUITES}
            or len({c["id"] for c in cases}) != len(cases)):
        raise ValueError("Public pilot requires three unique cases per suite")
    return cases


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def infer(model, prompts):
    # Only public inputs cross into the model worker. Never send tests or keys.
    process = subprocess.run([sys.executable, "-IB", public_worker.__file__, model],
                             text=True, input=json.dumps(prompts), stdout=subprocess.PIPE,
                             timeout=1200, check=True)
    return json.loads(process.stdout)


def compare(cases):
    prompts = [dict(id=c["id"], prompt=c["prompt"]) for c in cases]
    report = dict(protocol="axiom-public-pilot-v1", context=public_worker.CONTEXT,
                  max_tokens=public_worker.CAP, device="gpu", decoding="greedy",
                  packet_sha256=digest(prompts), modules={}, models=[])
    for module in (Path(__file__), Path(public_worker.__file__),
                   public_worker.ROOT / "model/qwen_eval/run.py",
                   public_worker.ROOT / "src/axiom/tools/checks.py",
                   *(Path(m.__file__) for m in set(SUITES.values()))):
        report["modules"][module.name] = hashlib.sha256(module.read_bytes()).hexdigest()
    for model in public_worker.MODELS:
        print(f"Running {model}", file=sys.stderr, flush=True)
        run = infer(model, prompts)
        rows = run["cases"]
        if run["model"] != model or [r["id"] for r in rows] != [c["id"] for c in cases]:
            raise ValueError("Missing, mismatched or reordered public results")
        scores = dict.fromkeys(SUITES, 0)
        for case, row in zip(cases, rows, strict=True):
            if row["finish_reason"] not in ("stop", "length") or not isinstance(row["answer"], str):
                raise ValueError("Invalid model completion")
            suite = case["suite"]
            passed = SUITES[suite].grade(case, row["answer"])
            row.update(suite=suite, passed=passed, prompt_sha256=digest(case["prompt"]))
            scores[suite] += int(passed)
        run.update(role=ROLES[model], scores=scores, passed=sum(scores.values()))
        report["models"].append(run)
    return report


def main(argv):
    parser = argparse.ArgumentParser(prog="axiom bench --public", description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true", help="download and verify public data only")
    mode.add_argument("--check", action="store_true", help="verify the local packet offline")
    mode.add_argument("--output", type=Path, help="run all models offline and save a new private JSON report")
    args = parser.parse_args(argv)
    try:
        cases = packet(CACHE, args.prepare)
        if not args.output:
            print(f"Verified {len(cases)} cases across {len(SUITES)} suites")
            return 0
        if args.output.exists() or not args.output.parent.is_dir():
            parser.error("Choose a new report path in an existing directory.")
        report = compare(cases)
        with os.fdopen(os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as out:
            json.dump(report, out, indent=2)
        for run in report["models"]:
            print(run["model"], f'{run["passed"]}/{len(cases)}', run["scores"])
    except (OSError, RuntimeError, ValueError, KeyError, subprocess.SubprocessError) as error:
        parser.error(str(error))
    return 0
