"""Compare raw Axiom 65M, 156M and optional Nano with external raw Qwen3.5-4B."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from evals import public_code, public_repoqa, public_tasks, public_transfer, public_worker

CACHE = public_worker.LOCAL / "public"
ROLES = {"axiom65": "raw_baseline", "axiom156": "raw_candidate", "qwen35-4b": "external_reference",
         public_worker.NANO: "nano_candidate"}
SUITES = {
    "humanevalplus": public_code, "mbppplus": public_code, "polyglot": public_code,
    "repoqa": public_repoqa, "ifeval": public_tasks, "bfcl": public_tasks, "gsm8k": public_tasks,
}


def packet(cache, prepare=False, expanded=False):
    cases = []
    for module in dict.fromkeys(SUITES.values()):
        if prepare:
            module.prepare(cache)
        cases.extend(module.cases(cache, expanded=expanded))
    count = 10 if expanded else 3
    if (Counter(c["suite"] for c in cases) != dict.fromkeys(SUITES, count)
            or len({c["id"] for c in cases}) != len(cases)):
        raise ValueError(f"Public packet requires {count} unique cases per suite")
    return cases


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def infer(model, prompts, nano=None):
    # Only input IDs and prompts cross into the model worker. Never send tests or keys.
    command = [sys.executable, "-IB", public_worker.__file__, model]
    if nano:
        command.append(nano)
    process = subprocess.run(command,
                             text=True, input=json.dumps(prompts), stdout=subprocess.PIPE,
                             timeout=1200, check=True)
    return json.loads(process.stdout)


def compare(cases, *, nano=None, expanded=False, transfer=False):
    suites = SUITES
    protocol = "axiom-public-expanded-v1" if expanded else "axiom-public-pilot-v1"
    if transfer:
        suites = dict.fromkeys(public_transfer.SUITES, public_transfer)
        protocol = "axiom-nano-transfer-v1"
    prompts = [dict(id=c["id"], prompt=c["prompt"]) for c in cases]
    report = dict(protocol=protocol, context=public_worker.CONTEXT,
                  max_tokens=public_worker.CAP, device="gpu", decoding="greedy",
                  packet_sha256=digest(prompts), modules={}, models=[])
    for module in (Path(__file__), Path(public_worker.__file__),
                   public_worker.ROOT / "model/qwen_eval/run.py",
                   public_worker.ROOT / "src/axiom/tools/checks.py",
                   *(Path(m.__file__) for m in set(suites.values()))):
        report["modules"][module.name] = hashlib.sha256(module.read_bytes()).hexdigest()
    if transfer:
        report["modules"][public_transfer.PACKET.name] = public_transfer.SHA256
    models = public_worker.MODELS
    if nano:
        models += (public_worker.NANO,)
    for model in models:
        print(f"Running {model}", file=sys.stderr, flush=True)
        if model == public_worker.NANO:
            run = infer(model, prompts, nano)
            if run["provenance"]["weights"] != nano:
                raise ValueError("Mismatched Nano weights")
        else:
            run = infer(model, prompts)
        rows = run["cases"]
        if run["model"] != model or [r["id"] for r in rows] != [c["id"] for c in cases]:
            raise ValueError("Missing, mismatched or reordered public results")
        scores = dict.fromkeys(suites, 0)
        for case, row in zip(cases, rows, strict=True):
            if row["finish_reason"] not in ("stop", "length") or not isinstance(row["answer"], str):
                raise ValueError("Invalid model completion")
            suite = case["suite"]
            passed = suites[suite].grade(case, row["answer"])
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
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--expanded", action="store_true", help="run ten public cases per suite")
    selection.add_argument("--transfer", action="store_true", help="use the separate frozen Nano packet")
    parser.add_argument("--nano", metavar="SHA256", help="also evaluate the local Nano 1.0 export at this digest")
    args = parser.parse_args(argv)
    if args.prepare and (args.transfer or args.nano is not None):
        parser.error("Preparation downloads public data only. Use --check or --output.")
    try:
        if args.nano is not None:
            public_worker.nano_weights(args.nano)
        cases = public_transfer.cases() if args.transfer else packet(CACHE, args.prepare, args.expanded)
        if not args.output:
            print(f"Verified {len(cases)} cases across {len({c['suite'] for c in cases})} suites")
            return 0
        if args.output.exists() or not args.output.parent.is_dir():
            parser.error("Choose a new report path in an existing directory.")
        report = compare(cases, nano=args.nano, expanded=args.expanded, transfer=args.transfer)
        with os.fdopen(os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as out:
            json.dump(report, out, indent=2)
        for run in report["models"]:
            print(run["model"], f'{run["passed"]}/{len(cases)}', run["scores"])
    except (OSError, RuntimeError, ValueError, KeyError, subprocess.SubprocessError) as error:
        parser.error(str(error))
    return 0
