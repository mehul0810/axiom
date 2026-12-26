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
         public_worker.NANO: "nano_candidate", public_worker.NANO11: "nano11_candidate"}
# Complete four-arm reports captured before Nano 1.1 training. Never load arbitrary
# model answers or trust a checksum supplied alongside a cached report.
BASELINES = {
    "axiom-public-expanded-v1": ("nano-expanded.json",
                                 "d6a58ae60be58c4f8924580073b5f7e6e657e71b1508dcba3ba0bf4e91183e29"),
    "axiom-nano-transfer-v1": ("nano-transfer.json",
                               "a419351d9c97b633edcf239fb8a4517406320d88a0e92c664fe578d8e06e5305"),
}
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
                             timeout=max(1200, 20 * len(prompts)), check=True)
    return json.loads(process.stdout)


def restore_baselines(report):
    """Import all four pinned arms together, including their original grades."""
    filename, sha = BASELINES[report["protocol"]]
    saved = json.loads(public_worker.verified(CACHE / filename, sha))
    for field in ("protocol", "context", "max_tokens", "device", "decoding", "packet_sha256"):
        if report[field] != saved[field]:
            raise ValueError(f"Cached comparison differs on {field}")
    # Only the launcher and model dispatcher changed for the five-arm protocol.
    for name, expected in saved["modules"].items():
        if name not in ("public.py", "public_worker.py") and report["modules"].get(name) != expected:
            raise ValueError(f"Cached comparison differs on {name}")
    original = public_worker.MODELS + (public_worker.NANO,)
    if (tuple(m["model"] for m in saved["models"]) != original
            or saved["models"][-1]["provenance"]["weights"] != public_worker.NANO10_SHA256):
        raise ValueError("Unexpected cached baselines")
    report["reused"] = dict(models=list(original), source=filename, sha256=sha, modules=saved["modules"])
    report["models"].extend(saved["models"])


def compare(cases, *, nano=None, nano11=None, expanded=False, transfer=False, blind11=False,
            reuse_nano10=False, check_only=False):
    if nano is not None and nano11 is not None:
        raise ValueError("Nano 1.1 comparisons already include the pinned Nano 1.0")
    if reuse_nano10 and (not nano11 or blind11 or not (expanded or transfer)):
        raise ValueError("--reuse-nano10 requires --nano11 and either --expanded or --transfer")
    if blind11 and not check_only and not nano11:
        raise ValueError("The blind comparison requires --nano11")
    suites = SUITES
    protocol = "axiom-public-expanded-v1" if expanded else "axiom-public-pilot-v1"
    if transfer or blind11:
        if blind11:
            from evals import blind11 as packet_module
        else:
            packet_module = public_transfer
        suites = dict.fromkeys(packet_module.SUITES, packet_module)
        protocol = "axiom-nano-blind11-v1" if blind11 else "axiom-nano-transfer-v1"
    prompts = [dict(id=c["id"], prompt=c["prompt"]) for c in cases]
    report = dict(protocol=protocol, context=public_worker.CONTEXT,
                  max_tokens=public_worker.CAP, device="gpu", decoding="greedy",
                  packet_sha256=digest(prompts), modules={}, models=[])
    for module in (Path(__file__), Path(public_worker.__file__),
                   public_worker.ROOT / "model/qwen_eval/run.py",
                   public_worker.ROOT / "src/axiom/tools/checks.py",
                   *(Path(m.__file__) for m in set(suites.values()))):
        report["modules"][module.name] = hashlib.sha256(module.read_bytes()).hexdigest()
    if transfer or blind11:
        report["modules"][packet_module.PACKET.name] = packet_module.SHA256
    if blind11:
        report["modules"]["public_transfer.py"] = hashlib.sha256(Path(public_transfer.__file__).read_bytes()).hexdigest()
    weights = {}
    if nano11:
        weights[public_worker.NANO] = public_worker.NANO10_SHA256
        weights[public_worker.NANO11] = nano11
    elif nano:
        weights[public_worker.NANO] = nano
    models = public_worker.MODELS + tuple(weights)
    if reuse_nano10:
        restore_baselines(report)
        print("Reusing four pinned baselines from", report["reused"]["source"], file=sys.stderr)
    if check_only:
        return report
    for model in models[len(report["models"]):]:
        print(f"Running {model}", file=sys.stderr, flush=True)
        if model in weights:
            run = infer(model, prompts, weights[model])
            if run["provenance"]["weights"] != weights[model]:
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
    selection.add_argument("--blind11", action="store_true", help="use 480 frozen independent Nano 1.1 tasks")
    candidate = parser.add_mutually_exclusive_group()
    candidate.add_argument("--nano", metavar="SHA256", help="also evaluate the local Nano 1.0 export at this digest")
    candidate.add_argument("--nano11", metavar="SHA256", help="evaluate pinned Nano 1.0 and this Nano 1.1 export")
    parser.add_argument("--reuse-nano10", action="store_true",
                        help="reuse four pinned historical arms with --nano11 on --expanded or --transfer")
    args = parser.parse_args(argv)
    if args.prepare and (args.transfer or args.blind11 or args.nano is not None or args.nano11 is not None
                         or args.reuse_nano10):
        parser.error("Preparation downloads public data only. Use --check or --output.")
    if args.blind11 and args.nano is not None:
        parser.error("Use --nano11 for the blind comparison.")
    try:
        if args.nano is not None:
            public_worker.nano_weights(args.nano)
        if args.nano11 is not None:
            public_worker.nano_weights(args.nano11, public_worker.NANO11)
            if not args.reuse_nano10:
                public_worker.nano_weights(public_worker.NANO10_SHA256)
        if args.blind11:
            from evals import blind11
            cases = blind11.cases()
        else:
            cases = public_transfer.cases() if args.transfer else packet(CACHE, args.prepare, args.expanded)
        if args.output and (args.output.exists() or not args.output.parent.is_dir()):
            parser.error("Choose a new report path in an existing directory.")
        report = compare(cases, nano=args.nano, nano11=args.nano11, expanded=args.expanded, transfer=args.transfer,
                         blind11=args.blind11, reuse_nano10=args.reuse_nano10, check_only=not args.output)
        if not args.output:
            print(f"Verified {len(cases)} cases across {len({c['suite'] for c in cases})} suites")
            return 0
        with os.fdopen(os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as out:
            json.dump(report, out, indent=2)
        for run in report["models"]:
            print(run["model"], f'{run["passed"]}/{len(cases)}', run["scores"])
    except (OSError, RuntimeError, ValueError, KeyError, subprocess.SubprocessError) as error:
        parser.error(str(error))
    return 0
