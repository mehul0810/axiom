"""Offline public evaluation. Legacy flags such as bench --public remain available."""
import argparse
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
from tempfile import NamedTemporaryFile
import hashlib
from importlib.metadata import version

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from evals import open_compare, open_public, public
from evals.public import digest

SUITES = ("gsm8k", "ifeval", "humanevalplus", "mbppplus", "bfcl", "polyglot",
          "mmlu_pro", "livecodebench", "ruler")
LOCAL = ("gsm8k", "mmlu_pro")


def select(suites, limit):
    from evals.bench_data import cases
    selected = []
    for suite in suites:
        rows = cases(suite)
        if not rows or len({r["id"] for r in rows}) != len(rows):
            raise ValueError(f"Empty or duplicate cases in {suite}")
        rows.sort(key=lambda r: digest(["development-v1", suite, r["id"]]))
        selected.extend(dict(row, suite=suite) for row in rows[:limit])
    return selected


def grade(suite, target, answer):
    if suite == "gsm8k":
        match = re.search(r"(?m)^####[ \t]+(-?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+))\Z", answer.strip())
        return bool(match and match[1].replace(",", "") == target.replace(",", ""))
    if suite == "mmlu_pro":
        return answer.strip() == target
    return None


def save(path, value):
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as file:
        json.dump(value, file, allow_nan=False)
        temp = Path(file.name)
    temp.replace(path)


def read(path):
    return json.loads(path.read_text())


def validate(run):
    manifest = run["manifest"]
    rows = run["rows"]
    if (digest(manifest["settings"]) != run["protocol"] or
            any(run[k] != manifest[k] for k in ("model", "engine")) or
            digest(rows) != run["result_hash"] or
            [[r["suite"], r["id"]] for r in rows] != manifest["settings"]["items"]):
        raise ValueError("Incomplete or altered results")
    for row in rows:
        expected = row["suite"] in LOCAL or row["suite"] in run.get("graders", {})
        if (type(row["passed"]) is not bool if expected else row["passed"] is not None):
            raise ValueError("Invalid grade")


def score(run, packet):
    validate(run)
    suite = packet["suite"]
    if (suite in LOCAL or suite in run.get("graders", {}) or
            packet["result_hash"] != run["result_hash"] or
            not all(isinstance(packet[k], str) and packet[k].strip() for k in ("grader", "revision"))):
        raise ValueError("Expected fresh external scores bound to this result")
    rows = [r for r in run["rows"] if r["suite"] == suite]
    grades = packet["grades"]
    if not rows or not isinstance(grades, dict) or set(grades) != {r["id"] for r in rows} or any(type(x) is not bool for x in grades.values()):
        raise ValueError("Need one boolean per case")
    for row in rows:
        row["passed"] = grades[row["id"]]
    run.setdefault("graders", {})[suite] = [packet["grader"], packet["revision"]]
    run["result_hash"] = digest(run["rows"])
    return run


def compare(paths, out):
    from evals.bench_report import write_report
    runs = [read(p) for p in paths]
    base = runs[0]
    models = {}
    for run in runs:
        if "manifest" in base:
            validate(run)
            if (base["protocol"] != run["protocol"] or base.get("graders") != run.get("graders")
                    or base["manifest"]["host"] != run["manifest"]["host"]):
                raise ValueError("Different protocol, host or graders")
            peer = models.setdefault(run["model"], run)
            if (
                    peer["manifest"]["revision"] != run["manifest"]["revision"] or
                    any(a["prompt_ids_sha256"] != b["prompt_ids_sha256"]
                        for a, b in zip(peer["rows"], run["rows"], strict=True))):
                raise ValueError("Different model revision or input tokens")
        else:
            open_compare.compare(base, run)
    for path, run in zip(paths, runs):
        run["model"] += " / " + path.parent.name + "/" + path.stem
    write_report(runs, out)
    print(out / "report.html")


def prepare(tokenizer, cases, cap, context):
    for case in cases:
        messages = [dict(role="user", content=case["prompt"])]
        ids = open_public.encode_chat(tokenizer, messages)
        if len(ids) + cap > context:
            raise ValueError(f"{case['suite']} {case['id']} exceeds context, no truncation allowed")
        yield dict(id=case["id"], messages=messages, ids=ids)


def resume(folder, manifest):
    path = folder / "manifest.json"
    if path.exists():
        if read(path) != manifest:
            raise ValueError("Run settings changed. Choose a new directory.")
    else:
        if any(p.name != ".lock" for p in folder.iterdir()):
            raise ValueError("Expected an empty run directory")
        save(path, manifest)
    identity = digest(manifest)
    rows = []
    for i, key in enumerate(manifest["settings"]["items"]):
        file = folder / f"{i}.json"
        if not file.exists():
            break
        row = read(file)
        checksum = row.pop("checksum")
        if checksum != digest([identity, row]) or [row["suite"], row["id"]] != key:
            raise ValueError("Checkpoint mismatch")
        rows.append(row)
    return rows


def execute(args, cases, settings):
    import mlx.core as mx
    from axiom.runtime import moe
    from axiom_daemon import DaemonStream
    import fcntl

    open_public.configure_offline_env()
    key, path, spec = open_public.resolve_model_path(args.model, capability="chat")
    if args.context > spec["max_context"]:
        raise ValueError("Requested context exceeds model limit")
    host = [platform.mac_ver()[0], mx.device_info()["device_name"], sys.version,
            {p: version(p) for p in ("mlx", "mlx-lm", "transformers")}]
    sources = [*sorted((ROOT / "src/axiom/runtime").glob("*.py")), *sorted(ROOT.glob("axiom_*.py")),
               Path(open_public.__file__)]
    runtime = ROOT / "src/axiom/runtime"
    sources.extend(sorted((runtime / "metal").glob("*")))
    sources.extend([runtime / "ane.m", ROOT / "local/metal/_axiom_gather.so", ROOT / "local/ane59/score"])
    manifest = dict(settings=settings, model=key, revision=spec["revision"], engine=args.engine,
                    host=host, runtime=digest({p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources if p.is_file()}),
                    environment={k: v for k, v in os.environ.items() if k in ("AXIOM_EXPERT_RESIDENCY", "AXIOM_SPECULATION", "AXIOM_METAL4")})
    folder = args.run_dir
    folder.mkdir(parents=True, exist_ok=True)
    planner = open_public.Planner("balanced")
    with (folder / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity = digest(manifest)
        rows = resume(folder, manifest)
        if len(rows) < len(cases):
            with open_public.model_session("benchmark", planner=planner):
                open_public.check_snapshot(path, spec)
                options = moe.chat_options(spec) if args.engine == "axiom" else {}
                load, release, generate = open_public.make_mlx_backend(path, **options)
                model, tokenizer = load()
                pending = cases[len(rows):]
                prompts = prepare(tokenizer, pending, args.cap, args.context)
                worker = DaemonStream if args.engine == "axiom" else None
                results = open_public.mlx_rows(model, tokenizer, generate, prompts, planner,
                                               worker, args.cap, args.context)
                for case, row in zip(pending, results, strict=True):
                    row.update(suite=case["suite"], passed=grade(case["suite"], case.get("target"), row["answer"]),
                               physical=open_public.lifetime_peak_bytes())
                    save(folder / f"{len(rows)}.json", dict(row, checksum=digest([identity, row])))
                    rows.append(row)
                    print(len(rows), "/", len(cases), row["suite"], row["id"], flush=True)
                del model, tokenizer
                release()
        result = dict(model=key, engine=args.engine, protocol=digest(settings), manifest=manifest,
                      rows=rows, result_hash=digest(rows), peak_physical_bytes=max(r["physical"] or 0 for r in rows) or None)
        validate(result)
        save(folder / "results.json", result)
        print(folder / "results.json")


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("catalog", help="inspect offline availability")
    smoke = commands.add_parser("smoke", help="legacy 70 cases, fresh output stem")
    smoke.add_argument("stem", type=Path)
    smoke.add_argument("engine", choices=("axiom", "native", "llama"))
    smoke.add_argument("options", nargs=argparse.REMAINDER)
    report = commands.add_parser("compare", aliases=["report"], help="paired reports, reference file first")
    report.add_argument("paths", nargs="+", type=Path)
    report.add_argument("--out", required=True, type=Path)
    grading = commands.add_parser("score", help="attach externally supplied grades for one suite")
    grading.add_argument("results", type=Path)
    grading.add_argument("grades", type=Path)
    grading.add_argument("--out", required=True, type=Path)
    for name in ("development", "full"):
        run = commands.add_parser(name, help="plan only unless --run-dir is supplied")
        run.add_argument("--suite", action="append", choices=SUITES, help="repeatable, defaults to six cached suites")
        run.add_argument("--run-dir", type=Path)
        run.add_argument("--model", default="qwen35-35b-a3b")
        run.add_argument("--engine", choices=("axiom", "native"), default="axiom")
        run.add_argument("--cap", type=int, default=1024)
        run.add_argument("--context", type=int, default=8192)
        if name == "development":
            run.add_argument("--limit", type=int, default=100, help="maximum cases per suite")
    args = parser.parse_args()
    if args.command == "catalog":
        for suite in SUITES:
            try:
                print(suite, len(select([suite], None)), "local diagnostic" if suite in LOCAL else "external scorer")
            except (ValueError, OSError) as exc:
                print(suite, "unavailable", exc)
    elif args.command == "smoke":
        return subprocess.call(["sh", "evals/runtime_sample.sh", str(args.stem.resolve()),
                                args.engine, *args.options], cwd=ROOT)
    elif args.command in ("report", "compare"):
        compare(args.paths, args.out)
    elif args.command == "score":
        result = score(read(args.results), read(args.grades))
        with args.out.open("x") as file:
            json.dump(result, file, allow_nan=False)
    else:
        suites = args.suite or SUITES[:6]
        if (len(set(suites)) != len(suites) or getattr(args, "limit", 1) < 1 or
                not 0 < args.cap < args.context <= 131072):
            parser.error("Use distinct suites, positive limits and cap < context <= 131072")
        cases = select(suites, getattr(args, "limit", None))
        settings = dict(mode=args.command, packet=digest(cases), cap=args.cap, context=args.context,
                        evaluator=digest([Path(__file__).read_text(), Path(__file__).with_name("bench_data.py").read_text()]),
                        items=[[r["suite"], r["id"]] for r in cases])
        print(args.command, len(cases), "cases", digest(settings), flush=True)
        if args.run_dir:
            execute(args, cases, settings)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (KeyError, ValueError, OSError, RuntimeError, TypeError) as exc:
        sys.exit(f"Benchmark failed: {exc}")
