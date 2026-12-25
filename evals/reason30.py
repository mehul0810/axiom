"""Compare fresh, tool-free Reason turns. No history, prefix cache or automatic continuation."""
import argparse
from collections import Counter
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
import math
import os
from pathlib import Path
import re
from statistics import median
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from axiom_chat import CONTEXT, DEFAULT_MAX_TOKENS, _stream_reply
from axiom.runtime.backend import make_mlx_backend
from axiom_models import guarded_loader, read_object, resolve_model_path
import axiom_reason_chat as legacy
from axiom_resources import Planner, model_session
from tuning import adapters, roles

LIMIT = 64


class Runtime:
    """Keep one model resident. Count both formula and final answer passes."""
    def __init__(self, run):
        self.key, self.path, self.spec = resolve_model_path(adapters.BASES["reasoning"], capability="chat")
        if not self.spec.get("pinned_eval") or not self.spec.get("revision"):
            raise ValueError("A pinned evaluation snapshot is required.")
        self.weights, self.digest = adapters.verified_adapter(
            run, "reasoning", self.key, self.spec["revision"], profile=roles.PROFILE)
        self.planner = Planner("eco")
        self.release = None
        self.loads = []
        self.load_s = 0

    def close(self):
        self.model = self.tokenizer = None
        if self.release:
            self.release()
            self.release = None

    def use(self, adapted=False):
        if self.release and self.adapted == adapted:
            return
        start = perf_counter()
        self.close()
        self.planner.before_load()
        load, self.release, self.generate = make_mlx_backend(self.path, device="gpu")
        self.model, self.tokenizer = guarded_loader(load, self.path, self.spec)()
        if adapted:
            adapters.attach(self.model, "reasoning", self.weights)
        self.adapted = adapted
        elapsed = perf_counter() - start
        self.load_s += elapsed
        self.loads.append(dict(adapter=adapted, elapsed_s=elapsed))

    def counted(self, *args, **kwargs):
        self.tokens["prompt_tokens"] += len(kwargs["prompt"])
        self.tokens["calls"] += 1
        stream = self.generate(*args, **kwargs)
        generated = 0
        try:
            for event in stream:
                generated = event.generation_tokens
                yield event
        finally:
            stream.close()
            self.tokens["generated_tokens"] += generated

    def chat(self, question, cwd, routed):
        self.use()
        with redirect_stdout(StringIO()):
            answer, finish, *_ = _stream_reply(
                self.model, self.tokenizer, self.counted, [], question,
                DEFAULT_MAX_TOKENS if routed else LIMIT, "", None, self.planner,
                model_max_context=int(self.spec.get("max_context", CONTEXT)),
                cwd=cwd, tools_enabled=False, route=routed, reason_fallback=not routed)
        return answer, finish, "routed" if routed else "fallback"

    def baseline(self, question, cwd):
        value, source = legacy.route(question, LIMIT)
        if source == "specialist":
            self.use(adapted=True)
            value = legacy.predict(question, value, self.model, self.tokenizer, self.counted, self.planner, LIMIT)
        elif source == "fallback":
            value = legacy.clarification(question, LIMIT)
            source = "Clarification"
        return (value, "stop", source) if value else self.chat(question, cwd, False)

    def parse(self, question):
        from axiom_semantic import propose
        self.use()
        return propose(self.model, self.tokenizer, self.counted, self.planner, question)

    def choose(self, question, options):
        from axiom_reason30 import choose
        self.use()
        return choose(self.model, self.tokenizer, self.counted, self.planner, question, options)


def grade(answer, finish, label, expected):
    text = answer.strip()
    complete = finish == "stop"
    if expected is not None:
        return "correct" if complete and text == expected and label != "Clarification" else "miss"
    if complete and label == "Clarification" and text:
        return "clarification"
    if complete and text == "UNKNOWN":
        return "unknown"
    return "numeric_guess" if re.search(r"\d", text) else "other_control"


def baseline_rows(path, config, cases):
    report = read_object(path)
    if report.get("arm") != "baseline" or report.get("config") != config:
        raise ValueError("Baseline must use the same packet, adapter and pinned model.")
    rows = report["cases"]
    if (not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows)
            or [r["id"] for r in rows] != [case[0] for case in cases]):
        raise ValueError("Incomplete or reordered baseline.")
    for row in rows:
        tokens = row["tokens"]
        if (not isinstance(row["answer"], str) or row["finish"] not in ("stop", "length")
                or row["source"] not in ("specialist", "rule", "Clarification", "fallback")
                or not isinstance(tokens, dict) or set(tokens) - {"calls", "generated_tokens", "prompt_tokens"}
                or not all(type(n) is int and n >= 0 for n in tokens.values())
                or not math.isfinite(row["turn_s"]) or row["turn_s"] < 0):
            raise ValueError("Malformed baseline row.")
    return rows


def evaluate(arm, run, cases, baseline=None):
    runtime = Runtime(run)
    config = dict(run=run, model=runtime.key, revision=runtime.spec["revision"],
                  weights_sha256=runtime.digest, cases_sha256=sha256(json.dumps(cases).encode()).hexdigest(),
                  power="eco", baseline_limit=LIMIT, routed_limit=DEFAULT_MAX_TOKENS)
    previous = baseline_rows(baseline, config, cases) if baseline else None
    rows, totals, families, rules = [], Counter(), {}, Counter()
    with model_session("benchmark", planner=runtime.planner), TemporaryDirectory() as cwd:
        try:
            for i, (key, question, expected) in enumerate(cases):
                runtime.tokens = Counter()
                old_load = runtime.load_s
                start = perf_counter()
                replay_s = 0
                row = dict(id=key, control=expected is None)
                if arm == "baseline":
                    answer, finish, source = runtime.baseline(question, cwd)
                elif arm == "routed":
                    answer, finish, source = runtime.chat(question, cwd, True)
                else:
                    from axiom_reason30 import decide
                    direct, label = decide(question, None)
                    if len(direct) > LIMIT:
                        direct = ""
                    rule_grade = grade(direct, "stop", label, expected) if direct else "deferred"
                    rules[rule_grade] += 1
                    row.update(deterministic=direct, deterministic_grade=rule_grade)
                    start = perf_counter()
                    if arm == "reason31":
                        answer, source = decide(question, runtime.choose)
                    else:
                        def parse(text):
                            row["semantic_attempt"] = True
                            return runtime.parse(text)

                        answer, source = decide(question, runtime.choose, parse)
                        if row.get("semantic_attempt"):
                            row["semantic_accepted"] = source == "Reason"
                    finish = "stop"
                    if len(answer) > LIMIT:
                        # Chat hands an over-budget local answer straight to the regular model.
                        answer, finish, source = runtime.chat(question, cwd, False)
                    elif not answer:
                        if previous is None:
                            answer, finish, source = runtime.baseline(question, cwd)
                        else:
                            saved = previous[i]
                            answer, finish, source = saved["answer"], saved["finish"], saved["source"]
                            replay_s = saved["turn_s"]
                            runtime.tokens.update(saved["tokens"])
                            row["reused_baseline"] = True
                elapsed = perf_counter() - start - (runtime.load_s - old_load) + replay_s
                outcome = grade(answer, finish, source, expected)
                totals[outcome] += 1
                family = key.rsplit("_", 1)[0].removesuffix("_missing")
                families.setdefault(family, Counter())[outcome] += 1
                row.update(answer=answer, finish=finish, source=source, outcome=outcome,
                           turn_s=elapsed, tokens=runtime.tokens)
                rows.append(row)
                if len(rows) % 25 == 0:
                    print(f"{arm} {len(rows)}/{len(cases)}", file=sys.stderr, flush=True)
        finally:
            runtime.close()
    times = sorted(row["turn_s"] for row in rows)
    tokens = Counter()
    for row in rows:
        tokens.update(row["tokens"])
    by_id = {row["id"]: row for row in rows}
    pairs = [(row, by_id[row["id"].replace("_missing_", "_")]) for row in rows
             if row["control"] and "_missing_" in row["id"] and row["id"].replace("_missing_", "_") in by_id]
    paired = sum(control["outcome"] in ("unknown", "clarification") and solved["outcome"] == "correct"
                 for control, solved in pairs)
    return dict(arm=arm, config=config, paired_correct=paired, pairs=len(pairs), totals=totals, families=families, deterministic=rules,
                tokens=tokens, loads=runtime.loads, median_s=median(times),
                p95_s=times[math.ceil(len(times)*.95)-1], replayed=sum("reused_baseline" in r for r in rows),
                cases=rows)


def main(argv):
    parser = argparse.ArgumentParser(prog="axiom bench --reason30")
    parser.add_argument("run", help="local roles-v1 run used by the 2.9.10 baseline")
    parser.add_argument("--arm", required=True, choices=("baseline", "routed", "reason31", "combined"))
    packet = parser.add_mutually_exclusive_group()
    packet.add_argument("--holdout32", action="store_true", help="use the independent 3.2 confirmation set")
    packet.add_argument("--transfer32", action="store_true", help="use the 3.2 schedule transfer set")
    packet.add_argument("--transfer31", action="store_true", help="use the 3.1 mixed transfer set")
    packet.add_argument("--holdout31", action="store_true", help="use the final 3.1 transfer check")
    packet.add_argument("--audit31", action="store_true", help="use the 3.1 schedule audit")
    packet.add_argument("--audit", action="store_true", help="use the final audit set")
    packet.add_argument("--confirm", action="store_true", help="use the independently authored confirmation set")
    parser.add_argument("--output", type=Path, required=True, help="new private JSON report")
    parser.add_argument("--baseline", type=Path, help="reuse measured baseline replies on combined handoffs")
    args = parser.parse_args(argv)
    if args.baseline and args.arm != "combined":
        parser.error("--baseline only applies to combined")
    try:
        if args.holdout32:
            from evals.reason32_holdout import CASES
        elif args.transfer32:
            from evals.reason32_cases import CASES
        elif args.transfer31:
            from evals.reason31_cases import CASES
        elif args.holdout31:
            from evals.reason31_holdout import CASES
        elif args.audit31:
            from evals.reason31_audit import CASES
        elif args.audit:
            from evals.reason30_audit import CASES
        elif args.confirm:
            from evals.reason30_confirm import CASES
        else:
            from evals.reason30_cases import CASES
        if args.output.exists():
            parser.error("Choose a new report path.")
        if not args.output.parent.is_dir():
            parser.error("Create the report directory first.")
        result = evaluate(args.arm, args.run, CASES, args.baseline)
        with os.fdopen(os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as out:
            json.dump(result, out, indent=2)
        print(json.dumps({k:v for k,v in result.items() if k not in ("cases", "loads")}, indent=2))
    except (ImportError, OSError, RuntimeError, ValueError, TypeError, KeyError) as exc:
        parser.error(str(exc))
    return 0
