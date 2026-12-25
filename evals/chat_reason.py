"""Measure Reason routing and optionally the actual tool-free regular chat replies."""
import argparse
from collections import Counter
from contextlib import redirect_stdout
import hashlib
from io import StringIO
import json
from tempfile import TemporaryDirectory

from axiom_reason_chat import clarification, fallback_guidance, route, specialist
from evals.real298 import CASES

LIMIT = 64


def evaluate(run, cases=CASES):
    groups = {}
    check_only = Counter()
    rows = []
    with specialist(run, power="eco") as (ask, weights):
        for key, question, expected in cases:
            check, source = route(question, LIMIT)
            answer = ask(question, check) if source == "specialist" else check
            follow_up = clarification(question, LIMIT) if source == "fallback" else ""
            if check:
                check_only["correct" if check == expected else "wrong"] += 1
            if answer:
                outcome = "correct" if answer == expected else "wrong"
            else:
                outcome = "deferred" if expected is not None else "required_fallback"
            group = groups.setdefault(key.rsplit("_", 1)[0], Counter())
            group[outcome] += 1
            rows.append(dict(id=key, answer=answer, outcome=outcome, eligible=bool(check),
                             clarification=follow_up, source="clarification" if follow_up else source if answer else "fallback"))
    return dict(run=run, weights_sha256=weights,
                cases_sha256=hashlib.sha256(json.dumps(cases).encode()).hexdigest(),
                check_only=check_only, groups=groups, totals=sum(groups.values(), Counter()), cases=rows)


def regular_replies(questions, *, guided=False):
    """One fresh chat per question. No specialist, tools, thread store or project files."""
    from axiom_chat import CONTEXT, _stream_reply
    from axiom_models import guarded_loader, resolve_model_path
    from axiom_resources import Planner, model_session
    from axiom.runtime.backend import make_mlx_backend
    from tuning.adapters import BASES

    key, path, spec = resolve_model_path(BASES["reasoning"], capability="chat")
    planner = Planner("eco")
    replies = []
    with model_session("chat", planner=planner), TemporaryDirectory() as cwd:
        load, release, generate = make_mlx_backend(path, device="gpu")
        try:
            model, tokenizer = guarded_loader(load, path, spec)()
            for question in questions:
                with redirect_stdout(StringIO()):
                    answer, finish, *_ = _stream_reply(
                        model, tokenizer, generate, [], question, LIMIT, "", None, planner,
                        model_max_context=int(spec.get("max_context", CONTEXT)), cwd=cwd, tools_enabled=False,
                        reason_fallback=guided)
                replies.append((answer, finish))
        finally:
            model = tokenizer = None
            release()
    return dict(model=key, revision=spec["revision"], max_tokens=LIMIT), replies


def end_to_end(report, cases, fallback_keys):
    """Compare routed and plain answers on identical inputs, reusing each plain reply."""
    config, replies = regular_replies([q for _, q, _ in cases])
    guided = [(row, question) for row, (_, question, _) in zip(report["cases"], cases, strict=True)
              if not row["answer"] and not row.get("clarification") and fallback_guidance(question)]
    if guided:
        _, extra = regular_replies([question for _, question in guided], guided=True)
        for (row, _), (reply, stop) in zip(guided, extra, strict=True):
            row.update(guided=reply, guided_finish=stop)
    scores = {name: Counter() for name in ("plain", "plain_fallback", "fallback", "final")}
    for row, (key, _, expected), (plain, finish) in zip(report["cases"], cases, replies, strict=True):
        target = expected if expected is not None else fallback_keys.get(key)
        answer = row["answer"] or row.get("clarification") or row.get("guided", plain)
        row.update(plain=plain, finish=finish, final=answer)
        if target is None:
            row["final_outcome"] = "ungraded"
            continue
        plain_grade = "correct" if finish == "stop" and plain.strip() == target else "wrong"
        scores["plain"][plain_grade] += 1
        if row.get("clarification"):
            grade = "wrong"
        elif not row["answer"]:
            scores["plain_fallback"][plain_grade] += 1
            completed = row.get("guided_finish", finish) == "stop"
            grade = "correct" if completed and answer.strip() == target else "wrong"
            scores["fallback"][grade] += 1
        else:
            grade = "correct" if answer == target else "wrong"
        scores["final"][grade] += 1
        row["final_outcome"] = grade
    report["end_to_end"] = dict(**config, **scores)


def main(argv):
    parser = argparse.ArgumentParser(prog="axiom bench --chat-reason")
    parser.add_argument("run", help="completed roles-v1 training run")
    packet = parser.add_mutually_exclusive_group()
    packet.add_argument("--audit", action="store_true", help="use the independent chat audit")
    packet.add_argument("--transfer", action="store_true", help="use the 2.9.9 transfer questions")
    packet.add_argument("--confirm", action="store_true", help="use the independent 2.9.9 confirmation set")
    packet.add_argument("--clock", action="store_true", help="use the independent 2.9.10 clock questions")
    parser.add_argument("--end-to-end", action="store_true", help="also generate and grade regular chat answers")
    try:
        args = parser.parse_args(argv)
        cases, keys = CASES, {}
        if args.audit:
            from evals.audit298 import CASES as audit
            cases = audit
        if args.transfer:
            from evals.transfer299 import CASES as transfer, FALLBACK_KEYS
            cases, keys = transfer, FALLBACK_KEYS
        if args.confirm:
            from evals.confirm299 import CASES as confirm
            cases = confirm
        if args.clock:
            from evals.clock2910 import CASES as clocks
            cases = clocks
        result = evaluate(args.run, cases)
        if args.end_to_end:
            end_to_end(result, cases, keys)
    except (OSError, ImportError, RuntimeError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))
    return int(bool(result["totals"]["wrong"] or not result["totals"]["correct"]))
