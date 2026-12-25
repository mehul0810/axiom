"""Measure accepted specialist answers and handoffs independently of normal chat quality."""
import argparse
from collections import Counter
import hashlib
import json

from axiom_reason_chat import candidate, specialist
from evals.real298 import CASES


def evaluate(run, cases=CASES):
    groups = {}
    check_only = Counter()
    rows = []
    with specialist(run, power="eco") as (ask, weights):
        for key, question, expected in cases:
            check = candidate(question)
            answer = ask(question, check) if check else ""
            if check:
                check_only["correct" if check == expected else "wrong"] += 1
            if answer:
                outcome = "correct" if answer == expected else "wrong"
            else:
                outcome = "deferred" if expected is not None else "required_fallback"
            group = groups.setdefault(key.rsplit("_", 1)[0], Counter())
            group[outcome] += 1
            rows.append(dict(id=key, answer=answer, outcome=outcome, eligible=bool(check)))
    return dict(run=run, weights_sha256=weights,
                cases_sha256=hashlib.sha256(json.dumps(cases).encode()).hexdigest(),
                check_only=check_only, groups=groups, totals=sum(groups.values(), Counter()), cases=rows)


def main(argv):
    parser = argparse.ArgumentParser(prog="axiom bench --chat-reason")
    parser.add_argument("run", help="completed roles-v1 training run")
    parser.add_argument("--audit", action="store_true", help="use the independent chat audit")
    try:
        args = parser.parse_args(argv)
        cases = CASES
        if args.audit:
            from evals.audit298 import CASES as audit
            cases = audit
        result = evaluate(args.run, cases)
    except (OSError, ImportError, RuntimeError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))
    return int(bool(result["totals"]["wrong"] or not result["totals"]["correct"]))
