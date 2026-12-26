"""Offline aggregate audit of first answers on the 70 public regression cases.

No inference or execution of submissions. Python grades stay frozen. AST checks
describe top-level definitions and positional arity, not semantic correctness.
"""
import argparse
import ast
from collections import Counter
import json
from pathlib import Path
import re
import warnings

from evals import nano11_gate, public, public_code, public_tasks, public_worker

PROTOCOL = "axiom-public-expanded-v1"
PACKET = "142829705629ce9090f39935ec955ddeef8a3f0cfee2a180b7ac9ed4b8cbcfda"
HISTORY = (*public_worker.MODELS, *(f"axiom-nano-1.{i}" for i in range(7)), "axiom-nano-1.6-rsi")
FENCES = re.compile(r"```(?:python|py)?[ \t]*\r?\n(.*?)```", re.S | re.I)


def _pins():
    from evals import nano_lab
    pins = dict([public.BASELINES[PROTOCOL], nano_lab.PINS[PROTOCOL]])
    name = "nano12-expanded.json"
    pins[name] = json.loads(Path(__file__).with_name("nano13_pins.json").read_text())[name]
    for version in range(13, 17):
        file = Path(__file__).with_name(f"nano{version}_results.json")
        pins[f"nano{version}-expanded.json"] = json.loads(file.read_text())["expanded"]
    return pins


def _read(path, digest, *, legacy=False):
    report = json.loads(public_worker.verified(path, digest))
    if (report["context"], report["max_tokens"], report["device"], report["decoding"],
            report["packet_sha256"]) != (2048, 384, "gpu", "greedy", PACKET):
        raise ValueError("Changed public packet or decoding protocol")
    if legacy:
        if report["protocol"] != PROTOCOL:
            raise ValueError("Wrong public protocol")
        files = [Path(module.__file__) for module in set(public.SUITES.values())]
        files.append(public_worker.ROOT / "src/axiom/tools/checks.py")
        for file in files:
            public_worker.verified(file, report["modules"][file.name])
    else:
        if report["suite"] != "expanded":
            raise ValueError("Expected the expanded packet")
        for file in (Path(public_worker.__file__), public_worker.ROOT / "model/qwen_eval/run.py"):
            public_worker.verified(file, report["worker"][file.name])
    return report["models"]


def _reports(report_path, sha256):
    if (report_path is None) != (sha256 is None):
        raise ValueError("Supply both the graded report and its trusted SHA-256")
    pins = _pins()
    arms = []
    for version, (name, digest) in enumerate(pins.items()):
        current = _read(public.CACHE / name, digest, legacy=version < 2)
        expected = HISTORY if version == 6 else HISTORY[:4 + version]
        if tuple(a["model"] for a in current) != expected or current[:len(arms)] != arms:
            raise ValueError("Changed historical controls")
        arms = current
    if report_path is not None:
        current = _read(Path(report_path), sha256)
        # Some comparisons retain only the selected 1.6 policy as a control.
        # Keep the experimental arm from its original pinned report either way.
        controls = arms if current[:len(arms)] == arms else arms[:-1]
        if current[:len(controls)] != controls:
            raise ValueError("Changed historical controls")
        additions = current[len(controls):]
        names = [a["model"] for a in additions]
        if not names or len(set(names)) != len(names) or any(
                not re.fullmatch(r"axiom-nano-1\.7(?:-[a-z0-9-]+)?", key) for key in names):
            raise ValueError("Expected new 1.7 results")
        arms.extend(additions)
        pins["nano17-expanded.json"] = sha256
    return pins, arms


def _interfaces():
    """Read the same entry points, test arities and exercise stubs as the grader."""
    expected = {}
    for suite in ("humanevalplus", "mbppplus"):
        for key, row in public_code._evalplus(public.CACHE, suite).items():
            arities = {len(args) for args in row["base_input"] + row["plus_input"]}
            expected[key] = {row["entry_point"]: (ast.FunctionDef, arities)}
    for name in public_code._EXERCISES:
        _, stub, _, _ = public_code._exercise(public.CACHE, name)
        expected[f"python/{name}"] = {node.name: (type(node), set()) for node in ast.parse(stub).body
                                     if isinstance(node, (ast.ClassDef, ast.FunctionDef))}
    return expected


def _python(answer, required):
    # Same last-fence selection as public_code.grade. Never invoke the runner.
    blocks = FENCES.findall(answer)
    code = (blocks[-1] if blocks else answer).strip()
    if not code or len(code) > 32768 or "\x00" in code:
        return "rejected_source"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            tree = ast.parse(code)
        except (SyntaxError, ValueError, RecursionError):
            return "parse_failed"
    definitions = {n.name: n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef))}
    for name, (kind, arities) in required.items():
        node = definitions.get(name)
        if not isinstance(node, kind):
            return "missing_definition"
        if arities:
            args = node.args
            count = len(args.posonlyargs) + len(args.args)
            if (None in args.kw_defaults or min(arities) < count - len(args.defaults)
                    or (not args.vararg and max(arities) > count)):
                return "incompatible_arity"
    return "definitions_present"


def _failure(case, answer):
    suite = case["suite"]
    if suite == "gsm8k":
        return "wrong_integer" if re.fullmatch(r"-?[0-9]+", answer) else "not_bare_integer"
    if suite == "repoqa":
        if not answer.isidentifier():
            return "not_identifier"
        if f"def {answer}(" in case["prompt"]:
            return "wrong_listed_name"
        return "other_identifier"
    if suite == "bfcl":
        if case["function"] not in answer:
            return "missing_function_name"
        if any(public_tasks.grade(case, block) for block in FENCES.findall(answer)):
            return "contains_valid_fenced_call"
        # Test the original grammar and parameter set while ignoring values.
        shape = dict.fromkeys(case["params"], range(10**9))
        if public_tasks._call_matches(answer, case["function"], shape):
            return "wrong_argument_values"
        return "invalid_call_or_signature"
    if suite == "ifeval":
        return "failed_" + case["rule"].split(":")[-1]
    raise ValueError("Unexpected non-code suite")


def _summary(cases, arm, lengths, interfaces, grades):
    rows = arm["cases"]
    total = nano11_gate.recount(cases, arm, regrade=False)
    summary = {suite: dict(finish=Counter(), failures=Counter()) for suite in public.SUITES}
    actions = None
    if any("action" in r for r in rows):
        if not all(type(r.get("action")) is bool for r in rows):
            raise ValueError("Invalid action record")
        actions = sum(r["action"] for r in rows)
    for case, row, length in zip(cases, rows, lengths, strict=True):
        answer, suite = row["answer"], row["suite"]
        if not isinstance(answer, str) or (row["finish_reason"] == "length" and row["generation_tokens"] != 384):
            raise ValueError("Malformed completion")
        if arm["model"] != "qwen35-4b" and row["prompt_tokens"] != length:
            raise ValueError("Original Axiom prompt token count differs")
        if grades.setdefault((row["id"], answer), row["passed"]) != row["passed"]:
            raise ValueError("Identical answers have inconsistent grades")
        code = public.SUITES[suite] is public_code
        if not code and public.SUITES[suite].grade(case, answer) != row["passed"]:
            raise ValueError("Non-code grade mismatch")
        item = summary[suite]
        item["finish"][row["finish_reason"]] += 1
        if actions is not None:
            item["actions"] = item.get("actions", 0) + row["action"]
        if row["passed"]:
            continue
        if not answer.strip():
            reason = "empty"
        elif code:
            reason = _python(answer, interfaces[row["id"]])
        else:
            reason = _failure(case, answer.strip())
        item["failures"][reason] += 1
    return dict(passed=total, scores=arm["scores"], actions=actions,
                finish=Counter(r["finish_reason"] for r in rows),
                empty=sum(not r["answer"].strip() for r in rows),
                max_prompt_tokens=max(r["prompt_tokens"] for r in rows), suites=summary)


def _compare(old, new):
    change = nano11_gate.paired(old, new)
    same = sum(a["answer"] == b["answer"] for a, b in zip(old, new, strict=True))
    return dict(same=same, changed=len(old)-same, wins=change["wins"], losses=change["losses"])


def language_identity():
    """Compare every generator tensor against the pinned 100M-target pilot."""
    from safetensors import safe_open
    from model.nano17 import runtime
    from model.nano_lab.engine import EXPORT, PARENT_SHA
    from model.nano11.sources import digest
    original = EXPORT/"model.safetensors"
    if digest(original)!=PARENT_SHA:
        raise ValueError("Wrong Nano 1.1 checkpoint")
    runtime.verify()
    prefix = "parent.parent.language."
    params = 0
    with safe_open(original, framework="numpy") as pilot, safe_open(
            runtime.EXPORT/"model.safetensors", framework="numpy") as current:
        keys = {k.removeprefix(prefix) for k in current.keys() if k.startswith(prefix)}
        if not keys or keys!=set(pilot.keys()):
            raise ValueError("Different generator structure")
        for key in keys:
            a,b = pilot.get_tensor(key),current.get_tensor(prefix+key)
            if a.dtype!=b.dtype or a.shape!=b.shape or a.tobytes()!=b.tobytes():
                raise ValueError("Changed generator tensor")
            params += a.size
    return dict(parent=PARENT_SHA, matching_tensors=len(keys), parameters=params)


def audit(report_path=None, sha256=None):
    """Include a frozen full 1.7 report only when its trusted digest is supplied."""
    from model.nano.tokenizer import Tokenizer
    pins, arms = _reports(report_path, sha256)
    cases = public.packet(public.CACHE, expanded=True)
    if public.digest([dict(id=c["id"], prompt=c["prompt"]) for c in cases]) != PACKET:
        raise ValueError("Different prompt packet")
    for name in ("tokenizer.py", "vocab.json"):
        public_worker.verified(public_worker.ROOT / "model/nano" / name, public_worker.PINS[name])
    tok = Tokenizer()
    lengths = []
    for case in cases:
        ids = tok.encode(case["prompt"])
        if tok.decode(ids) != case["prompt"]:
            raise ValueError("Lossy prompt encoding")
        lengths.append(len(ids) + 3)  # BOS, user, assistant
    interfaces, grades = _interfaces(), {}
    models = {arm["model"]: _summary(cases, arm, lengths, interfaces, grades) for arm in arms}
    comparisons = {}
    for i, new in enumerate(arms):
        if i >= HISTORY.index("axiom-nano-1.6"):
            comparisons[new["model"]] = {
                old["model"]: _compare(old["cases"], new["cases"]) for old in arms[len(public_worker.MODELS):i]
            }
    return dict(total=len(cases), per_suite=10, context=2048, max_tokens=384, packet_sha256=PACKET,
                report_sha256=pins, models=models, comparisons=comparisons)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--sha256")
    parser.add_argument("--weights",action="store_true",help="also verify installed language weights")
    args = parser.parse_args()
    result = audit(args.report, args.sha256)
    if args.weights:
        result["language"] = language_identity()
    print(json.dumps(result, indent=2))
