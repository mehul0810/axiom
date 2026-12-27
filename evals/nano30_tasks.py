"""Five frozen standalone decoders on new compositional code and reasoning tasks."""
import argparse
import ast
import builtins
from collections import Counter
from importlib.metadata import version
import json
from pathlib import Path
import re
import secrets
import subprocess
import sys
from tempfile import TemporaryDirectory
from textwrap import indent

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root/"src")]

from axiom_resources import Planner, model_session
from evals import nano29_peers as peers, reading_peers as raw
from model.nano import __main__ as nano
from model.nano29 import separate

BASE, KEY = "nano-2.9", "nano-3.0"
MODELS = (BASE, KEY, *peers.REPOS, raw.QWEN)
CAP, CONTEXT = 96, 2048


def model_id(key):
    if key == BASE:
        separate.verify()
        pin = separate.runtime.verify()
    elif key == KEY:
        from model.nano30 import runtime
        pin = runtime.verify()
    elif key == raw.QWEN:
        revision, sha = raw.axiom_models.pinned_snapshot(key)
        return dict(revision=revision, snapshot_sha256=sha, precision="4bit",
                    format="chat", enable_thinking=False)
    else:
        return base_id(peers.verify(key))
    return dict(weights=pin["weights"], parent=pin["parent"], format="roles")


def base_id(info):
    return {k: info[k] for k in ("repo", "revision", "weights", "precision", "format")}


def decode(tok, stops, steps):
    tokens = []
    for token, _ in steps:
        if token in stops:
            break
        tokens.append(token)
        if len(tokens) == CAP:
            break
    else:
        raise ValueError("Incomplete greedy generation")
    return tok.decode(tokens, skip_special_tokens=False), len(tokens) < CAP, min(len(tokens)+1, CAP)


def load(key, mx):
    if key in (BASE, KEY):
        info = model_id(key)
        if key == BASE:
            net = separate.load()
        else:
            from model.nano30 import runtime
            net = runtime.load()
        tok = nano.Tokenizer()

        def answer(text):
            ids = nano.prompt_ids(tok, text, CAP)
            return len(ids), nano.generate_counted(mx, net, tok, ids, CAP)
        return answer, info

    raw.configure_offline_env()
    from mlx_lm.generate import generate_step
    if key == raw.QWEN:
        net, tok, meta = raw._reference(mx)
        info = {k: meta[k] for k in model_id(key)}
        stops = set(tok.eos_token_ids)
    else:
        net, tok, eos, meta = peers._load(key, mx)
        info, stops = base_id(meta), {eos}

    def answer(text):
        ids = (raw.encode_chat(tok, [dict(role="user", content=text)], enable_thinking=False)
               if key == raw.QWEN else tok.encode(text, add_special_tokens=False).ids)
        if not ids or len(ids)+CAP > CONTEXT:
            raise ValueError("Invalid prompt budget")
        steps = generate_step(mx.array(ids), net, max_tokens=CAP, prefill_step_size=128)
        return len(ids), decode(tok, stops, steps)
    return answer, info


def generate(key, prompts):
    if (key not in MODELS or not isinstance(prompts, list) or len(prompts) != 48
            or any(not isinstance(s, str) or not s.strip() or len(s) > 4096 for s in prompts)):
        raise ValueError("Expected only the 48 prompt strings")
    planner = Planner("eco")
    with model_session("benchmark", planner=planner):
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        mx.set_memory_limit(7 * 1024**3)
        mx.set_cache_limit(512 * 1024**2)
        answer, info = load(key, mx)
        rows = []
        for i, prompt in enumerate(prompts):
            if planner(CAP).check().max_tokens < CAP:
                raise ValueError("Insufficient output budget")
            length, (text, stop, count) = answer(prompt)
            rows.append(dict(index=i, prompt_tokens=length, generation_tokens=count,
                             answer=text, stopped=stop))
        return dict(key=key, info=info, rows=rows)


if __name__ == "__main__" and sys.argv[1:2] == ["--worker"]:
    json.dump(generate(sys.argv[2], json.load(sys.stdin)), sys.stdout, allow_nan=False)
    raise SystemExit


from axiom.tools.checks import run_isolated
from evals import public, public_worker
from evals.nano12_controls import save
from evals.nano26_grades import _change
from model.nano11.sources import digest
from model.nano30 import prepare

PIN = Path(__file__).with_name("nano30_tasks_first.json")
REPORT = Path(__file__).with_suffix(".json")
RUN = prepare.RUN / "tasks"
VERDICTS = RUN / "verdicts.json"


def subset(row):
    if row["suite"] == "code":
        return "code"
    if row["suite"] == "reason":
        if row["prompt"].startswith("Routes by stop\n"):
            return "route"
        if row["prompt"].startswith("A register reads "):
            return "arithmetic"
    raise ValueError("Unknown reasoning exercise")


def packet():
    pin = json.loads(prepare.PIN.read_text())
    held = prepare.held()
    _, tasks = held
    if (pin["sources"] != prepare.sources() or public.digest(held) != pin["held"]
            or len({r["id"] for r in tasks}) != 48
            or Counter(map(subset, tasks)) != {"code": 24, "route": 12, "arithmetic": 12}
            or any(r["tests"].count("assert ") != 10 for r in tasks if r["suite"] == "code")):
        raise ValueError("Changed task set")
    return tasks


def identity(tasks):
    from model.nano30 import runtime
    files = [Path(__file__), runtime.PIN, prepare.PIN, separate.PIN, peers.PINS,
             *(Path(m.__file__) for m in (runtime, separate, nano, raw, peers, raw.axiom_models)),
             prepare.HERE / "network.py", prepare.ROOT / "model/nano/model.py"]
    return dict(files=prepare.prior.prior.prior.old.files(files), tasks=public.digest(tasks),
                models={key: model_id(key) for key in MODELS}, cap=CAP, context=CONTEXT,
                versions={k: version(k) for k in ("mlx", "mlx-lm", "tokenizers", "transformers")},
                device="gpu", decoding="greedy")


def validate(arm, key, info):
    if (arm["key"] != key or arm["info"] != info or len(arm["rows"]) != 48
            or any(r["index"] != i or type(r["answer"]) is not str or type(r["stopped"]) is not bool
                   or type(r["prompt_tokens"]) is not int or not 1 <= r["prompt_tokens"] <= CONTEXT-CAP
                   or type(r["generation_tokens"]) is not int or not 1 <= r["generation_tokens"] <= CAP
                   or not r["stopped"] and r["generation_tokens"] != CAP
                   for i, r in enumerate(arm["rows"]))):
        raise ValueError("Unmatched generation")
    return arm["rows"]


def read(collect=False):
    if collect:
        if PIN.exists():
            raise FileExistsError(PIN)
        RUN.mkdir(mode=0o700, parents=True, exist_ok=True)
    tasks = packet()
    stamp = identity(tasks)
    pin = dict(identity=stamp, runs={}) if collect else json.loads(PIN.read_text())
    if pin["identity"] != stamp:
        raise ValueError("Changed task or model fingerprint")
    prompts = [r["prompt"] for r in tasks]
    arms = {}
    for key in MODELS:
        path = RUN / (key + ".json")
        if collect:
            if not path.exists():
                print("Collecting", key, flush=True)
                worker = subprocess.run([sys.executable, "-IB", __file__, "--worker", key],
                                        input=json.dumps(prompts), text=True,
                                        stdout=subprocess.PIPE, check=True, timeout=2400)
                arm = json.loads(worker.stdout)
                validate(arm, key, stamp["models"][key])
                save(path, dict(identity=stamp, arm=arm))
            pin["runs"][key] = digest(path)
        data = json.loads(public_worker.verified(path, pin["runs"][key]))
        if data["identity"] != stamp:
            raise ValueError("Different assessment inputs")
        arms[key] = validate(data["arm"], key, stamp["models"][key])
    if (stamp != identity(packet()) or set(pin["runs"]) != set(MODELS)
            or any(a["prompt_tokens"] != b["prompt_tokens"]
                   for a, b in zip(arms[BASE], arms[KEY], strict=True))):
        raise ValueError("Unmatched standalone comparison")
    if collect:
        save(PIN, pin)
    return tasks, arms


# Keep this subset specific to the exercise contract (integer lists and pure functions).
_ALLOWED = (
    ast.FunctionDef, ast.arguments, ast.arg, ast.Return, ast.Assign, ast.AugAssign,
    ast.For, ast.If, ast.IfExp, ast.Expr, ast.Continue, ast.Break, ast.Pass,
    ast.UnaryOp, ast.USub, ast.UAdd, ast.Not, ast.BoolOp, ast.And, ast.Or, ast.Lambda,
    ast.BinOp, ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Mod, ast.Pow,
    ast.Compare, ast.Lt, ast.Gt, ast.Eq, ast.NotEq, ast.LtE, ast.GtE, ast.In, ast.NotIn,
    ast.Name, ast.Load, ast.Store, ast.Constant, ast.List, ast.Tuple, ast.Subscript, ast.Slice,
    ast.ListComp, ast.GeneratorExp, ast.comprehension, ast.Call, ast.keyword, ast.Attribute,
)
_CALLS = {"abs", "enumerate", "filter", "int", "len", "list", "map", "max", "min", "reversed", "sorted", "sum"}
# A callable can be passed to map, filter or a key parameter without an ast.Call.
_BLOCKED = set(vars(builtins)) - _CALLS


def annotation(node):
    return (node is None or isinstance(node, ast.Name) and node.id in {"list", "int"}
            or isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name)
            and node.value.id == "list" and isinstance(node.slice, ast.Name) and node.slice.id == "int")


def admissible(answer):
    """Accept a whole function, optionally enclosed by one Python fence. No repairs."""
    if not answer or len(answer) > 4096 or "\x00" in answer:
        return None
    source = answer.strip()
    fence = re.fullmatch(r"\x60{3}(?:python|py)?[ \t]*\r?\n(.*?)\r?\n\x60{3}", source, re.S | re.I)
    if fence:
        source = fence[1].strip()
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError, UnicodeError):
        return None
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        return None
    fn = tree.body[0]
    args = fn.args
    if (fn.name != "process" or fn.decorator_list or not annotation(fn.returns) or args.vararg or args.kwarg
            or len(args.args) != 1 or args.defaults or args.kwonlyargs or args.posonlyargs
            or not annotation(args.args[0].annotation)):
        return None
    doc = fn.body[0].value if ast.get_docstring(fn) is not None else None
    nodes = list(ast.walk(fn))
    if (len(nodes) > 220 or not any(isinstance(n, ast.Return) for n in nodes)
            or sum(isinstance(n, (ast.For, ast.comprehension)) for n in nodes) > 2):
        return None
    for node in nodes:
        if type(node) not in _ALLOWED or (isinstance(node, ast.FunctionDef) and node is not fn):
            return None
        if isinstance(node, ast.Constant) and node is not doc:
            if type(node.value) not in (int, bool) or abs(node.value) > 128:
                return None
        if isinstance(node, ast.arg) and (node.arg.startswith("__") or node.arg in _CALLS):
            return None
        if isinstance(node, ast.Name) and (node.id.startswith("__") or node.id == "process" or node.id in _BLOCKED
                or isinstance(node.ctx, ast.Store) and node.id in _CALLS):
            return None
        if isinstance(node, ast.Attribute) and (node.attr not in ("append", "reverse", "sort")
                or not isinstance(node.ctx, ast.Load) or not isinstance(node.value, ast.Name)
                or node.value.id == args.args[0].arg):
            return None
        if isinstance(node, ast.Call) and not (
                isinstance(node.func, ast.Name) and node.func.id in _CALLS
                or isinstance(node.func, ast.Attribute)):
            return None
        if isinstance(node, (ast.BinOp, ast.AugAssign)) and isinstance(node.op, ast.Pow):
            if not (isinstance(node, ast.BinOp) and isinstance(node.right, ast.Constant)
                    and node.right.value in (2, 3) and isinstance(node.left, ast.Name)):
                return None
    # A normalized tree removes source encoding directives before the sandbox imports it.
    return ast.unparse(tree)


def execute(source, tests):
    """Run only admitted code. An unexpected sandbox exit aborts the assessment."""
    ok, failed = secrets.token_hex(24), secrets.token_hex(24)
    with TemporaryDirectory(prefix="axiom-composition-") as folder:
        root = Path(folder).resolve()
        (root/"candidate.py").write_text(source, encoding="utf-8")
        checker = root/"check.py"
        checker.write_text(
            "import sys, resource\n"
            "assert __debug__\n"
            # On this Mac RLIMIT_DATA reports infinity but rejects even a smaller limit.
            # Bound CPU and check peak resident bytes at Python execution events.
            "soft, hard = resource.getrlimit(resource.RLIMIT_CPU)\n"
            "resource.setrlimit(resource.RLIMIT_CPU, (min(3,soft), hard))\n"
            "def guard(frame, event, arg):\n"
            "    if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss > 128*1024**2:\n"
            "        raise MemoryError('Program exceeded the memory budget')\n"
            "    return guard\n"
            "sys.path.append('.')\n"
            "try:\n    from candidate import process\n    sys.settrace(guard)\n" + indent(tests, "    ") +
            f"\nexcept (ArithmeticError, AssertionError, IndexError, KeyError, MemoryError, "
            f"NameError, SyntaxError, TypeError, ValueError, AttributeError, RecursionError):\n    print({failed!r})"
            f"\nelse:\n    print({ok!r})\nfinally:\n    sys.settrace(None)\n", encoding="utf-8")
        result = run_isolated([sys.executable, "-I", "-B", "-S", str(checker)], root, timeout=5)
    if result.returncode or result.stdout.strip() not in (ok, failed):
        raise RuntimeError("Isolated Python check did not finish normally")
    return result.stdout.strip() == ok


def grade_code(cases, arms):
    count = 0
    for row in cases:
        if row["suite"] == "code":
            code = admissible(row["expected"])
            if code is None or not execute(code, row["tests"]):
                raise ValueError("Held-out Python reference failed")
            count += 1
    if count != 24:
        raise ValueError("Missing held-out Python controls")
    decisions = {}
    for key, answers in arms.items():
        outcomes = {}
        for row, response in zip(cases, answers, strict=True):
            if row["suite"] == "code":
                code = admissible(response["answer"])
                outcomes[row["id"]] = ("rejected" if code is None else
                                       "passed" if execute(code, row["tests"]) else "failed")
        decisions[key] = outcomes
    return dict(positive_controls=count, decisions=decisions)


def scores(cases, arms, votes):
    if set(arms) != set(MODELS) or set(votes) != set(MODELS):
        raise ValueError("Missing model")
    groups = {k: [] for k in MODELS}
    valid = {"passed", "failed", "rejected"}
    for key, answers in arms.items():
        if set(votes[key]) != {c["id"] for c in cases if c["suite"] == "code"}:
            raise ValueError("Missing code verdicts")
        for row, response in zip(cases, answers, strict=True):
            if row["suite"] == "code":
                status = votes[key][row["id"]]
                if status not in valid or (status == "rejected") != (admissible(response["answer"]) is None):
                    raise ValueError("Mismatched code verdict")
                passed = status == "passed"
            else:
                passed = response["answer"].strip() == row["expected"]
            groups[key].append(dict(id=row["id"], suite=subset(row), passed=passed))

    results = {}
    for name, keep in (("code", {"code"}), ("reason", {"route", "arithmetic"}),
                       ("arithmetic", {"arithmetic"}), ("route", {"route"})):
        rows = {k: [r for r in v if r["suite"] in keep] for k, v in groups.items()}
        results[name] = dict(total=len(rows[KEY]), counts={k: sum(r["passed"] for r in v)
                                                           for k, v in rows.items()},
                             raw=_change(rows[BASE], rows[KEY], track=True))
    return results


def assess(grade=False):
    if grade and REPORT.exists():
        raise FileExistsError(REPORT)
    stamp = digest(PIN)
    cases, arms = read()
    files = [PIN, Path(__file__), prepare.ROOT/"src/axiom/tools/checks.py",
             PIN.parent/"nano26_grades.py", PIN.parent/"nano11_gate.py"]
    hashes = prepare.prior.prior.prior.old.files
    source = hashes(files)
    if stamp != digest(PIN):
        raise ValueError("Changed responses")
    if grade and not VERDICTS.exists():
        print("Checking reference programs and eligible submissions in isolation", flush=True)
        save(VERDICTS, dict(files=source, **grade_code(cases, arms)))
    sha = digest(VERDICTS) if grade else json.loads(REPORT.read_text())["verdicts"]
    votes = json.loads(public_worker.verified(VERDICTS, sha))
    if votes["files"] != source or votes["positive_controls"] != 24 or source != hashes(files):
        raise ValueError("Different exercise checks")
    outcomes = votes["decisions"]
    record = dict(files=source, verdicts=sha, positive_controls=votes["positive_controls"],
                  code_status={k: dict(Counter(v.values())) for k, v in outcomes.items()},
                  scores=scores(cases, arms, outcomes))
    if grade:
        save(REPORT, record)
    if json.loads(REPORT.read_text()) != record:
        raise ValueError("Different exercise recount")
    for k, row in record["scores"].items():
        print(k, "out of", row["total"], row["counts"],
              "gains", row["raw"]["gains"], "losses", row["raw"]["losses"])
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--collect", action="store_true", help="collect first responses on MLX once")
    actions.add_argument("--grade", action="store_true", help="grade Python in isolation once")
    args = parser.parse_args()
    if args.collect:
        read(True)
        print("Sealed", digest(PIN))
    else:
        assess(args.grade)
