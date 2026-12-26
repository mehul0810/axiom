"""Disjoint Python pilot, not the official EvalPlus protocol.

Select by task ID and bounded input metadata before reading solutions. Freeze
a digest of each pinned reference's complete ordered result stream, computed
in its own sandbox. Candidates receive only the original prompt at inference
and only the test inputs in a fresh sandbox at grading time. Exact Python
types and values count, including list vs tuple and bool vs int.
"""
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
import secrets
import subprocess
import sys
from tempfile import TemporaryDirectory

from axiom.tools.checks import run_isolated
from evals import public_code

PACKET = Path(__file__).with_name("holdout18_code_manifest.json")
SHA256 = "ae94156ecc0d08e63a9d915ee2c316a33932bbe8692fade050c2b46ae4385510"
SUITES = ("humanevalplus", "mbppplus")
CACHE = PACKET.resolve().parents[1] / "local/public"

# Prompt/contract review of the ranked prefix, before running any answers.
_SKIP = {
    "HumanEval/160": "Exponent chains with unbounded intermediate results",
    "Mbpp/602": "No specified return when there is no repeated character",
    "Mbpp/16": "Ambiguous substring vs full-string match",
    "Mbpp/430": "Unspecified parabola parameterization",
    "Mbpp/721": "Non-integral averages",
}


def _bounded(value):
    if type(value) is list:
        return len(value) <= 512 and all(map(_bounded, value))
    if type(value) is str:
        return len(value) <= 512
    return type(value) is int and abs(value) <= 10_000


def _select(suite):
    lines = gzip.decompress(public_code._archive(CACHE, suite)).splitlines()
    rows = {row["task_id"]: row for row in map(json.loads, lines)}
    picks = {}
    for key in sorted(rows, key=lambda k: sha256(("axiom-holdout18:" + k).encode()).digest()):
        row = rows[key]
        if (key in public_code._ORACLES or key in _SKIP or row["atol"]
                or len(row["prompt"]) > 900 or "tuple" in row["contract"]
                or type(row["base_input"]) is not list or type(row["plus_input"]) is not list):
            continue
        inputs = row["base_input"] + row["plus_input"]
        if len(repr(inputs)) <= 100_000 and all(map(_bounded, inputs)):
            picks[key] = row
            if len(picks) == 8:
                return picks
    raise ValueError("Insufficient eligible Python tasks")


def _manifest():
    data = PACKET.read_bytes()
    if sha256(data).hexdigest() != SHA256:
        raise ValueError("Python holdout manifest hash mismatch")
    return json.loads(data)


def cases():
    manifest = _manifest()
    result = []
    for suite in SUITES:
        rows = _select(suite)
        if list(manifest[suite]) != list(rows):
            raise ValueError("Python holdout selection changed")
        for key, row in rows.items():
            result.append(dict(suite=suite, id=key, source=public_code._FILES[suite][1],
                               prompt=public_code._PREFIX + row["prompt"].strip(),
                               tests=len(row["base_input"]) + len(row["plus_input"])))
    return result


def _digest(row, code):
    # Some result streams exceed the sandbox stdout bound. Hash incrementally
    # with unambiguous line framing over exact, deterministic builtin values.
    inputs = row["base_input"] + row["plus_input"]
    marker = secrets.token_hex(24)
    runner = f"""import sys
from hashlib import sha256
sys.path.append('.')
from candidate import {row['entry_point']} as solve

def supported(value):
    if type(value) in (tuple, list):
        return all(map(supported, value))
    return type(value) in (str, bool, int)

digest = sha256()
for args in {inputs!r}:
    value = solve(*args)
    if not supported(value):
        raise TypeError("Unexpected return type")
    digest.update((ascii(value) + '\\n').encode('ascii'))
print({marker!r}, digest.hexdigest())
"""
    with TemporaryDirectory(prefix="axiom-holdout18-") as directory:
        root = Path(directory).resolve()
        (root / "candidate.py").write_text(code, encoding="utf-8")
        script = root / "check.py"
        script.write_text(runner, encoding="utf-8")
        try:
            result = run_isolated([sys.executable, "-I", "-B", "-S", str(script)], root, timeout=10)
        except subprocess.TimeoutExpired:
            return None
        except RuntimeError as exc:
            if str(exc) == "Stopped after 256 KiB of output.":
                return None
            raise
        if result.returncode and result.stdout.startswith("sandbox-exec:"):
            raise RuntimeError("Python holdout could not start the macOS sandbox.")
        if result.returncode == 0:
            matches = re.findall(rf"^{marker} ([0-9a-f]{{64}})$", result.stdout, re.M)
            if len(matches) == 1:
                return matches[0]
        return None


def grade(case, answer):
    blocks = re.findall(r"```(?:python|py)?[ \t]*\r?\n(.*?)```", answer, re.S | re.I)
    code = (blocks[-1] if blocks else answer).strip()
    if not code or len(code) > 32768 or "\x00" in code:
        return False
    suite, key = case["suite"], case["id"]
    expected = _manifest()[suite][key]
    if not re.fullmatch("[0-9a-f]{64}", expected):
        raise ValueError("Invalid reference digest")
    return _digest(_select(suite)[key], code) == expected
