"""Small Python pilots, not official EvalPlus or Aider leaderboard protocols.

All base and extra inputs for the selected EvalPlus tasks use independently
computed exact outputs. Aider's Python exercises use their original test
modules, with one generation and no repair. Download only on explicit prepare.
"""
import gzip
import hashlib
import json
from pathlib import Path
import re
import secrets
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

from axiom.tools.checks import run_isolated


_COMMIT = "7e0611e77b54e2dea774cdc0aa00cf9f7ed6144f"
_FILES = {
    "humanevalplus": (
        "HumanEvalPlus.jsonl.gz",
        "https://github.com/evalplus/humanevalplus_release/releases/download/v0.1.10/HumanEvalPlus.jsonl.gz",
        "272720b90ac375502c8ed23cd791c2a93dfb22a911641a494da74a426c09f101"),
    "mbppplus": (
        "MbppPlus.jsonl.gz",
        "https://github.com/evalplus/mbppplus_release/releases/download/v0.2.0/MbppPlus.jsonl.gz",
        "af43697e8791c4c149bdfd6b489d8b5412507551ac20e28a439f650b8225db63"),
    "polyglot": (
        "polyglot.zip",
        f"https://codeload.github.com/Aider-AI/polyglot-benchmark/zip/{_COMMIT}",
        "98c528e991135c82ff309d297e140dd3f648b9e466785f58d251cf2ef8496203"),
}
_ORACLES = {
    "HumanEval/23": len,
    "HumanEval/27": str.swapcase,
    "HumanEval/53": lambda x, y: x + y,
    "Mbpp/127": lambda x, y: x * y,
    "Mbpp/227": min,
    "Mbpp/477": str.lower,
}
_PILOT = frozenset(_ORACLES)
_ORACLES.update({
    "HumanEval/28": "".join,
    "HumanEval/34": lambda items: sorted(dict.fromkeys(items)),
    "HumanEval/35": max,
    "HumanEval/41": lambda n: n * n,
    "HumanEval/42": lambda items: [1 + value for value in items],
    "HumanEval/48": lambda s: s == "".join(reversed(s)),
    "HumanEval/54": lambda a, b: sorted(set(a)) == sorted(set(b)),
    "Mbpp/17": lambda side: side * 4,
    "Mbpp/101": lambda items, k: items[k - 1],
    "Mbpp/168": lambda items, x: sum(item == x for item in items),
    "Mbpp/257": lambda x, y: (y, x),
    "Mbpp/269": ord,
    "Mbpp/565": list,
    "Mbpp/600": lambda n: (n & 1) == 0,
})
_PILOT_EXERCISES = {"poker": 37, "dominoes": 13, "transpose": 12}
_EXERCISES = {
    **_PILOT_EXERCISES, "connect": 10, "forth": 54, "hangman": 7,
    "proverb": 8, "react": 14, "wordy": 25, "zipper": 14,
}
_PREFIX = "Return only the complete Python implementation.\n"
_LIMIT = 12 * 1024 * 1024


def _check(data, suite):
    if hashlib.sha256(data).hexdigest() != _FILES[suite][2]:
        raise ValueError(f"Public benchmark archive mismatch: {suite}")


def _archive(cache, suite):
    path = Path(cache) / _FILES[suite][0]
    if path.is_symlink() or not path.is_file() or path.stat().st_size > _LIMIT:
        raise ValueError(f"Missing or invalid {suite} cache. Prepare public data first.")
    data = path.read_bytes()
    _check(data, suite)
    return data


def prepare(cache):
    cache.mkdir(parents=True, exist_ok=True)
    for suite, (name, url, _) in _FILES.items():
        path = cache / name
        if path.exists():
            _archive(cache, suite)
            continue
        with urlopen(url, timeout=45) as response:
            data = response.read(_LIMIT + 1)
        _check(data, suite)
        with path.open("xb") as output:
            output.write(data)


def _evalplus(cache, suite):
    lines = gzip.decompress(_archive(cache, suite)).splitlines()
    return {row["task_id"]: row for row in map(json.loads, lines) if row["task_id"] in _ORACLES}


def _exercise(cache, name):
    from io import BytesIO
    root = f"polyglot-benchmark-{_COMMIT}/python/exercises/practice/{name}/"
    with ZipFile(BytesIO(_archive(cache, "polyglot"))) as archive:
        return tuple(archive.read(root + filename).decode() for filename in (
            ".docs/instructions.md", f"{name}.py", f"{name}_test.py", ".meta/example.py"))


def cases(cache, expanded=False):
    result = []
    for suite in ("humanevalplus", "mbppplus"):
        for key, row in sorted(_evalplus(cache, suite).items()):
            if not expanded and key not in _PILOT:
                continue
            result.append(dict(suite=suite, id=key, prompt=_PREFIX + row["prompt"].strip(),
                               tests=len(row["base_input"]) + len(row["plus_input"]),
                               source=_FILES[suite][1], _cache=str(cache)))
    for name, count in (_EXERCISES if expanded else _PILOT_EXERCISES).items():
        instructions, stub, _, _ = _exercise(cache, name)
        result.append(dict(suite="polyglot", id=f"python/{name}", tests=count,
                           prompt=_PREFIX + instructions.strip() + "\n\n" + stub.strip(),
                           source=_FILES["polyglot"][1], _cache=str(cache)))
    return result


def _runner(case):
    suite, key, cache = case["suite"], case["id"], case["_cache"]
    if suite == "polyglot":
        name = key.removeprefix("python/")
        count = _EXERCISES[name]
        _, _, tests, _ = _exercise(cache, name)
        return name, tests + f"""
import sys
suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
result = unittest.TextTestRunner().run(suite)
assert result.testsRun == {count} and result.wasSuccessful() and not result.skipped
"""
    row = _evalplus(cache, suite)[key]
    function = row["entry_point"]
    checks = [(args, _ORACLES[key](*args)) for args in row["base_input"] + row["plus_input"]]
    return "candidate", f"""from candidate import {function}
for args, expected in {checks!r}:
    assert {function}(*args) == expected
"""


def grade(case, answer):
    blocks = re.findall(r"```(?:python|py)?[ \t]*\r?\n(.*?)```", answer, re.S | re.I)
    code = (blocks[-1] if blocks else answer).strip()
    if not code or len(code) > 32768 or "\x00" in code:
        return False
    name, checks = _runner(case)
    marker = secrets.token_hex(24)
    with TemporaryDirectory(prefix="axiom-public-") as directory:
        root = Path(directory).resolve()
        (root / f"{name}.py").write_text(code, encoding="utf-8")
        script = root / "check.py"
        script.write_text("import sys\nsys.path.append('.')\n" + checks + f"\nprint({marker!r})\n",
                          encoding="utf-8")
        try:
            result = run_isolated([sys.executable, "-I", "-B", "-S", str(script)], root, timeout=10)
        except subprocess.TimeoutExpired:
            return False
        except RuntimeError as exc:
            if str(exc) == "Stopped after 256 KiB of output.":
                return False
            raise
        if result.returncode and result.stdout.startswith("sandbox-exec:"):
            raise RuntimeError("Public Python checks could not start the macOS sandbox.")
        return result.returncode == 0 and marker in result.stdout.splitlines()
