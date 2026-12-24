"""Execution-based model comparison harness across registry models."""

import argparse
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from axiom.runtime.backend import encode_chat, make_mlx_backend, make_repetition_processors
from axiom.tools.checks import run_isolated
from axiom_models import check_snapshot, resolve_model_path
from axiom_resources import model_session

CODE_BLOCK = re.compile(r"```(?:python|py|php|js|javascript)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)

TASKS = [
    {
        "id": "py_median",
        "lang": "python",
        "prompt": "Write ONLY a ```python``` block defining median(values) supporting odd/even lists and raising ValueError on empty input.",
        "test": """assert median([3, 1, 2]) == 2
assert median([4, 1, 3, 2]) == 2.5
try:
    median([])
except ValueError:
    pass
else:
    raise AssertionError('expected ValueError')
""",
    },
    {
        "id": "py_flatten",
        "lang": "python",
        "prompt": "Write ONLY a ```python``` block defining flatten(items) that recursively flattens nested lists.",
        "test": "\nassert flatten([1, [2, [3, 4]], 5]) == [1, 2, 3, 4, 5]\n",
    },
    {
        "id": "php_array_key",
        "lang": "php",
        "prompt": "Write ONLY a ```php``` block defining function has_key(array $a, string $k): bool that returns true even when the value is null, and false when missing.",
        "test": "if (has_key(['k' => null], 'k') !== true || has_key(['k' => null], 'x') !== false) { exit(1); }",
    },
    {
        "id": "js_sort_desc",
        "lang": "node",
        "prompt": "Write ONLY a ```javascript``` block defining function sortDesc(nums) returning a new array sorted descending without mutating input.",
        "test": """{
    const assert = require("node:assert/strict");
    for (const [values, expected] of [[[3,1,2], [3,2,1]], [[2,10,-4,2], [10,2,2,-4]], [[], []]]) {
        const input = [...values];
        const sorted = sortDesc(input);
        assert.notStrictEqual(sorted, input);
        assert.deepStrictEqual(sorted, expected);
        assert.deepStrictEqual(input, values);
    }
}""",
    },
]


def _extract_code(text):
    matches = CODE_BLOCK.findall(text or "")
    return matches[-1].strip() if matches else None


def _runtime(lang):
    if lang == "python":
        return sys.executable
    if lang in ("php", "node"):
        return shutil.which(lang)
    raise ValueError(f"Unsupported runtime: {lang}")


def _run_task(task, code, tmp_dir, *, runtime=None):
    """A zero exit alone cannot distinguish a pass from an early exit."""
    lang = task["lang"]
    runtime = runtime or _runtime(lang)
    if not runtime:
        return None
    marker = "AXIOM_PASSED_" + secrets.token_hex(12)
    if lang == "python":
        cmd, ext, finish = [runtime, "-I", "-B", "-S"], "py", f'print("{marker}")'
    elif lang == "php":
        cmd, ext, finish = [runtime, "-n"], "php", f'echo "{marker}\\n";'
        code = re.sub(r"^<\?php\b", "", code.strip(), flags=re.IGNORECASE).removesuffix("?>")
        if "<?" in code or "?>" in code:
            raise ValueError("Expected a single PHP code block.")
        code = "<?php\n" + code
    elif lang == "node":
        cmd, ext, finish = [runtime], "js", f'console.log("{marker}");'
    else:
        raise ValueError(f"Unsupported runtime: {lang}")
    with tempfile.TemporaryDirectory(dir=tmp_dir) as work:
        script = Path(work).resolve() / f"solution.{ext}"
        script.write_text(code + "\n" + task["test"] + "\n" + finish + "\n", encoding="utf-8")
        result = run_isolated([*cmd, str(script)], work, timeout=15)
    if result.returncode == 0 and marker not in result.stdout.splitlines():
        raise ValueError("Program exited before the checks completed.")
    return result


def run_model_bench(model_key=None, max_tokens=256):
    key, model_path, spec = resolve_model_path(model_key, capability="code")
    context_limit = spec.get("max_context", 8192)
    if not 1 <= max_tokens < context_limit:
        raise ValueError(f"--max-tokens must be positive and leave room for the prompt in {context_limit} tokens.")
    with model_session("benchmark") as plan:
        check_snapshot(model_path, spec)
        return _evaluate(key, model_path, context_limit, max_tokens, plan.prefill_step_size)


def _evaluate(key, model_path, context_limit, max_tokens, step):
    load_fn, release_fn, stream_generate = make_mlx_backend(model_path, device="gpu")
    processors = make_repetition_processors(1.08)
    passed = total = skipped = 0
    try:
        model, tokenizer = load_fn()
        with tempfile.TemporaryDirectory() as tmp:
            for task in TASKS:
                runtime = _runtime(task["lang"])
                if not runtime:
                    skipped += 1
                    print(f"[SKIP] {task['id']} ({task['lang']} runtime missing)")
                    continue
                total += 1
                t0 = time.perf_counter()
                ids = encode_chat(tokenizer, [{"role": "user", "content": task["prompt"]}])
                if len(ids) + max_tokens > context_limit:
                    print(f"[FAIL] {task['id']}: prompt and response exceed the {context_limit}-token context.")
                    continue
                pieces = [r.text for r in stream_generate(model, tokenizer, prompt=ids, max_tokens=max_tokens,
                                                           prefill_step_size=step, logits_processors=processors)]
                elapsed = time.perf_counter() - t0
                code = _extract_code("".join(pieces))
                if not code:
                    print(f"[FAIL] {task['id']} ({elapsed:.2f}s): no code block")
                    continue
                try:
                    res = _run_task(task, code, tmp, runtime=runtime)
                except (ValueError, RuntimeError, OSError, subprocess.TimeoutExpired) as error:
                    print(f"[FAIL] {task['id']}: {error}")
                    continue
                ok = res.returncode == 0
                if ok:
                    passed += 1
                print(f"[{'PASS' if ok else 'FAIL'}] {task['id']} ({elapsed:.2f}s)")
    finally:
        model = None
        tokenizer = None
        release_fn()
    print(f"Model {key}: {passed}/{total} passed, {skipped} skipped")
    return 0 if passed == total and not skipped else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", metavar="KEY", help="Installed coding model (default: configured code model)")
    parser.add_argument("--max-tokens", type=int, default=256)
    args = parser.parse_args()
    try:
        return run_model_bench(args.model, max_tokens=args.max_tokens)
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        parser.exit(2, f"Axiom benchmark: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
