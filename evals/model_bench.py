"""Execution-based model comparison harness across registry models."""

import argparse
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from axiom.runtime.backend import make_mlx_backend, make_repetition_processors
from axiom_models import resolve_model_path

CODE_BLOCK = re.compile(r"```(?:python|py|php|js|javascript)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)

TASKS = [
    {
        "id": "py_median",
        "lang": "python",
        "prompt": "Write ONLY a ```python``` block defining median(values) supporting odd/even lists and raising ValueError on empty input.",
        "test": "\nassert median([3, 1, 2]) == 2\nassert median([4, 1, 3, 2]) == 2.5\n",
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
        "test": "\nif (!has_key(['k' => null], 'k') || has_key(['k' => null], 'x')) { exit(1); }\n",
    },
    {
        "id": "js_sort_desc",
        "lang": "node",
        "prompt": "Write ONLY a ```javascript``` block defining function sortDesc(nums) returning a new array sorted descending without mutating input.",
        "test": "\nconst orig=[3,1,2]; const r=sortDesc(orig); if (r.join(',')!=='3,2,1' || orig.join(',')!=='3,1,2') process.exit(1);\n",
    },
]


def _extract_code(text):
    matches = CODE_BLOCK.findall(text or "")
    return matches[-1].strip() if matches else None


def _run_task(task, code, tmp_dir):
    lang = task["lang"]
    if lang == "python":
        script = Path(tmp_dir) / f"{task['id']}.py"
        script.write_text(code + "\n" + task["test"], encoding="utf-8")
        return subprocess.run([sys.executable, "-B", str(script)], capture_output=True, text=True, timeout=15, check=False)
    if lang == "php":
        php = shutil.which("php")
        if not php:
            return None
        script = Path(tmp_dir) / f"{task['id']}.php"
        body = code if code.lstrip().startswith("<?php") else "<?php\n" + code
        script.write_text(body + "\n" + task["test"], encoding="utf-8")
        return subprocess.run([php, str(script)], capture_output=True, text=True, timeout=15, check=False)
    if lang == "node":
        node = shutil.which("node")
        if not node:
            return None
        script = Path(tmp_dir) / f"{task['id']}.js"
        script.write_text(code + "\n" + task["test"], encoding="utf-8")
        return subprocess.run([node, str(script)], capture_output=True, text=True, timeout=15, check=False)
    return None


def run_model_bench(model_key=None, max_tokens=256):
    key, model_path, _ = resolve_model_path(model_key)
    load_fn, release_fn, stream_generate = make_mlx_backend(model_path, device="gpu")
    processors = make_repetition_processors(1.08)
    model, tokenizer = load_fn()
    passed = total = 0
    try:
        with tempfile.TemporaryDirectory() as tmp:
            for task in TASKS:
                t0 = time.perf_counter()
                ids = tokenizer.apply_chat_template(
                    [{"role": "user", "content": task["prompt"]}],
                    tokenize=True, add_generation_prompt=True, enable_thinking=False,
                )
                pieces = [r.text for r in stream_generate(model, tokenizer, prompt=ids, max_tokens=max_tokens, logits_processors=processors)]
                elapsed = time.perf_counter() - t0
                code = _extract_code("".join(pieces))
                if not code:
                    total += 1
                    print(f"[FAIL] {task['id']} ({elapsed:.2f}s): no code block")
                    continue
                res = _run_task(task, code, tmp)
                if res is None:
                    print(f"[SKIP] {task['id']} (runtime missing)")
                    continue
                total += 1
                ok = res.returncode == 0
                if ok:
                    passed += 1
                print(f"[{'PASS' if ok else 'FAIL'}] {task['id']} ({elapsed:.2f}s)")
    finally:
        model = None
        tokenizer = None
        release_fn()
    print(f"Model {key}: {passed}/{total} passed")
    return 0 if passed == total else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=None, help="Registry model key from models.json")
    parser.add_argument("--max-tokens", type=int, default=256)
    args = parser.parse_args()
    return run_model_bench(args.model, max_tokens=args.max_tokens)


if __name__ == "__main__":
    raise SystemExit(main())
