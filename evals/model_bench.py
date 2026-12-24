"""Execution-based model comparison harness across registry models."""

import argparse
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from axiom.runtime.backend import make_mlx_backend, make_repetition_processors
from axiom_models import resolve_model_path

CODE_BLOCK = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)

TASKS = [
    {
        "id": "py_median",
        "prompt": "Write ONLY a ```python``` block defining median(values) supporting odd/even lists and raising ValueError on empty input.",
        "test": "\nassert median([3, 1, 2]) == 2\nassert median([4, 1, 3, 2]) == 2.5\n",
    },
    {
        "id": "py_flatten",
        "prompt": "Write ONLY a ```python``` block defining flatten(items) that recursively flattens nested lists.",
        "test": "\nassert flatten([1, [2, [3, 4]], 5]) == [1, 2, 3, 4, 5]\n",
    },
]


def _extract_code(text):
    matches = CODE_BLOCK.findall(text or "")
    return matches[-1].strip() if matches else None


def run_model_bench(model_key=None, max_tokens=256):
    key, model_path, _ = resolve_model_path(model_key)
    load_fn, release_fn, stream_generate = make_mlx_backend(model_path, device="gpu")
    processors = make_repetition_processors(1.08)
    model, tokenizer = load_fn()
    passed = 0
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
                    print(f"[FAIL] {task['id']} ({elapsed:.2f}s): no code block")
                    continue
                script = Path(tmp) / f"{task['id']}.py"
                script.write_text(code + "\n" + task["test"], encoding="utf-8")
                res = subprocess.run([sys.executable, "-B", str(script)], capture_output=True, text=True, timeout=15, check=False)
                ok = res.returncode == 0
                if ok:
                    passed += 1
                status = "PASS" if ok else "FAIL"
                print(f"[{status}] {task['id']} ({elapsed:.2f}s)")
    finally:
        model = None
        tokenizer = None
        release_fn()
    print(f"Model {key}: {passed}/{len(TASKS)} passed")
    return 0 if passed == len(TASKS) else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=None, help="Registry model key from models.json")
    parser.add_argument("--max-tokens", type=int, default=256)
    args = parser.parse_args()
    return run_model_bench(args.model, max_tokens=args.max_tokens)


if __name__ == "__main__":
    raise SystemExit(main())
