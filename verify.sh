#!/bin/sh
set -eu

AXIOM_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$AXIOM_DIR"

RUN_BENCH=0
if [ "${1-}" = "--bench" ]; then
    RUN_BENCH=1
fi

echo "=== 1. Shell syntax ==="
sh -n axiom setup.sh verify.sh

echo "=== 2. Python bytecode compile check ==="
python3 -B -m compileall -q src evals axiom_*.py test_*.py

echo "=== 3. Setup & hardware check ==="
./setup.sh --check
./axiom doctor

echo "=== 4. Unit & regression tests ==="
python3 -B -m unittest discover -s . -p "test_*.py" -q < /dev/null

echo "=== 5. Real multi-language & Blender execution suite ==="
python3 -B evals/run_eval.py --run-suite --blender

if [ "$RUN_BENCH" -eq 1 ]; then
    echo "=== 6. Live Apple Silicon MLX model benchmark ==="
    local/qwen-env/bin/python -B evals/model_bench.py
fi

echo "=== All local Axiom checks passed ==="
