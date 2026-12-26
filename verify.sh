#!/bin/sh
set -eu

AXIOM_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$AXIOM_DIR"

RUN_BENCH=0
case "$*" in
    '') ;;
    --bench) RUN_BENCH=1 ;;
    *) echo "Usage: ./verify.sh [--bench]" >&2; exit 2 ;;
esac

echo "=== 1. Shell syntax ==="
for script in axiom setup.sh verify.sh; do
    sh -n "$script"
done

echo "=== 2. Setup & hardware check ==="
./setup.sh --check
PYTHON="$AXIOM_DIR/local/qwen-env/bin/python"
AXIOM_PYTHON="$PYTHON" ./axiom doctor

echo "=== 3. Python bytecode compile check ==="
"$PYTHON" -B -m compileall -q src evals tuning model/nano model/nano11 model/nano12 model/nano13 model/nano14 model/nano15 model/nano16 model/nano17 model/nano17_bridge model/nano18 model/nano19 model/nano20 model/nano21 model/nano22 model/nano23 model/nano24 model/nano25 model/nano_lab model/qwen_eval axiom_*.py test_*.py

echo "=== 4. Unit & regression tests ==="
if [ "$RUN_BENCH" -eq 1 ]; then
    export AXIOM_TEST_CACHE_GPU=1
fi
"$PYTHON" -B -m unittest discover -s . -p "test_*.py" -q < /dev/null
"$PYTHON" -B -m unittest discover -s model/qwen_eval -p "test_*.py" -q < /dev/null
IMAGE_PYTHON="${AXIOM_IMAGE_PYTHON:-$AXIOM_DIR/local/image-env/bin/python}"
if [ -x "$IMAGE_PYTHON" ]; then
    echo "=== Optional image runtime checks ==="
    "$IMAGE_PYTHON" -B -m unittest -q test_image_inputs test_image_jobs test_diffusers test_mflux_lora test_sd_lora < /dev/null
else
    echo "SKIP: install the optional image environment to exercise pixel operations."
fi

echo "=== 5. Python, PHP, Node and Blender fixtures ==="
"$PYTHON" -B evals/run_eval.py --run-suite --blender

if [ "$RUN_BENCH" -eq 1 ]; then
    echo "=== 6. Live Apple Silicon MLX model benchmark ==="
    "$PYTHON" -B evals/model_bench.py
fi

echo "=== Local verification finished. See SKIP lines for any unavailable checks. ==="
