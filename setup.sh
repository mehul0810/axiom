#!/bin/sh
set -eu

AXIOM_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
ENV_DIR="$AXIOM_DIR/local/qwen-env"
ENV_PYTHON="$ENV_DIR/bin/python"
REQ_FILE="$AXIOM_DIR/model/qwen_eval/requirements-chat.txt"
MODEL_KEY="qwen35-4b"
MODEL_REPO="mlx-community/Qwen3.5-4B-4bit"
MODEL_REV="0e7ffd5c629ef7719d4cbc04069232580bfa9d9c"
MODEL_DIR="$AXIOM_DIR/local/qwen-models/$MODEL_KEY"
HF_CACHE_DIR="$AXIOM_DIR/local/qwen-hf"

CHECK_ONLY=0
SKIP_MODEL=0

usage() {
    cat <<'USAGE'
Usage: ./setup.sh [--check] [--skip-model] [--help]

Sets up Axiom's local Apple Silicon environment under ./local/:
  1. Checks macOS arm64 (Apple Silicon) and Python 3.11+.
  2. Creates local/qwen-env and installs model/qwen_eval/requirements-chat.txt.
  3. Downloads and verifies the pinned Qwen3.5 4B 4-bit MLX model (~3.1 GB).

Options:
  --check       Verify platform, Python, environment, and model without changing files.
  --skip-model  Set up the Python environment without downloading model weights.
  --help        Show this message and exit.

Environment variables:
  AXIOM_SETUP_PYTHON  Python 3.11+ executable used to create local/qwen-env.
USAGE
}

for arg in "$@"; do
    case "$arg" in
        --check) CHECK_ONLY=1 ;;
        --skip-model) SKIP_MODEL=1 ;;
        --help|-h) usage; exit 0 ;;
        *)
            printf 'Unknown option: %s\n' "$arg" >&2
            usage >&2
            exit 2
            ;;
    esac
done

fail() {
    printf 'Error: %s\n' "$1" >&2
    exit 1
}

check_python_311() {
    candidate=$1
    command -v "$candidate" >/dev/null 2>&1 || return 1
    "$candidate" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)' >/dev/null 2>&1
}

venv_stale_target() {
    pip_script="$ENV_DIR/bin/pip"
    [ -f "$pip_script" ] || return 1
    shebang=$(head -n 1 "$pip_script" 2>/dev/null || true)
    case "$shebang" in
        "#!$ENV_DIR/bin/python"*) return 1 ;;
        "#!"*)
            printf '%s' "${shebang#\#!}"
            return 0
            ;;
    esac
    return 1
}

verify_model_with() {
    py=$1
    "$py" -B - "$AXIOM_DIR" "$MODEL_KEY" <<'PYVERIFY'
import sys
from pathlib import Path

root = Path(sys.argv[1])
key = sys.argv[2]
sys.path.insert(0, str(root / "model" / "qwen_eval"))
from speed import verify_model

verify_model(key)
PYVERIFY
}

os_name=$(uname -s)
arch_name=$(uname -m)
if [ "$os_name" != "Darwin" ] || [ "$arch_name" != "arm64" ]; then
    fail "Axiom local MLX inference requires macOS on Apple Silicon (detected $os_name $arch_name). See SETUP.md for CPU-only stdlib commands (./axiom brief, ./axiom check-python)."
fi

setup_python=""
if [ -n "${AXIOM_SETUP_PYTHON:-}" ]; then
    if check_python_311 "$AXIOM_SETUP_PYTHON"; then
        setup_python="$AXIOM_SETUP_PYTHON"
    else
        fail "AXIOM_SETUP_PYTHON ($AXIOM_SETUP_PYTHON) is not an executable Python 3.11+ interpreter."
    fi
elif check_python_311 python3.11; then
    setup_python="python3.11"
elif check_python_311 python3; then
    setup_python="python3"
fi

if [ -z "$setup_python" ]; then
    fail "Python 3.11 or newer is required (recommended: brew install python@3.11). See SETUP.md."
fi

py_version=$("$setup_python" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")')
printf 'Platform: %s %s\n' "$os_name" "$arch_name"
printf 'Python:   %s (%s)\n' "$setup_python" "$py_version"

if [ "$CHECK_ONLY" -eq 1 ]; then
    status=0
    if [ -x "$ENV_PYTHON" ] && check_python_311 "$ENV_PYTHON"; then
        if stale_target=$(venv_stale_target); then
            printf 'Venv:     STALE (wrapper points to %s)\n' "$stale_target"
            status=1
        else
            printf 'Venv:     OK (%s)\n' "$ENV_DIR"
        fi
    else
        printf 'Venv:     MISSING or outdated (%s)\n' "$ENV_DIR"
        status=1
    fi
    if [ "$SKIP_MODEL" -eq 0 ]; then
        if [ -x "$ENV_PYTHON" ] && verify_model_with "$ENV_PYTHON" >/dev/null 2>&1; then
            printf 'Model:    OK (%s)\n' "$MODEL_DIR"
        else
            printf 'Model:    MISSING or unverified (%s)\n' "$MODEL_DIR"
            status=1
        fi
    fi
    if [ "$status" -ne 0 ]; then
        printf 'Run ./setup.sh to complete setup.\n' >&2
    fi
    exit "$status"
fi

[ -f "$REQ_FILE" ] || fail "Missing requirements file: $REQ_FILE"
mkdir -p "$AXIOM_DIR/local"

if [ ! -x "$ENV_PYTHON" ]; then
    printf 'Creating virtual environment at %s ...\n' "$ENV_DIR"
    "$setup_python" -m venv "$ENV_DIR"
elif ! check_python_311 "$ENV_PYTHON"; then
    fail "Existing $ENV_PYTHON is older than Python 3.11. Move or remove $ENV_DIR and rerun ./setup.sh."
elif stale_target=$(venv_stale_target); then
    printf 'Detected moved virtual environment (was %s).\n' "$stale_target"
    printf 'Rebuilding %s (model snapshot in local/qwen-models is preserved) ...\n' "$ENV_DIR"
    rm -rf "$ENV_DIR"
    "$setup_python" -m venv "$ENV_DIR"
else
    printf 'Using existing virtual environment at %s\n' "$ENV_DIR"
fi

printf 'Installing pinned dependencies from model/qwen_eval/requirements-chat.txt ...\n'
"$ENV_PYTHON" -m pip install --disable-pip-version-check -r "$REQ_FILE"

if [ "$SKIP_MODEL" -eq 0 ]; then
    if verify_model_with "$ENV_PYTHON" >/dev/null 2>&1; then
        printf 'Verified existing model snapshot at %s\n' "$MODEL_DIR"
    else
        printf 'Downloading %s (rev %s, ~3.1 GB) ...\n' "$MODEL_REPO" "$MODEL_REV"
        mkdir -p "$MODEL_DIR" "$HF_CACHE_DIR"
        HF_HOME="$HF_CACHE_DIR" "$ENV_PYTHON" -B - "$MODEL_REPO" "$MODEL_REV" "$MODEL_DIR" <<'PYDL'
import sys
from huggingface_hub import snapshot_download

repo, rev, local_dir = sys.argv[1], sys.argv[2], sys.argv[3]
snapshot_download(
    repo,
    revision=rev,
    local_dir=local_dir,
    allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt"],
)
PYDL
        printf 'Verifying downloaded model checksums ...\n'
        verify_model_with "$ENV_PYTHON" || fail "Downloaded model failed integrity verification."
    fi
fi

cat <<'DONE'

Axiom setup complete.

Next steps:
  ./axiom chat                         Start local chat (Qwen3.5 4B 4-bit)
  ./axiom brief ./notes --output b.md  Draft a cited brief (no model needed)
  ./axiom check-python path/to/file.py Check Python syntax (no model needed)
  python3 -B -m unittest -v            Run the unit test suite

See SETUP.md for memory guidance, environment variables, and troubleshooting.
DONE
