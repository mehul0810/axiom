# Axiom Setup & Compatibility Guide

This guide covers setting up Axiom from a fresh clone on Apple Silicon.

## Quick start (Apple Silicon Mac)

```sh
git clone https://github.com/mehul0810/axiom.git
cd axiom
./setup.sh
./axiom chat
```

`./setup.sh` performs these steps safely and idempotently:
1. Checks that you are running **macOS on Apple Silicon (`arm64`)**.
2. Finds **Python 3.11 or newer** (prefers `python3.11`, falls back to `python3`).
3. Creates `local/qwen-env/` and installs the pinned dependencies from
   [`model/qwen_eval/requirements-chat.txt`](model/qwen_eval/requirements-chat.txt).
4. Downloads the pinned `mlx-community/Qwen3.5-4B-4bit` snapshot
   (`revision 0e7ffd5c629ef7719d4cbc04069232580bfa9d9c`, ~3.1 GB) into
   `local/qwen-models/qwen35-4b/` and verifies every file checksum.

To inspect your environment without installing or downloading anything:

```sh
./setup.sh --check
```

To install only the Python environment (skipping the ~3.1 GB model download):

```sh
./setup.sh --skip-model
```

## Requirements & compatibility

| Command group | Platform | Python | Disk | Peak memory (approx.) |
| --- | --- | --- | --- | --- |
| `./axiom brief`, `./axiom check-python` | macOS, Linux | 3.10+ (stdlib only) | < 1 MB | Minimal CPU |
| `./axiom chat`, `./axiom code`, `./axiom agent` | macOS Apple Silicon (`arm64`) | 3.11+ | ~3.5 GB (env + model) | ~2.7–3.6 GB MLX / ~3.0 GB RSS |

### Pinned model dependencies

From [`model/qwen_eval/requirements-chat.txt`](model/qwen_eval/requirements-chat.txt):

```text
mlx==0.33.0
mlx-metal==0.33.0
mlx-lm==0.32.2
transformers==5.27.1
tokenizers==0.23.3
huggingface-hub==2.8.0
```

These exact pins were tested on **macOS 27.0.1 with an Apple M1 Max (32 GB unified memory)**.
Newer or older macOS/Python versions may work with different `mlx`/`mlx-lm` wheels,
but exact reproduction and prompt-cache behavior are only verified against the pins above.

### Unified memory guidance

- **32 GB Apple Silicon:** Runs comfortably alongside a normal dev workflow. In benchmarks,
  `Qwen3.5-4B-4bit` used ~2.75 GB peak MLX allocation (~3.03 GB RSS) for the 24-task packet
  and ~2.61 GB follow-up peak with prefix caching enabled.
- **16 GB Apple Silicon:** Expected to fit when other heavy apps are closed, but **not yet
  benchmarked** in this repository.
- **8 GB Apple Silicon:** Not tested and likely tight under normal macOS overhead.

## Manual setup (alternative to `./setup.sh`)

```sh
python3.11 -m venv local/qwen-env
local/qwen-env/bin/python -m pip install -r model/qwen_eval/requirements-chat.txt
HF_HOME="$PWD/local/qwen-hf" local/qwen-env/bin/python - <<'PYMODEL'
from huggingface_hub import snapshot_download

snapshot_download(
    "mlx-community/Qwen3.5-4B-4bit",
    revision="0e7ffd5c629ef7719d4cbc04069232580bfa9d9c",
    local_dir="local/qwen-models/qwen35-4b",
    allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt"],
)
PYMODEL
```

## Environment variables

| Variable | Default | Purpose |
| --- | --- | --- |
| `AXIOM_SETUP_PYTHON` | `python3.11` / `python3` | Interpreter (3.11+) used by `./setup.sh` to create `local/qwen-env` |
| `AXIOM_CHAT_PYTHON` | `./local/qwen-env/bin/python` | Python interpreter used by `./axiom chat`, `code`, and `agent` |
| `AXIOM_PYTHON` | `python3` | Python interpreter used by `./axiom brief` and `check-python` |

## Offline use & privacy

- Model weights live under gitignored `local/qwen-models/qwen35-4b/` and are **not** stored in Git.
- After `./setup.sh` completes, `./axiom chat`, `./axiom code`, `./axiom agent`,
  `./axiom brief`, and `./axiom check-python` run **locally and offline**.
- Every model load verifies the local snapshot checksums before reading weights.
- Remember that `./axiom code` and `./axiom agent` run caller-supplied test commands with
  your normal user permissions (no sandbox).

## What is *not* included in this repository

The `model/` directory preserves earlier research and from-scratch training experiments
for reference. Those archived folders reference local checkpoints and datasets that live
outside Git (`../axiom24/`, `../axiom13/`, `../../work/`). They are **not** required for
any active `./axiom` command. See [`model/README.md`](model/README.md) for the breakdown.

## Troubleshooting

- **`Python 3.11 or newer is required`:** Install Python 3.11 (for example,
  `brew install python@3.11`) and rerun `./setup.sh`, or set `AXIOM_SETUP_PYTHON=/path/to/python3.11`.
- **`Axiom chat, code and agent need the local Qwen environment`:** Run `./setup.sh`
  (or point `AXIOM_CHAT_PYTHON` to a compatible environment).
- **`Downloaded model failed integrity verification` / `Unexpected snapshot contents`:**
  Check that no extra files or symlinks were placed in `local/qwen-models/qwen35-4b/`,
  then remove `local/qwen-models/qwen35-4b/` and rerun `./setup.sh`.
- **CPU mode is very slow:** `./axiom chat --device cpu` works as a diagnostic path,
  but Metal (`--device gpu`, the default) is strongly recommended on Apple Silicon.
- **No GPU / restricted sandbox:** MLX startup may still require Metal access even
  when `--device cpu` is selected.
- **Unit tests fail on optional Metal test:** `MetalParity` is opt-in and normally
  skipped during `python3 -B -m unittest -v`.
