# Axiom 5.1 on Qwen3.5-35B-A3B

## Results

The three MLX runs matched on every input ID sequence, all 6,919 generated
tokens, finish reasons, decoded text and case outcomes. The GGUF input IDs
also matched on all 70 cases. GGUF passed GSM8K item 0 and missed item 5.
The MLX runs did the reverse.

| Public subset | 5.0 | 5.1 | Native MLX | llama.cpp |
|---|---:|---:|---:|---:|
| HumanEval+ | 10 | 10 | 10 | 10 |
| MBPP+ | 10 | 10 | 10 | 10 |
| Aider Polyglot Python | 0 | 0 | 0 | 0 |
| RepoQA | 10 | 10 | 10 | 10 |
| IFEval | 7 | 7 | 7 | 7 |
| BFCL | 10 | 10 | 10 | 10 |
| GSM8K | 5 | 5 | 5 | 5 |
| **Total** | **52/70** | **52/70** | **52/70** | **52/70** |

Eight Polyglot generations hit the cap per runtime. The two remaining
MLX responses failed their tests. For example, transpose stripped spaces
that needed to be preserved. A larger budget would require a separate
paired run and cannot be assumed to fix those failures.

| Runtime | Total generation seconds | Median decode tokens/s | Peak MLX GiB |
|---|---:|---:|---:|
| 5.0 | 117.58 | 76.04 | 18.48 |
| 5.1 | 117.42 | 75.91 | 18.48 |
| Native MLX | 119.04 | 75.89 | 18.48 |
| llama.cpp | 149.81 internal, 268.36 with startup | 61.40 | n/a |

One sequential run per arm. Decode medians use generations longer than
32 tokens (28 MLX cases and 33 GGUF cases). MLX counts tokens after the
first through synchronized completion. GGUF uses its own evaluation
counters and produced 7,415 tokens. Its cumulative child-process peak RSS
was 20.80 GiB. These figures cannot isolate a backend speed or memory ratio.
MLX generation speed and peak allocations were effectively unchanged.

### What changed

- Managed model verification uses up to three shard readers, retaining full
  digest checks and rechecking identities. For three passes per version over
  the same 14 files in order 5.0, 5.1, 5.1, 5.0, 5.0, 5.1, median
  verify_files time fell from 9.83 to 4.87 seconds (50.4% less).
  This measures verification alone. Legacy pinned models use a different path.
- The planner accounts for ten full-attention layers and 30 recurrent layers.
  Here that means 20 KiB per token and about 61 MiB fixed per branch. With
  two branches at 16,384 tokens it reserves 799,866,880 bytes for cache.
  The 21.76 GiB estimated working set includes the model and workspace.
  It does not predict memory used by other apps. System swap reached
  about 8 GiB. Keep the 4B default on this 32 GiB machine.
- All measured public prompts used 128-token prefill under the low profile,
  which disables checkpoints. Under ordinary caching, MoE now reuses only
  complete chunks with a matching step and leaves a full penalty window.
  Unit tests cover this path. Its real multi-turn speed remains unmeasured.
- A separate three-pair daemon test used the same loaded model and a
  ten-token cap on a request for the word amber. After 2.05 seconds,
  check_idle left a median 83.05 MiB of reusable allocator blocks on 5.0
  and zero on 5.1. Both kept 19,498,262,666 active bytes and returned
  amber again after cleanup. Idle release runs once per burst, with unload
  taking priority. A request arriving mid-cleanup may briefly queue.
- A discarded trial clearing after every response took 127.29 seconds.
  A compiled penalty experiment changed FP16 scores on Metal and was
  also excluded. No scoring, sampling or weight precision changes were made.

## Scope

This is a paired sample of 70 public tasks, ten per suite from the
[pinned public packet](PUBLIC.md). The tasks and graders are adaptations.
Results do not represent full official leaderboard runs. The packet SHA-256 is
`142829705629ce9090f39935ec955ddeef8a3f0cfee2a180b7ac9ed4b8cbcfda`.

Each arm gets a single first attempt with no tools, thinking, retries, routing,
cross-case cache, or prior answers. The limit is 384 generated tokens within
2,048 context tokens. Decoding is greedy with a 1.08 repetition penalty over
20 tokens. Python checks run in the existing macOS sandbox. The graders see
test data only after inference. Keep raw output private.

The Mac has an M1 Max with 32 GPU cores and 32 GiB unified memory, macOS
27.0.1, MLX 0.33.0, MLX-LM 0.32.2 and Transformers 5.27.1. All MLX runs
use the same [4-bit group-64 affine snapshot](https://huggingface.co/mlx-community/Qwen3.5-35B-A3B-4bit/tree/1e20fd8d42056f870933bf98ca6211024744f7ec).
Native calls MLX-LM stream_generate directly. Axiom measures DaemonStream
in-process without socket or UI latency. Each process warms up once.
Time includes template encoding and synchronized completion, excluding
verification, loading, system pressure sampling and grading.

The [llama.cpp b13368 arm64 build](https://github.com/ggml-org/llama.cpp/releases/tag/b13368)
uses [Unsloth Q4_K_M](https://huggingface.co/unsloth/Qwen3.5-35B-A3B-GGUF/tree/bc014a17be43adabd7066b7a86075ff935c6a4e2).
It checks the rendered MLX prompt against llama-tokenize before each completion.
The different quantization can change answers. Internal eval timing excludes
most process startup. Completion wall time includes loading per request.
Cumulative child RSS includes tokenization and differs from MLX allocator peaks.

## Reproduce locally

Use an existing Axiom environment with sufficient available memory. Run one
backend at a time. Use a private output directory and fresh filenames.

```sh
./axiom models download mlx-community/Qwen3.5-35B-A3B-4bit --revision 1e20fd8d42056f870933bf98ca6211024744f7ec --as qwen35-35b-a3b --kind text
./axiom bench --public --expanded --prepare
./axiom bench --public --expanded --check
umask 077
out=$(mktemp -d local/bench51.XXXXXX)
py=local/qwen-env/bin/python
"$py" -IB evals/open_public.py native --expanded > "$out/native.json"
"$py" -IB evals/open_public.py axiom --expanded > "$out/axiom.json"
"$py" -IB evals/open_public.py llama --expanded --bin-dir "$BIN_DIR" --gguf "$GGUF" > "$out/llama.json"
```

Set BIN_DIR to the extracted, pinned llama.cpp directory and GGUF to
`Qwen3.5-35B-A3B-Q4_K_M.gguf`. The [backend](llama_compare.py) checks
executable, dylib and model digests. It starts no server.

For the previous runtime, export the reviewed 5.0 sources. Point only the
managed library and the shared hardware lock at the current checkout.
The public harness and graders stay the same.

```sh
mkdir "$out/v50"
git archive e2969c557e92a0fbabae17db53a8ca0d584983a6 | tar -x -C "$out/v50"
"$py" -IB - "$out/v50" axiom --expanded > "$out/base.json" <<'PY'
from pathlib import Path
import runpy, sys
archive = Path(sys.argv.pop(1)).resolve()
sys.path[:0] = [str(archive), str(archive / "src")]
import axiom_models, axiom_resources, axiom_cache, axiom_daemon, axiom_hub
axiom_resources.ROOT = Path.cwd()
axiom_models.LIBRARY = Path.cwd() / "local/models"
runpy.run_path("evals/open_public.py", run_name="__main__")
PY
```
