# Axiom 5.5 on Qwen3.5-35B-A3B

Two full runs reached **72.57 and 76.76 median decode tokens/s**,
both at **17.164 GiB peak MLX memory**. All 6,919 generated tokens matched 5.4 and native
MLX. This is a speed gain with a lower MLX peak. The median macOS
process footprint after completion increased slightly.

## Public comparison

These are the [same seven public subsets](RUNTIME51.md), ten cases each,
on a 32 GiB M1 Max running macOS 27.0.1 and Transformers 5.27.1. All
arms used identical prompt IDs, greedy decoding, thinking off, a 2,048
token context and a 384-token output cap. MLX used 128-token prefill.
Decode medians cover responses longer than 32 tokens, 28 for MLX.

| Runtime | Passed | Median decode tok/s | Generation s | Peak MLX GiB | System swap start → peak MiB |
|---|---:|---:|---:|---:|---:|
| 5.4 demand | 52/70 | 50.15 | 184.41 | 17.448 | 4,751 → 5,234 |
| 5.5 Metal | 52/70 | 72.57 | 128.41 | 17.164 | 5,473 → 5,473 |
| 5.5 Metal repeat | 52/70 | 76.76 | 122.49 | 17.164 | 6,551 → 6,551 |
| Native MLX | 52/70 | 53.26 | 172.77 | 18.480 | 5,082 → 7,751 |
| llama.cpp b13368 Q4_K_M | 52/70 | 62.41 | 149.32 internal | n/a | 5,297 → 5,297 |

All MLX grades, token hashes, answer text and finish reasons matched.
Scores were 10/10 on HumanEval+, MBPP+, RepoQA and BFCL, 7/10 on
IFEval, 5/10 on GSM8K and 0/10 on Aider Polyglot Python. These
measurements do not establish quality outside this packet. A separate
Metal check matched native prefill and follow-up logits byte for byte
at 13 prompt lengths from 1 to 512. The raw gather test verified sparse,
duplicate and boundary routes across all four mapped layers.

llama.cpp matched the suite totals. It passed GSM8K item 0 and missed
item 5, the reverse of MLX. Its median covers 33 responses. Completion
wall time including process startup was 275.02 seconds. The GGUF
quantization and internal timing differ from MLX, so avoid inferring
a cross-engine speedup ratio.

Versus 5.4, the first 5.5 run had 44.7% higher median decode throughput,
30.4% less total generation time and 291 MiB lower peak MLX allocation.
Summed time through first token went from 47.13 to 33.93 seconds.
All 28,416 staged calls ran on Metal. Device-wide median GPU utilization
rose from 73% to 95%. System swap was sampled once per second over
each whole process. Starting loads differed, so this does not establish
repeatable swap savings.

The repeat ran in a fresh process after the local regression suite.
The 5.5 kernel bound 1.688 GiB of file mappings separately from MLX.
Peak process RSS rose from 2.84 GiB in 5.4 to 5.15 and 5.50 GiB in 5.5.
On the seven-request footprint probe, 5.4 demand took 19.43 seconds,
versus 15.26 and 13.27 seconds on two 5.5 runs. All 779 tokens matched.
Median post-request footprint was 16.947 GiB for CPU staging and
16.984 GiB for both Metal runs, a 38 MiB increase.

## Local setup

The Metal mode is optional. Keep the existing 4B default and resident
35B path unless explicitly choosing an expert loading mode. The native
extension targets the managed 35B 4-bit revision on M1 Max with
MLX and MLX Metal 0.33.0, MLX-LM 0.32.2 and Apple command line tools.
Build locally from the repository root in the environment used to run Axiom.
No new package is required for the resident or 5.4 paths.

```sh
local/qwen-env/bin/python -m pip install --no-deps --only-binary=:all: --target local/metal-build nanobind==3.1.0
sh build_metal.sh
AXIOM_EXPERT_RESIDENCY=metal ./axiom chat --model qwen35-35b-a3b
```

The build uses a separate directory for headers. Rebuild after changing
the native source or Python environment. Set the variable on the daemon
process for shared sessions. Restart without it for resident mode or
use `demand` for the [5.4 CPU staging path](RUNTIME54.md).
Never replace or edit a mapped model file while serving requests.

## Execution and accounting

The [Metal kernel](../src/axiom/runtime/metal/gather.cpp) receives the
router's indices directly on the MLX stream. The last four layers gather
packed weights, scales and biases into one MLX array per layer. The GPU
reconstructs unaligned words from the original safetensors bytes.
Decode gathers eight routes per token per layer. Repeated indices retain
their positions. Sorted prefill keeps all 256 rows to preserve kernel
selection. MLX performs the original quantized matrix multiplications.
No extra expert cache, speculative routing, weight conversion or second
checkpoint is required.

The MLX peak counts the output workspace and model allocations, including
load. The extension also binds 36 private file mappings to Metal, outside
the MLX allocator. Mapped capacity is not a measurement of physical
residency. RSS includes file-backed pages and can miss Metal allocations.
The separate [footprint probe](residency_probe.py) measures the macOS
process footprint after requests, not a peak. These counters overlap.

## Reproduce

Run sequentially on the same Mac. Use [the pinned local inputs](RUNTIME52.md)
and retain the output directory across upgrades. Start on 5.4
commit `00ce7c0`. The normal sampler adds the expanded packet flag.
All run reports stay local. Use a fresh output stem for each repetition.

```sh
umask 077
out=$(mktemp -d local/bench55.XXXXXX)
py=local/qwen-env/bin/python
AXIOM_EXPERT_RESIDENCY=demand sh evals/runtime_sample.sh "$out/v54" axiom
sh evals/runtime_sample.sh "$out/native" native
# After upgrading and building the optional extension
AXIOM_EXPERT_RESIDENCY=metal "$py" -IB evals/residency_probe.py "$out/v54.json"
AXIOM_EXPERT_RESIDENCY=metal sh evals/runtime_sample.sh "$out/metal" axiom
AXIOM_EXPERT_RESIDENCY=demand "$py" -IB evals/residency_probe.py "$out/v54.json"
AXIOM_EXPERT_RESIDENCY=metal "$py" -IB evals/residency_probe.py "$out/v54.json"
sh evals/runtime_sample.sh "$out/llama" llama --bin-dir "$BIN_DIR" --gguf "$GGUF"
"$py" -IB evals/open_compare.py --require-55-target "$out/v54.json" "$out/v54.json" "$out/native.json" "$out/metal.json" "$out/llama.json"
AXIOM_EXPERT_RESIDENCY=metal AXIOM_TEST_MOE_GPU=1 "$py" -Bm unittest test_runtime52 test_runtime53 test_runtime54 test_runtime55
```

For a second full run, repeat the Metal sampler with a fresh stem and
pass its JSON separately to the comparison tool with the same reference.

The target check requires a CPU-staged reference, 70 matched cases, exact
MLX outputs, recorded extension digest, mapped bytes and a native gather
for every staged call. A single candidate must achieve at least 70 median
decode tokens/s and strictly less than 17.5 GiB peak MLX memory. Run this
check separately for each candidate when testing repeatability.
