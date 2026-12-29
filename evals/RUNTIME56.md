# Axiom 5.6 on Qwen3.5-35B-A3B

## Public comparison

We ran the [seven public subsets](RUNTIME51.md), ten cases each, on a
32 GiB Apple M1 Max running macOS 27.0.1, MLX 0.33.0, MLX-LM 0.32.2
and Transformers 5.27.1. Each engine received the same tokenized prompts,
greedy decoding, thinking disabled, a 2,048-token context and a 384-token
cap. MLX used a 128-token prefill step. Decode medians include responses
longer than 32 tokens, 28 for MLX and 33 for llama.cpp. Generation time
includes prompt processing and excludes loading, resource checks and grading.

| Runtime | Passed | Median decode tok/s | Generation s | Peak MLX GiB | System swap start → peak MiB |
|---|---:|---:|---:|---:|---:|
| 5.5 Metal | 52/70 | 75.91 | 123.80 | 17.164 | 5,198 → 5,198 |
| 5.6 adaptive | 52/70 | 78.32 | 136.10 | 15.472 | 5,796 → 5,796 |
| Native MLX | 52/70 | 59.90 | 150.44 | 18.480 | 5,070 → 5,350 |
| llama.cpp | 52/70 | 62.18 | 150.73 internal | n/a | 4,958 → 4,958 |

HumanEval+, MBPP+, RepoQA and BFCL each scored 10/10. IFEval scored 7/10,
GSM8K 5/10 and Aider Polyglot Python 0/10. The MLX runs matched all
6,919 generated tokens, answer text, finish reasons and per-case grades.
The public packet only establishes retention on these cases.
Separate M1 Max regressions matched native prefill and follow-up logits
byte for byte at 13 prompt lengths from 1 through 512. The raw Metal
tests also covered masked rows and paired and down projections across
all eight mapped layers.

llama.cpp b13368 generated 7,415 tokens with Q4_K_M. It passed GSM8K
item 0 and missed item 5, the reverse of MLX. Its completion wall time
including process startup was 301.97 seconds. The internal timing and
different quantization limit cross-engine speed comparisons.

## Where the time and memory went

With eight mapped layers, 5.6 reduced peak MLX memory by 1.69 GiB
and improved median decode throughput by 3.2% over 5.5. Summed time
after first tokens fell from 90.83 to 87.56 seconds. Summed time through
first tokens rose from 32.97 to 48.54 seconds. Overall generation took
9.9% longer. The 80 tokens/s target was missed. Use 5.5 for prompt-heavy
work while investigating the extra prompt time. These sequential runs
do not isolate the effect of prefill changes from machine load.

MLX active memory just after loading went from 16.472 to 14.784 GiB.
Metal file mappings grew from 1.688 to 3.376 GiB. Peak RSS rose from
4.19 to 5.58 GiB. Median GPU utilization was 94% for 5.5, 86% for 5.6,
97% for native and 79% for llama.cpp. The final run used the direct
path for 55,912 of 56,832 mapped layer calls. Setup utility QoS succeeded.
The final run recorded zero successful generation priority overrides
and 175.86 process CPU seconds across the packet loop. The prototype
recorded 37 successful overrides. The counter does not separate policy
suppression from rejected requests. No CPU speedup or placement on a
particular core type is established.

On the same 5.6 binary, four-layer Metal staging and eight-layer
adaptive execution produced the same 779 tokens on seven requests.
Median post-request footprint fell from 16.984 to 15.245 GiB. Generation
took 14.53 and 16.85 seconds respectively. This comparison uses the
5.6 gather in both modes. The 5.5 row in the public table above uses
the original 5.5 binary.

The [projection benchmark](expert_bandwidth.py) measured 83.64 GB/s
for staging and 174.74 GB/s for direct reads, counting useful 4-bit
weights, BF16 scales and biases. Each batch used 16 single-token states,
eight routes per state and three projections at layer 39. Outputs matched
byte for byte before 12 timed batches per method with alternating order.
This measures effective payload per second including dispatch. Physical
DRAM traffic, energy and 30-minute sustained performance remain unverified.
The lower-pressure seven-layer policy was unit tested only.

The first direct projection prototype without vectorized, masked prefill
ran at 78.74 tokens/s and took 127.65 seconds, including 40.33 seconds
through first tokens. A subsequent full run of the revised build matched
the outputs but had 594- and 472-second gaps in sampling. We excluded
that run from the timing comparison and added a continuity check.

System swap and GPU utilization are device-wide, sampled about once
per second. Starting swap and other activity varied. File mappings live
outside the MLX allocator. RSS includes file-backed pages and may omit
Metal allocations. These counters overlap and cannot be added together.
The seven-request [footprint probe](residency_probe.py) reports macOS
physical footprint after requests. It does not establish peak footprint.

## Using adaptive execution

Follow the [5.5 build instructions](RUNTIME55.md) for the managed 35B
4-bit snapshot on M1 Max. Rebuild even if the 5.5 extension is installed.

```sh
sh build_metal.sh
AXIOM_EXPERT_RESIDENCY=adaptive ./axiom chat --model qwen35-35b-a3b
```

Set the variable on the daemon process for shared sessions. Restart with
`metal` for 5.5 staging or unset it for the fully resident path. The 4B
default and other hardware paths are unchanged.

* At model load the [scheduler](../src/axiom/runtime/scheduling.py)
  selects seven mapped layers in normal conditions or eight when free
  memory is below 30%, swap reaches 2,048 MiB, recent growth reaches
  128 MiB or readings are missing. Mapping stays fixed until reload to
  avoid weight churn. The planner still checks pressure before requests.
* A short-lived utility QoS worker prepares file mappings while the main
  thread packs resident layers. Generation can request user-initiated
  priority when thermal and power data are available and there are no
  warnings except stable high swap. Eco requests suppress the boost.
  [macOS chooses the physical cores](https://developer.apple.com/documentation/apple-silicon/tuning-your-code-s-performance-for-apple-silicon/). No core affinity is asserted.
* For one-token decode, the [Metal projection](../src/axiom/runtime/metal/gather.cpp)
  reads the mapped row, scale and bias directly. It accumulates in float
  with the 4-bit affine grouping and reduction order of the pinned MLX
  implementation. This eliminates a 13.5 MiB intermediate per mapped
  layer per token. Wider input uses a vectorized gather. Sorted prefill
  retains the 256-row layout to keep kernel selection stable. It masks
  unused rows with a sentinel so the gather writes zeros there without
  reading the corresponding weights. The expert row counter measures
  allocated slots. Direct calls also include single-token prefill tails.
  Expert selection and sampling stay unchanged. Do not edit or replace
  mapped files while serving.

## Neural Engine qualification

[Offline probe](ane_router.py) of the real 256-expert router at zero-based
layer 32 on one fixed synthetic text. We captured 1,024 hidden states
from eight consecutive 128-token blocks. We converted the gate to a
Core ML FP16 1×1 convolution and compared the unordered top-eight sets
after MLX softmax and selection. The first two widths use the first 128
positions. Medians cover 30 warm calls at each width. Core ML timings
exclude input preparation and output transfer back to MLX. MLX calls
include a synchronization. These are isolated operator measurements.

| Tokens per call | MLX µs | Core ML CPU µs | CPU + NE µs | Preferred for CPU + NE | Matching top-eight sets, CPU + NE |
|---|---:|---:|---:|---|---:|
| 1 | 168.52 | 58.35 | 71.21 | CPU | 76/128 |
| 128 | 353.67 | 214.94 | 228.23 | CPU | 75/128 |
| 1,024 | 920.31 | 1,356.73 | 1,321.17 | Neural Engine | 935/1,024 |

The [compute plan](https://developer.apple.com/documentation/coreml/mlcomputeplan) reports preferred placement. This does not verify
per-operation hardware execution. No Core ML variant preserved all scores.
The FP16 conversion and backend both differ, so the mismatches cannot be
attributed solely to the ANE. Production routing stays on MLX. Core ML
tools are optional and the probe never receives a user prompt.

For the separate probe, install the conversion tools outside the normal
runtime and run from the repository root with the local MLX environment.

```sh
local/qwen-env/bin/python -m pip install --only-binary=:all: --no-deps --target local/ane-build coremltools==9.0 pyaml==26.7.0 attrs==26.1.0 cattrs==26.2.1 sympy==1.14.0 mpmath==1.4.1 tqdm==4.70.2
AXIOM_EXPERT_RESIDENCY=metal local/qwen-env/bin/python -IB evals/ane_router.py
```

## Reproduce the comparison

Run sequentially with the [pinned inputs](RUNTIME52.md) on the same
Mac. Start with the 5.5 extension on commit `4d855fd`. Retain the
private results directory across the upgrade. Use a new stem for each
run. The sampler adds the expanded packet flag. On AC power, use
`caffeinate -i` for the duration of each benchmark to prevent idle sleep.

```sh
umask 077
out=$(mktemp -d local/bench56.XXXXXX)
py=local/qwen-env/bin/python
AXIOM_EXPERT_RESIDENCY=metal caffeinate -i sh evals/runtime_sample.sh "$out/v55" axiom
sh evals/runtime_sample.sh "$out/native" native
sh evals/runtime_sample.sh "$out/llama" llama --bin-dir "$BIN_DIR" --gguf "$GGUF"
# After upgrading to 5.6
sh build_metal.sh
AXIOM_EXPERT_RESIDENCY=adaptive caffeinate -i sh evals/runtime_sample.sh "$out/v56" axiom
"$py" -IB evals/open_compare.py --require-direct "$out/v55.json" "$out/v55.json" "$out/v56.json" "$out/native.json" "$out/llama.json"
AXIOM_EXPERT_RESIDENCY=metal "$py" -IB evals/residency_probe.py "$out/v55.json"
AXIOM_EXPERT_RESIDENCY=adaptive "$py" -IB evals/residency_probe.py "$out/v55.json"
"$py" -IB evals/expert_bandwidth.py
AXIOM_EXPERT_RESIDENCY=adaptive AXIOM_TEST_MOE_GPU=1 AXIOM_TEST_AGENT_GPU=1 AXIOM_TEST_CACHE_GPU=1 ./verify.sh
```

`--require-direct` checks for a full direct Metal run and rejects any
MLX output change. The direct count must include at least one full
set of mapped layers per token after the first, measured in aggregate.
Test one candidate at a time with `--require-56-target`
for the stricter check. It also requires 80 or more median decode tokens/s,
peak MLX allocation below 16 GiB, and no sampled swap growth in the
same run. Each swap reading needs a timestamp with at most three seconds
between consecutive samples. The total span must cover at least the
summed verification, loading and generation time within three seconds.
The footprint probe is separate.
