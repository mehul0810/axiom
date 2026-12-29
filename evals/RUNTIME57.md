# Axiom 5.7 on Qwen3.5-35B-A3B

## Matched public comparison

We ran the [seven public subsets](RUNTIME51.md) sequentially on a 32 GiB
M1 Max with macOS 27.0.1 and Transformers 5.27.1. The controls were rerun
for 5.7. Every arm received the same 10,061 input token IDs, with a
2,048-token context, 384-token output cap, greedy decoding, thinking off
and the same repetition settings. All MLX prefill steps were 128 tokens.

| Runtime | Passed | Median decode tok/s | Summed time to first token, s | Generation s | Peak MLX GiB | System swap growth MiB |
|---|---:|---:|---:|---:|---:|---:|
| 5.6 adaptive | 52/70 | 80.27 | 48.29 | 136.42 | 15.734 | 530.12 |
| 5.7 adaptive | 52/70 | 91.64 | 37.03 | 112.07 | 15.391 | 0 |
| 5.7 adaptive repeat | 52/70 | 91.71 | 35.83 | 110.92 | 15.391 | 0 |
| Native MLX | 52/70 | 72.78 | 28.02 | 122.59 | 18.480 | 0 |
| llama.cpp b13368 | 52/70 | 63.82 | — | 144.04 internal | — | 0 |

Medians cover answers longer than 32 tokens, 28 of 70 for MLX.
Generation is summed across all cases, including first tokens and
excluding loading, resource checks and grading. The MLX runs agreed on
all 6,919 generated tokens, decoded text, finish reasons and individual
grades. HumanEval+, MBPP+, RepoQA and BFCL each scored 10/10. IFEval
scored 7/10, GSM8K 5/10 and Aider Polyglot Python 0/10. Retention is
limited to this packet.

llama.cpp used Q4_K_M and generated 7,415 tokens. Its median covers
33 responses and its completion wall time including process startup
was 265.07 seconds. It matched the suite totals, passing GSM8K item 0
and missing item 5, the reverse of MLX. Its internal timer and different
quantization limit direct speed comparisons.

Compared with the fresh 5.6 run, the first 5.7 run improved median decode
throughput by 14.2%, reduced summed first-token time by 23.3% and cut
generation time by 17.8%. The first token arrived sooner in 63 of 70
cases. Median time to first token fell from 579 to 384 ms. This includes
prompt handling and first sampling. Native MLX still led on first tokens
at 241 ms median, although 5.7 finished the entire packet sooner.
Both 5.7 runs met the 85 tokens/s and sub-16 GiB targets together and
finished below 115 seconds. The second ran in a fresh process after
llama.cpp and the local verification suite.

Both Axiom builds mapped eight layers. The 5.7 run recorded 544 direct
prompt projections at the layer level (68 eligible blocks × 8 layers),
55,912 direct single-token calls and 167,736 compiled recurrent calls.
The [comparison tool](open_compare.py) checks eligible block counts and
a lower bound on recurrent calls. Runtime counters and continuous
sampling do not establish causality for individual changes.

Peak MLX includes load and generation. Both Axiom builds separately
mapped 3.376 GiB outside MLX. Peak process RSS grew from 3.85 to
5.15 and 5.65 GiB on 5.7. RSS and MLX counters overlap
and do not measure total physical footprint. Swap was sampled about
once per second across the whole system. Starting swap was 6,006 MiB
for 5.6, 5,926 and 6,733 MiB for 5.7, 6,399 MiB for native MLX and
5,846 MiB for llama.cpp. Background load
varies. The measurements do not establish sustained or energy gains.

## Regression checks

The [hardware regression](../test_runtime52.py) compared native and adaptive
logits byte for byte at 13 prompt lengths from 1 to 512, including 127,
128 and 129. Each case also compared two successive follow-up tokens.
[Projection tests](../test_runtime57.py) compared sorted gate, up and
down outputs at five sizes with the staged MLX path, rejected invalid
sizes and exercised cleanup after decode errors and cancellation.
The benchmark used eight mapped layers. The seven-layer choice has
policy tests but was not measured on this packet.

## What changes

The optional adaptive path is limited to the pinned 4-bit snapshot,
MLX 0.33.0, MLX-LM 0.32.2 and M1 Max GPU. The 4B default, fully resident
path and earlier staging modes remain available. The [5.6 Core ML
router](RUNTIME56.md) stays offline because of expert selection mismatches.

* **Prompt processing.** The final seven or eight layers now read mapped
  weights directly for sorted blocks of 8 through 127 tokens. Each route
  uses its own input vector. This avoids staging a 432 MiB expert bank
  and waiting for each staged layer. Single-token decode continues to
  share one gate and up input across eight routes. Blocks of 2–7 tokens
  keep the short gather. At 128 tokens, 1,024 routes over 256 experts
  trigger different accumulation in the pinned MLX kernel. A layer 39
  diagnostic found identical projection outputs at 127 tokens and
  differences at 128. Both the [dispatcher](../src/axiom/runtime/metal_rows.py)
  and [Metal extension](../src/axiom/runtime/metal/gather.cpp) enforce the
  cutoff. The runtime keeps the original sorted matrix path for larger blocks.
* **Recurrent decode.** On resident linear-attention layers the
  [model wrapper](../src/axiom/runtime/moe.py) packs four quantized
  input projections together. Prefill sees the original shapes as
  views. The compiled step takes both recurrent state arrays as inputs
  and returns their replacements. It only runs on a single unmasked
  token with populated state, no padding and no per-sequence lengths.
  All other cases use the existing implementation.
* **Command scheduling.** The [stream wrapper](../src/axiom/runtime/backend.py)
  allows larger batches of GPU operations during decode. It scopes
  the two [MLX command buffer limits](https://github.com/ml-explore/mlx/blob/v0.33.0/mlx/backend/metal/device.cpp#L559-L565)
  to 1,024 operations and 1,024 MiB on the inference thread when
  the default Max values apply. These thresholds control when MLX submits work.
  They do not reserve memory. The [MLX configuration scope](https://github.com/ml-explore/mlx/blob/v0.33.0/mlx/config.cpp#L106-L124)
  ends before yielding each response. Prefill, the first yield and
  caller code stay outside this scope. We check environment overrides
  and non-default programmatic settings when decode begins. A programmatic
  limit of 50 is indistinguishable from the hardware default. Set either
  limit in the environment before startup to preserve its explicit value.

## Use and rollback

Follow [the optional extension build setup](RUNTIME55.md) first.
Rebuild the extension on upgrade. No new model or quantization is needed.

```sh
sh build_metal.sh
AXIOM_EXPERT_RESIDENCY=adaptive ./axiom chat --model qwen35-35b-a3b
```

For shared sessions restart the daemon with the variable set there.
Restart without the variable for fully resident execution. Do not modify
mapped model files while serving.

## Reproduce

Use the [pinned benchmark inputs](RUNTIME52.md) and one fresh private
output directory. Run each process sequentially on AC power. Start on
5.6 commit `4ce696d` with the 5.6 extension. Retain the results directory
across the upgrade.

```sh
umask 077
out=$(mktemp -d local/bench57.XXXXXX)
py=local/qwen-env/bin/python
AXIOM_EXPERT_RESIDENCY=adaptive caffeinate -i sh evals/runtime_sample.sh "$out/v56" axiom
# Upgrade to 5.7
sh build_metal.sh
caffeinate -i sh evals/runtime_sample.sh "$out/native" native
AXIOM_EXPERT_RESIDENCY=adaptive caffeinate -i sh evals/runtime_sample.sh "$out/v57" axiom
caffeinate -i sh evals/runtime_sample.sh "$out/llama" llama --bin-dir "$BIN_DIR" --gguf "$GGUF"
"$py" -IB evals/open_compare.py --require-57-target "$out/v56.json" "$out/v57.json" "$out/native.json" "$out/llama.json"
AXIOM_EXPERT_RESIDENCY=adaptive AXIOM_TEST_MOE_GPU=1 AXIOM_TEST_AGENT_GPU=1 AXIOM_TEST_CACHE_GPU=1 ./verify.sh
```

Use a fresh stem per repetition. Compare one candidate at a time.
The strict check requires 70 matched cases with unchanged MLX results,
evidence of direct prefill and recurrent decode, at least 85 median
decode tokens/s, a peak below 16 GiB including model load, faster
summed first tokens and generation, continuous sampling and zero
observed swap growth. The additional 115-second goal is reported separately.
