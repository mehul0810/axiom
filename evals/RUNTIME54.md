# Axiom 5.4 on Qwen3.5-35B-A3B

Demand loading saved 1.69 GiB of loaded MLX allocations and 0.99 GiB
at peak. A separate seven-request check measured a 1.67 GiB smaller
median macOS process footprint after completion. The cost was substantial.
Median decode throughput fell 35% versus [5.3](RUNTIME53.md). Use the
resident default for speed. To prioritize memory, start a new session with

```sh
AXIOM_EXPERT_RESIDENCY=demand ./axiom chat --model qwen35-35b-a3b
```

For shared sessions set the variable on the daemon process before loading
the model. Omit the variable and restart to restore the resident path.
The default chat model remains 4B. This mode requires the verified
35B 4-bit snapshot, M1 Max GPU, MLX 0.33.0 and MLX-LM 0.32.2.
Other models, CPU, training and the native control retain their usual path.

## Public comparison

Fresh sequential runs on a 32 GiB M1 Max, macOS 27.0.1, Transformers
5.27.1. The [seven public subsets](RUNTIME51.md) have ten tasks each.
All arms used identical prompt IDs, greedy decoding, thinking off,
2,048 context and a 384-token cap. MLX prefill steps were 128 tokens.

| Runtime | Passed | Median decode tok/s | Generation seconds | Peak MLX GiB | System swap start → peak MiB |
|---|---:|---:|---:|---:|---:|
| 5.3 | 52/70 | 77.85 | 118.09 | 18.437 | 1,994 → 7,316 |
| 5.4 demand | 52/70 | 50.54 | 178.49 | 17.448 | 6,966 → 6,966 |
| Native MLX | 52/70 | 59.06 | 158.50 | 18.480 | 5,896 → 9,099 |
| llama.cpp b13368 Q4_K_M | 52/70 | 62.53 | 151.67 internal | n/a | 6,566 → 6,566 |

All 6,919 MLX output tokens, answers, finish reasons and grades matched.
The Metal test also matched native prefill and follow-up logits byte
for byte at 13 lengths from 1 to 512 tokens.
Each MLX arm scored 10/10 on HumanEval+, MBPP+, RepoQA and BFCL,
7/10 on IFEval, 5/10 on GSM8K and 0/10 on Aider Polyglot Python.
MLX medians cover 28 responses above 32 tokens. Summed time through
the first token was 29.45 s for 5.3, 42.69 s for demand and 42.52 s
for native. This sample cannot establish general model quality.

llama.cpp matched the suite totals, gaining GSM8K item 0 and losing
item 5 against MLX. It generated 7,415 tokens with 33 responses above
32 tokens. Completion wall time including process startup was 300.85 s.
The GGUF quantization, internal timing and process model differ from MLX.
Use the scores for comparison and avoid cross-engine speedup ratios.

The one-second system swap samples include loading and grading. Demand
ended at 6,870 MiB. Starting conditions differed, so zero sampled growth
in one run does not establish a repeatable swap reduction. Device-wide
GPU utilization medians were 98% for 5.3 and native and 73% for demand.

## How residency changes

The [expert store](../src/axiom/runtime/residency.py) uses a read-only
mapping of the existing final shard. The first 36 layers retain packed
weights. For layers 37–40, each unsorted gather selects the unique
routed experts and maps repeated IDs back to their original positions.
Single-token decode stages eight of 256 experts per layer. There is no
pruning, approximation, new quantization or second copy on disk.
The OS controls reclaim of clean file pages. Bringing IDs to the CPU
and staging about 54 MiB of expert rows per generated token costs time.

An initial prototype also compacted sorted prefill. It changed the
response to packet index 22 and was rejected. Sorted prefill now keeps
the full expert dimension and synchronizes each staged layer before
continuing. The final run recorded 339,493 staged rows in 28,416 layer
calls excluding warmup. No public answers influenced routing.

MLX allocations exclude CPU staging and file pages. Process peak RSS
was higher for demand (4.33 GiB versus 2.46 GiB in 5.3 and 8.96 GiB
in native). RSS alone misses much of the Metal allocation. Do not add
these counters. For an independent measurement, the footprint probe
used Darwin's ri_phys_footprint after each request at zero-based packet
positions 22, 0, 9, 18, 30, 42 and 64. Both profiles reproduced all
779 tokens. Median footprint was 18.62 GiB resident versus 16.95 GiB
demand, with generation taking 14.14 s and 19.54 s respectively.
These are post-request samples, not peaks.

## Reproduce

Use the [pinned local setup](RUNTIME52.md) and one model at a time.
Use 5.3 commit `60a3543` for the original baseline. Keep the private
reports across the upgrade. The footprint control uses the unchanged
resident policy in 5.4. The comparison exits nonzero on mismatched
MLX output or missing demand activity.

```sh
umask 077
unset AXIOM_EXPERT_RESIDENCY
out=$(mktemp -d local/bench54.XXXXXX)
py=local/qwen-env/bin/python
sh evals/runtime_sample.sh "$out/base" axiom
# After upgrading
sh evals/runtime_sample.sh "$out/native" native
AXIOM_EXPERT_RESIDENCY=demand sh evals/runtime_sample.sh "$out/demand" axiom
"$py" -IB evals/residency_probe.py "$out/base.json"
AXIOM_EXPERT_RESIDENCY=demand "$py" -IB evals/residency_probe.py "$out/base.json"
sh evals/runtime_sample.sh "$out/llama" llama --bin-dir "$BIN_DIR" --gguf "$GGUF"
"$py" -IB evals/open_compare.py --require-residency "$out/base.json" "$out/base.json" "$out/demand.json" "$out/native.json" "$out/llama.json"
AXIOM_EXPERT_RESIDENCY=demand AXIOM_TEST_MOE_GPU=1 "$py" -Bm unittest test_runtime52 test_runtime53 test_runtime54
```
