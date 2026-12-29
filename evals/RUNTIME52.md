# Axiom 5.2 on Qwen3.5-35B-A3B

On this 32 GiB M1 Max, 5.2 decoded about 3% faster and used 33.8 MiB less
peak MLX memory. Time for all 70 requests was effectively unchanged. All
6,919 generated MLX tokens, stop reasons, texts and case grades matched
[5.1](https://github.com/mehul0810/axiom/commit/4b4174201212806c696fc701d7f5be2a5a548782).
The 4B default remains in place.

## Matched public comparison

These are the [same pinned public subsets and scoring rules](RUNTIME51.md),
ten cases per suite. They are small, adapted samples. The 70-case packet
digest was `142829705629ce9090f39935ec955ddeef8a3f0cfee2a180b7ac9ed4b8cbcfda`.
All four runs used identical prompt IDs, greedy generation, thinking off,
a 384-token response cap and a 2,048-token context. The MLX planner used
128-token prefill under memory pressure. Each request began with no saved
prefix. The four arms ran sequentially on macOS 27.0.1, MLX 0.33.0,
MLX-LM 0.32.2 and Transformers 5.27.1.

| Runtime | Passed | Median decode tokens/s | Total generation s | Peak MLX GiB | System swap start → peak GiB |
|---|---:|---:|---:|---:|---:|
| 5.1 | 52/70 | 75.91 | 117.21 | 18.480 | 6.01 → 8.30 |
| 5.2 | 52/70 | 78.15 | 117.67 | 18.447 | 8.00 → 8.00 |
| Native MLX | 52/70 | 75.70 | 120.13 | 18.480 | 6.65 → 8.02 |
| llama.cpp b13368 Q4_K_M | 52/70 | 60.85 | 154.10 internal | n/a | 7.45 → 7.45 |

All scored 10/10 on HumanEval+, MBPP+, RepoQA and BFCL, 7/10 on IFEval,
5/10 on GSM8K and 0/10 on Aider Polyglot Python. GGUF solved GSM8K item 0
and missed item 5, the reverse of MLX. Its quantization differs, it produced
7,415 tokens and its total completion wall time with process startup was
279.88 s. The GGUF internal counter and process RSS have different scopes
from MLX synchronized elapsed time and allocator memory. No cross-engine
speedup ratio can be inferred.

Decode medians cover responses longer than 32 tokens (28 MLX, 33 GGUF).
Time after the first token summed to 87.97 s on 5.2 versus 90.76 s on
5.1. Time through first token increased from 26.45 to 29.62 s. Totals
exclude load, verification, pressure sampling, transport and grading.

System swap was sampled once per second from before verification through
grading. Starting conditions differed. Two additional runs each in order
5.1, 5.2, 5.2, 5.1 showed no sampled swap growth in **either** version.
No repeatable reduction in swap is established. Those process-isolated
checks used zero-based packet positions 0, 9, 18, 22, 30, 42 and 64.
All 779 tokens matched. Generation took 13.48, 12.72, 12.71 and 13.43 s.
Model loading took 4.66, 5.18, 5.02 and 4.54 s. Peak load allocation was
19,498,262,664 bytes in every repeat. The model still occupies most of
the MLX working set. Avoid concurrent large model loads.

## Longer coding diagnostic

A separate run kept the same ten Polyglot prompts and tests, with the
output cap raised to 1,024 tokens. The unpacked Axiom control took
112.27 s versus 103.89 s packed (7.5% less elapsed time). Median decode
rates were 71.35 and 77.63 tokens/s. All 7,455 tokens matched. Five
answers reached the cap versus eight at 384. Both scored **0/10**.
For example, the completed transpose implementation removed required
spaces. A larger output allowance alone did not fix correctness.

## Runtime decisions

Only interactive local chat, chat model switches, the shared daemon and
the Axiom comparison arm opt into the [packed path](../src/axiom/runtime/moe.py).
It requires the exact managed 35B revision, MLX and MLX-LM versions above
and M1 Max GPU. Other models, training, CPU and native controls keep the
original backend. No new weight files are created.

The loader pairs existing quantized gate and up rows one layer at a time.
Routed experts keep MLX-LM's sorting and inverse permutation. Shared experts
use the combined projection only for single-token inputs. During larger
prefills MLX evaluates every fourth layer to bound transient allocations.
No low-memory or thermal guard changes. More frequent synchronization
penalized short requests. Packing the shared prefill projection and
changing prefill to 32 or 64 tokens changed token sequences. Fetching
embedding rows from disk reduced resident weights but slowed generation.
These alternatives were rejected. MLX-LM 0.32.2 checks can_trim_prompt_cache before speculative
decoding. Qwen3.5 uses ArraysCache for recurrent layers, which returns
false for this capability. No speculative draft model was loaded.

The optional Metal test compares every vocabulary score byte-for-byte on
the final prompt token and a follow-up token using the same cache at each
of 13 lengths from 1 through 512, including both sides of the routing and
synchronization boundaries. This check passed for the tested runtime.

## Reproduction

Use the models, data preparation and pinned GGUF binaries in the
[5.1 setup](RUNTIME51.md). Use an existing managed installation if present.
Run sequentially. Keep raw reports private. The unpacked option runs the
original projection path as a local control. The published 5.1 timing
above was measured on the original checkout before editing the runtime.

```sh
umask 077
out=$(mktemp -d local/bench52.XXXXXX)
py=local/qwen-env/bin/python
"$py" -IB evals/open_public.py axiom --unpacked --expanded > "$out/base.json"
"$py" -IB evals/open_public.py native --expanded > "$out/native.json"
"$py" -IB evals/open_public.py llama --expanded --bin-dir "$BIN_DIR" --gguf "$GGUF" > "$out/llama.json"
"$py" -IB evals/open_public.py axiom --expanded > "$out/current.json"
"$py" -IB evals/open_compare.py --require-packed "$out/base.json" "$out/base.json" "$out/current.json" "$out/native.json" "$out/llama.json"
AXIOM_TEST_MOE_GPU=1 "$py" -Bm unittest test_runtime52
```

For system measurements, stream `sysctl -n vm.swapusage` once per second
during each command into a sibling file with the same stem and extension
`.swap`. The comparison tool reports changes in the system total. It exits
nonzero on any MLX output mismatch. GGUF is graded separately.

Run the supplemental diagnostic separately from the main comparison.

```sh
"$py" -IB evals/open_public.py axiom --unpacked --long-code > "$out/code51.json"
"$py" -IB evals/open_public.py axiom --long-code > "$out/code52.json"
"$py" -IB evals/open_compare.py --require-packed "$out/code51.json" "$out/code51.json" "$out/code52.json"
```
