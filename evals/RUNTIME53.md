# Axiom 5.3 on Qwen3.5-35B-A3B

5.3 preserved all 6,919 generated tokens and all individual grades versus
5.2 and native MLX. Peak MLX allocation fell by 10.4 MiB versus 5.2.
The 0.28 second difference across 70 requests is too small to establish
a speedup. System swap grew more on the 5.3 run.

## Public comparison

These are [adapted public subsets](RUNTIME51.md), ten cases per suite.
The [5.2 protocol](RUNTIME52.md) and packet digest were unchanged.
Runs used a 32 GiB M1 Max on macOS 27.0.1, MLX 0.33.0, MLX-LM 0.32.2,
Transformers 5.27.1, greedy decoding, thinking off, 2,048 tokens of context,
384 output tokens and matching prompt IDs. All MLX steps were 128 tokens.

| Runtime | Passed | Median decode tok/s | Generation s | Peak MLX GiB | System swap start → peak MiB | Median device GPU |
|---|---:|---:|---:|---:|---:|---:|
| 5.2 | 52/70 | 77.26 | 120.41 | 18.447 | 5,991 → 7,040 | 97% |
| 5.3 | 52/70 | 77.79 | 120.13 | 18.437 | 6,670 → 11,020 | 96% |
| Native MLX | 52/70 | 69.99 | 131.47 | 18.480 | 5,701 → 10,334 | 94% |
| llama.cpp b13368 Q4_K_M | 52/70 | 60.65 | 156.07 internal | n/a | 4,989 → 4,989 | 43% |

Each MLX arm scored 10/10 on HumanEval+, MBPP+, RepoQA and BFCL,
7/10 on IFEval, 5/10 on GSM8K and 0/10 on Aider Polyglot Python.
The completed GGUF run matched these suite totals.
GGUF gained GSM8K item 0 and lost item 5. Its 7,415 tokens took
330.00 seconds including completion process startup. Its quantization
and timing scope differ from MLX. Two preliminary GGUF attempts stopped
under pressure after 28 and 22 cases. Neither contributed scores.
The final run paused twice for high system load (20 seconds outside
completion timing). The harness now allows up to 18 ten-second pauses
across the packet, rechecking the runtime and planner after each.
Critical pressure still stops generation immediately.

Decode medians cover outputs above 32 tokens (28 MLX and 33 GGUF).
Summed time to first token was 29.43 s for 5.2, 29.17 s for 5.3 and
31.50 s for native. The 5.3 run took 400 additional synchronization
points out of 868 total and allocated 310 short and 560 medium pages
across layers after warmup. Public requests start cold with respect to
prefix reuse. This packet does not establish long-context or multi-turn
performance. These are single runs with different starting system loads.
The 35B Metal test also checked byte-for-byte logit parity at 13
prompt lengths from 1 to 512 and after a fixed follow-up token.

## What adapts

The [runtime](../src/axiom/runtime/moe.py) keeps the [5.2](RUNTIME52.md)
packed expert path and its exact model, package and M1 Max GPU checks.
Other hardware and models retain their previous behavior. The default chat
model stays 4B. Restart existing sessions and the daemon after upgrading.

* The ten full-attention layers start with 64 or 128 token slots when
  possible. They return to 256-token pages above 128 tokens. A partial
  page grows from its live end, keeping positions and precision intact.
  This saves 75% or 50% of first-page capacity only. The 30 recurrent
  layers and model weights remain unchanged.
* The existing planner sets the context and prefill limits. In the low
  profile direct chat now clears and bypasses its extra reusable prefix
  for this model, as the daemon already does. Follow-ups may reprocess
  more tokens. This adds no truncation and preserves the response budget.
  Automatic profiles retain the 4,096, 8,192 and 16,384 token ceilings.
* For prompt blocks of at least 96 tokens, MLX synchronizes every
  fourth layer. At the intervening two-layer boundaries, it checks
  active allocations against 75% of the recommended working set.
  If less than or equal to 512 MiB remains before that threshold,
  or telemetry is unavailable, it waits there too. This is a heuristic
  reserve for transient allocations. Chunk sizes and one-token decode
  arithmetic stay unchanged. MLX active memory excludes other apps.
  System pressure and thermal guards still apply.

An earlier experiment allowed up to eight layers in flight on 96–128
token chunks. Its 260 asynchronous dispatches preserved every output
but increased peak MLX memory by 90.2 MiB over 5.2. Summed time to
first token moved only from 29.43 to 29.37 seconds. We discarded it.

No Neural Engine path was enabled. There is no verified Core ML equivalent
of this packed model in the local setup. A second representation would
need to demonstrate lower total memory, including copied state, and
matching quality before adoption.

## Reproduction

Use the [5.2 setup](RUNTIME52.md) and the same local model files, environment
and verified packet for all runs. Run the baseline on main at
`ad70ccd7ded42aca79a51cc0753d4e13198e4245` before the upgrade, using the
5.3 sampler saved separately as `$SAMPLER`. Run each arm alone from the
repository root. Keep the private output directory across the upgrade.

```sh
umask 077
out=$(mktemp -d local/bench53.XXXXXX)
sh "$SAMPLER" "$out/v52" axiom
# After upgrading
sh evals/runtime_sample.sh "$out/native" native
sh evals/runtime_sample.sh "$out/llama" llama --bin-dir "$BIN_DIR" --gguf "$GGUF"
sh evals/runtime_sample.sh "$out/v53" axiom
local/qwen-env/bin/python -IB evals/open_compare.py --require-adaptive "$out/v52.json" "$out/v52.json" "$out/v53.json" "$out/native.json" "$out/llama.json"
AXIOM_TEST_MOE_GPU=1 local/qwen-env/bin/python -Bm unittest test_runtime52 test_runtime53
```

The comparison checks prompt token hashes, packet, grading sources, MLX
prefill sizes, generated token hashes, text, stop reasons and individual
grades. The adaptive check requires observed page and synchronization
counters after warmup. One-second samples cover each entire process including load and
grading. GPU readings include all device users. Swap is system-wide.
