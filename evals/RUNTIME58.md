# Axiom 5.8 on Apple Silicon

## Run it

The saved chat model and the standard MLX backend stay unchanged.
For Qwen3.5-35B-A3B on M1 Max, follow the [local build prerequisites](RUNTIME55.md),
rebuild the optional extension and restart any open sessions.

```sh
sh build_metal.sh
AXIOM_EXPERT_RESIDENCY=adaptive ./axiom chat --model qwen35-35b-a3b
```

Use the same environment on the daemon process for shared inference.
To try verified prompt lookup, set `AXIOM_SPECULATION=lookup` alongside
`AXIOM_EXPERT_RESIDENCY=adaptive`. Remove the first variable to disable
lookup. Remove both and restart to return to the resident backend.
This path uses the [5.7 snapshot, host and MLX pins](RUNTIME57.md).

### Automatic model selection

```sh
./axiom chat --adaptive-route
```

This mode is local chat only. It can change response quality. It selects
among installed, verified Qwen3.5 4-bit chat models and prints the selected
model, device and reason. There are no model downloads. Set
`AXIOM_EXPERT_RESIDENCY=adaptive` as well to use the optional 35B kernels on
supported hardware. The ordinary `--route` policy remains available separately.

* Short prompts target 4B. Structured, coding and tool prompts normally
  target 9B. Complex reasoning cues and inputs of at least 4,096 characters
  target 35B. The classifier uses local text heuristics.
* MLX Metal availability determines the default device. An explicit
  `--device` takes precedence. CPU, incomplete readings, eco mode and
  resource warnings cap new selections at 4B. The GPU tier permits 9B from
  16 GiB and 35B from 32 GiB before the normal capacity check. Critical
  readings stop generation. Two healthy selection samples are required
  to recover after pressure.
* An allowed larger resident model can keep the session. When switching,
  the runtime clears the checkpoint and unloads the old weights before loading
  the new model. It verifies the selected snapshot and checks admission after
  acquiring the model slot. A failed verification stops the request.
  Continuations and tool feedback stay with their originating model.
* Use `/model KEY` to stop routing in the current session. The command-line
  options `--model`, `--route` and `--use-daemon` are incompatible with
  `--adaptive-route`. Model selection never changes tool permissions.

## Prompt processing and memory

On the adaptive 35B backend, a sorted block of 128–512 tokens already
selects the MLX matrix kernel even with 256 experts. On constrained,
non-interactive turns [the mapped projection](../src/axiom/runtime/metal_rows.py)
reads the sorted route IDs, stages only the distinct expert rows and remaps indices in order.
The dependent read for the next layer bounds staging. Only route IDs go
through Python. Blocks of 8–127 tokens still use direct Metal projections.
Other matrix blocks retain the full dimension and mask absent experts.
Stable historical swap alone permits the faster full-bank schedule.
The planned row counter is a scheduling diagnostic. Lazy evaluation
can skip work, so it cannot measure physical bandwidth.

After the optional extension loads, the planner reads live
[Foundation ProcessInfo](https://developer.apple.com/documentation/foundation/processinfo)
thermal and low-power state, `kern.memorystatus_level` and `vm.swapusage`
in process. Missing or invalid readings fall back to the existing macOS
commands. No background service, privileged access or power settings are
required. The previous thresholds for using low context and stopping
generation remain in force.

### Session and long-context reuse

[PromptCache](../axiom_cache.py) keeps one in-memory checkpoint and a
separate working branch. The hybrid recurrent state cannot be rewound.
On a suffix edit the runtime recomputes the prefix from the start and
saves the shared whole-chunk boundary for the next request. A growing
conversation can advance that boundary. The decoder retains the complete
admitted input and repetition window. The usual chat context and history
compaction rules still apply before generation.

The saved prefix is capped at 16,384 tokens with headroom and 8,192
under the tighter mapping policy, always within the active session ceiling.
Low-profile turns skip adaptive checkpointing. Model, tokenizer, thinking,
chunking or session changes invalidate reuse. The daemon requires the
previous reply's random token. Cancelled or cleared turns cannot publish a
stale prefix. Counters are session-local and contain no prompt data.

### Verified speculative decoding

[Prompt lookup](../src/axiom/runtime/speculation.py) proposes up to two
tokens from an earlier matching three-token sequence. Each candidate runs
on a separate hybrid state snapshot with single-token arithmetic. The
pinned MLX-LM loop still samples every token after logits processors.
Only an exact token match commits the corresponding state. A miss discards
its descendants and two consecutive misses disable drafts for the request.
This approach can add work on unpredictable text.

Lookup is opt-in and requires the healthy seven-layer scheduling policy,
a prefill ceiling above 128 and at most 2,048 combined input and output
tokens. Existing prompt caches, non-greedy samplers, quantized KV and
unsupported inputs use ordinary generation. The profiler reports proposed,
accepted, rejected and discarded counts separately. Lookup does not
require a second model.

### Neural Engine qualification

The [Core ML probe](ane_router.py) compares a real layer-32 router on
synthetic hidden states at three widths. The gate requires a preferred
Neural Engine convolution, identical scores and top-eight expert sets,
and a faster round trip including conversion. The preference in Core ML's
compute plan does not prove actual device utilization. This experiment
does not install a runtime dependency or replace the live router.

## M1 Max measurements

The final 5.8 measurement used a 32 GiB M1 Max, macOS 27.0.1, MLX 0.33.0,
MLX-LM 0.32.2 and Transformers 5.27.1. We reused the two [5.7 runs and
controls](RUNTIME57.md) on the same Mac. All arms used the same 70 prompts
from [seven public subsets](RUNTIME51.md), 10,061 input tokens, a 384-token
answer cap and thinking off. The MLX runs used 128-token prefill steps.
Routing and speculative lookup were off. Each item started a fresh session.

| Engine | Passed | Median decode tok/s | Median first token ms | Summed first tokens s | Generation s | Peak MLX GiB |
|---|---:|---:|---:|---:|---:|---:|
| Axiom 5.7 | 52/70 | 91.64 | 384 | 37.03 | 112.07 | 15.391 |
| Axiom 5.7 repeat | 52/70 | 91.71 | 276 | 35.83 | 110.92 | 15.391 |
| 5.8 always-compact pilot | 52/70 | 85.17 | 268 | 38.66 | 121.07 | 15.235 |
| **Axiom 5.8** | **52/70** | **89.58** | **245** | **33.61** | **110.92** | **15.377** |
| Native MLX | 52/70 | 72.78 | 241 | 28.02 | 122.59 | 18.480 |
| llama.cpp b13368 Q4_K_M | 52/70 | 63.82 | — | — | 144.04 internal | — |

The MLX reports matched all 6,919 output tokens, text, finish reasons and
individual grades. The rate median covers 28 answers longer than 32 tokens.
llama.cpp used different weights and timing, generated 7,415 tokens and
swapped one GSM8K success for another. Its rate covers 33 answers.
Generation includes first tokens and excludes admission, loading and grading.

**Final result.** First tokens arrived sooner on 56 of 70 prompts
compared with the first 5.7 run, including 33 of 42 short answers.
Summed first-token time fell 9.3% against that run and 6.2% against the
repeat. The 23 prompts above 128 tokens still took 23.81 seconds to first
token versus 23.06 in the first 5.7 run. Native MLX led on first tokens
in 64 cases. Axiom finished 50 cases sooner than native MLX.

The final policy recovered most of the always-compact pilot's speed loss.
Decode remained 2.3% below the first 5.7 run and generation time effectively
tied the 5.7 repeat. The 245 ms median met the 250 ms first-token aim.
The 100 tokens/s and 105-second generation goals remain open. The 52
passing cases took 48.55 seconds. These results establish parity only on
this packet. They do not measure energy or sustained thermal behavior.

* The final run chose compact staging for 248 of 360 eligible mapped-layer
  calls and planned 29,821 fewer staged rows. Median post-request physical
  footprint was 15.35 GiB, peak RSS 4.22 GiB and peak MLX 15.377 GiB. The
  additional 3.376 GiB of file-backed mappings are outside the MLX counter.
  These measures overlap. The 133-second system trace began with 5,639 MiB
  of swap and saw no growth above its starting value. Median sampled system
  GPU utilization was 98%.
* Total time across the 70 already-loaded requests was 110.93 seconds
  including planning. Median and p95 times from request to first nonempty
  text were 245 and 1,340 ms. Median planning time was 0.067 ms. The
  5.7 reports did not time admission.

**Staging experiment.** On eight public prompts spanning 171–479 tokens,
we alternated the order of compact and full-bank scheduling in one loaded
process, after warming both modes. Both produced identical token hashes
with an eight-token cap. GPU-only staging was faster on all eight,
taking 7.57 seconds to first token in total versus 8.70 seconds with
compaction. Compact staging saved a median 187 MiB of peak MLX memory.
This informed the pressure-aware choice in the final build.

**Earlier pilots.** Before the scheduler made compaction conditional, all
360 eligible selections used it. Peak MLX fell about 160 MiB compared with
5.7. Total first-token time grew, especially on the 23 longer prompts
(27.77 seconds). With native power readings and command probes for memory,
70 requests took 184.73 seconds including 64.98 seconds of planning. With
native memory reads they took 121.08 seconds including 0.007 seconds of
planning. Five paired readings matched the system tools. The runs were
sequential, so heat and background load could also affect the differences.

## Feature qualification

* A live local adaptive chat selected the installed 4B model on GPU under
  high existing swap and answered a short instruction correctly. The
  9B and 35B route choices have policy and simulated chat coverage.
  No quality gain from switching models is established.
* A repeated alphabet completion accepted 20 of 20 proposed tokens in
  the isolated 35B pilot with identical greedy output. This is a favorable
  case. It does not establish sustained speculative speedup.
* The final context probe recovered the identifier twice at each of
  493, 2,031 and 4,071 prompt tokens with identical replies. High existing
  swap selected the low profile. It prevented saved-state reuse and skipped
  the 8,192 and 16,384 windows. The [CPU replay tests](../test_cache58.py)
  verified those boundaries and reused 1,024 tokens on each of the last
  two of four 1,800-token prompts with changing suffixes. Warm 35B latency
  and long-window hardware recall remain unqualified.
* Core ML preferred CPU at widths 1 and 128. At width 1,024 it preferred
  the Neural Engine. Only 935 of 1,024 expert sets matched. Median
  CPU_AND_NE round trip was 4.81 ms against 0.81 ms on MLX. All widths
  failed qualification. Live routing remains on MLX.

## Local verification

The full verification run on the M1 Max passed 775 tests with 12 skips,
plus five execution fixtures. The first attempt stopped at a critical
memory guard during the 35B parity test. The test now copies only the final
logits under comparison and releases idle allocator buffers between cases.
The same guard remained in effect on the successful rerun.

The [model test](../test_runtime52.py) checks shape, type and exact bytes
at 13 prompt lengths and two subsequent tokens. It also compares isolated
accepted and rejected drafts with the stock sampler. The [projection
test](../test_runtime58.py) checks compact and full gate/up and down bytes
at 128, 129, 256 and 512 tokens. CPU tests cover cancellation, early EOS,
session ownership, pressure fallback, route changes and stale checkpoints.

## Reproduce locally

Use the [5.7 controls and packet](RUNTIME57.md) from commit `e04b9b2`.
Keep private reports with their sibling `.swap` files. Run one arm at a
time. For the following commands, `V57`, `NATIVE` and `LLAMA` point to
those JSON reports. Use the [5.6 instructions](RUNTIME56.md) to prepare
the optional Core ML probe in an isolated directory.

```sh
umask 077
out=$(mktemp -d local/bench58.XXXXXX)
py=local/qwen-env/bin/python
sh build_metal.sh
AXIOM_EXPERT_RESIDENCY=adaptive caffeinate -i sh evals/runtime_sample.sh "$out/v58" axiom
"$py" -IB evals/open_compare.py "$V57" "$out/v58.json" "$NATIVE" "$LLAMA"
AXIOM_EXPERT_RESIDENCY=adaptive caffeinate -i "$py" -IB evals/context_probe.py
AXIOM_EXPERT_RESIDENCY=adaptive caffeinate -i "$py" -IB evals/ane_router.py
AXIOM_EXPERT_RESIDENCY=adaptive AXIOM_TEST_MOE_GPU=1 AXIOM_TEST_AGENT_GPU=1 AXIOM_TEST_CACHE_GPU=1 caffeinate -i ./verify.sh
```

For separate lookup evidence on eligible hardware, repeat the public arm
with `AXIOM_SPECULATION=lookup` and a fresh stem. Check the proposal
counts before attributing any change to speculation. The [comparison
tool](open_compare.py) rejects prompt, grader, MLX chunk or MLX output
mismatches. It reports first sampled token, planning time, first nonempty
text, request completion and post-request physical footprint separately
when available. Percentiles use the median and nearest-rank p95. Public
requests use fresh sessions. The [context probe](context_probe.py) checks a
different workload with one repeated synthetic retrieval question per
admitted window and stops on output divergence. A replay with zero reused
tokens is a second cold run.
