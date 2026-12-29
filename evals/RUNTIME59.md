# Axiom 5.9 on Apple Silicon

The [5.8 snapshot and runtime pins](RUNTIME58.md) still apply. The saved
model, ordinary MLX backend and agent permissions are unchanged. Metal 4
and smaller expert buffers run within the adaptive backend. Context
reranking and speculative generation require separate opt-ins.

## Run locally

From the repository root, follow the [Metal prerequisites](RUNTIME55.md),
rebuild the extension and restart any open chat and daemon processes.
Old binaries lack the split projection entry point.

```sh
sh build_metal.sh
AXIOM_EXPERT_RESIDENCY=adaptive ./axiom chat --model qwen35-35b-a3b
```

For semantic hints, build the small native helper with the macOS SDK.
It uses the locally available English [NLEmbedding](https://developer.apple.com/documentation/naturallanguage/nlembedding)
sentence model, revision 1. There is no download step.

```sh
sh build_semantic.sh
AXIOM_CONTEXT=semantic ./axiom agent ./project 'Review checkout totals'
```

For the two Core ML experiments, use macOS 15+ with the
[isolated coremltools 9.0 build dependencies](RUNTIME56.md#neural-engine-qualification). The builder
fits the readout and compiles both models locally. No converter is loaded
in the inference process. Move an existing `local/ane59` directory aside
before rebuilding. The context option also needs the embedding
helper. Launch each example separately.

```sh
sh build_ane.sh
AXIOM_CONTEXT=ane ./axiom agent ./project 'Review checkout totals'
AXIOM_EXPERT_RESIDENCY=adaptive AXIOM_SPECULATION=ane ./axiom chat --model qwen35-35b-a3b
```

For shared inference, set the chat environment on the daemon before launch.
Remove the context and speculation variables to return to lexical hints
and ordinary generation. The older `AXIOM_SPECULATION=lookup` option
remains separate. Set `AXIOM_METAL4=0` before launch to use the MLX
compiler. Remove the residency variable to disable the custom backend.

## Scheduling and memory

* **GPU.** On the pinned M1 Max path, the extension checks the OS and
  Metal 4 GPU family and uses [MTL4Compiler](https://developer.apple.com/documentation/metal/mtl4compiler)
  for both expert kernels. If unsupported, disabled or unable to build
  either pipeline, both use MLX compilation. MLX still owns command
  submission and synchronization. No extra command queue or weight replica.
* **Resident weights.** Coalescing gate, up and down gives each resident
  expert layer contiguous views of the same packed weights, scales and
  biases. This releases CPU-filled down-projection buffers during loading.
  The 4-bit data and computation order are preserved.
* **Mapped weights.** Wide adaptive prompt blocks finish gate/up before
  gathering down. The maximum full-bank staging tensor shrinks from 432
  to 288 MiB, followed by a 144 MiB tensor. Small direct projections keep
  their original shape. Large prompt blocks can compact distinct rows when
  the existing pressure policy or the measured budget calls for it.
* **CPU and allocator.** The existing utility setup thread and interactive
  priority hints stay in place. macOS assigns cores. Both checkpoint
  prefill and generation limit idle MLX buffers to 64 MiB under pressure
  or with ANE drafts requested, otherwise 128 MiB. A smaller caller limit
  wins. The previous setting is restored on completion, error and cancellation.
  This limits cached buffers, not all active allocations.
* **Neural Engine.** Both scorers require the public [Core ML compute plan](https://developer.apple.com/documentation/coreml/mlcomputeplan)
  to prefer the Neural Engine for every layer under CPU + Neural Engine.
  macOS controls execution. The plan does not establish measured hardware
  utilization. Missing assets, CPU preference, invalid outputs, excess
  scorer footprint or timeout restore ordinary behavior.

### Context selection

The agent uses English sentence vectors to break ties among up to 32
partial lexical matches, retaining at most six path hints. Exact paths,
symbols, callers and linked evidence keep priority. A request with no
lexical match stays lexical. Only bounded task terms and names go to
the local embedding helper. The helper returns 512-dimensional vectors, which Python normalizes. The CPU option computes cosine
similarity directly. The Core ML option computes the per-candidate
products and grouped reductions in a fixed shape. Python sorts the
scores stably. Scores close enough to round differently may change order.

The planner checks pressure before each helper and before loading weights.
Helpers exit before loading the agent model. There is no vector database,
cache of project content or extra resident language model. Overlong,
truncated or more expensive prompts use the original hints. The comparison
uses rendered characters, bytes and actual chat-template token counts.
Reranking can affect answers, so it stays optional.

### Verified drafting

The small scorer ranks **existing continuations within the request**.
It cannot originate arbitrary vocabulary tokens. It receives four signals
per candidate, covering matching suffix length, recency, support count
and support share. A fixed random feature transform and ridge readout
are fitted using [reproducible local examples](draft_features.py), including
frequency priors for ambiguous triples. There is no public evaluation data
or training of Qwen. The scorer receives no text, token IDs or KV tensors.

Only healthy, interactive turns with a prefill step above 128 and at most
2,048 combined tokens are eligible. With drafting requested, eight layers
stay mapped to reserve space even on a healthy seven-layer schedule.
An explicit cache, custom sampler, incompatible state or missing headroom
keeps generation on MLX. Each proposal requires at least 192 MiB spare
against the smaller of the MLX limit and the matched 5.8 peak. The hybrid
cache fork is limited to 128 MiB. A scorer reporting over 48 MiB is rejected.

For each ambiguity, a single proposed token runs on an isolated cache
branch while MLX-LM resolves Qwen's next token. The target ID after logits
processing must match to commit. A mismatch drains the branch and runs
the verified token. Two consecutive misses or 16 attempts end drafting.
The worker closes on failure, cancellation or completion. Even a hit
requires a target forward. This is an experiment, with no throughput
benefit assumed.

## Reproduce the checks

Use the [pinned public inputs](RUNTIME52.md) and the same machine, model
and power mode. Run one process at a time, using a fresh private output
directory. Start with the 5.8 runtime at `0125ef3` and its own compiled
extension. Use the 5.9 [measurement harness](open_public.py) on both
versions to capture process peaks. The original 5.8 report lacks these
fields. Retain the private results when upgrading.

```sh
umask 077
out=$(mktemp -d local/bench59.XXXXXX)
py=local/qwen-env/bin/python
AXIOM_EXPERT_RESIDENCY=adaptive caffeinate -i sh evals/runtime_sample.sh "$out/v58" axiom
# After upgrading the runtime, rebuilding and restarting
AXIOM_EXPERT_RESIDENCY=adaptive caffeinate -i sh evals/runtime_sample.sh "$out/v59" axiom
"$py" -IB evals/open_compare.py --require-59-memory "$out/v58.json" "$out/v59.json"
AXIOM_EXPERT_RESIDENCY=adaptive AXIOM_TEST_MOE_GPU=1 AXIOM_TEST_CACHE_GPU=1 AXIOM_TEST_AGENT_GPU=1 ./verify.sh
# Separate diagnostic after building the optional helpers
AXIOM_EXPERT_RESIDENCY=adaptive AXIOM_SPECULATION=ane "$py" -IB evals/ane_check.py
```

The comparator checks the 5.8 source identity, matched inputs, per-case
outputs, complete wide-block coverage and six memory readings. It refuses
a candidate compared against itself. Record swap samples separately.
The isolated scorer diagnostic uses synthetic prompts even if the live
scheduler would skip drafting. It prints whether each turn would qualify.
It does not modify the admission rules or the saved configuration.

## Local measurements on M1 Max

One fresh run per version on a 32 GiB M1 Max, macOS 27.0.1, MLX 0.33.0,
MLX-LM 0.32.2 and Transformers 5.27.1. Qwen3.5-35B-A3B-4bit revision
`1e20fd8d42056f870933bf98ca6211024744f7ec` used 128-token prefill and
a 384-token cap, thinking off. Each of the [70 public cases](RUNTIME51.md)
started a fresh session. Routing, reranking and drafts were off.
The 5.8 run added lifetime memory counters. The 5.9 harness also records
the compiler and optional module hashes.

| Runtime | Passed | Median decode tok/s | First token p50 / p95 ms | Total generation s | Peak MLX GiB |
|---|---:|---:|---:|---:|---:|
| 5.8 fresh reference | 52/70 | 86.76 | 273 / 1,476 | 118.30 | 15.235 |
| **5.9 adaptive** | **52/70** | **91.37** | **239 / 1,575** | **110.28** | **15.148** |
| Native MLX, prior control | 52/70 | 72.78 | 241 / — | 122.59 | 18.480 |
| llama.cpp b13368, prior control | 52/70 | 63.82 | — | 144.04 internal | — |

All MLX runs match all 6,919 generated tokens, text, finish reasons and
individual grades. The [prior controls](RUNTIME57.md) use the same packet.
llama.cpp uses Q4_K_M and different timing. It exchanges one GSM8K pass
for another. Medians use replies longer than 32 tokens, 28 for MLX and
33 for llama.cpp. Public scores remain 10/10 each on HumanEval+, MBPP+,
RepoQA and BFCL, 7/10 IFEval, 5/10 GSM8K and 0/10 Polyglot.

First tokens arrived earlier on 62 of 70 cases. The 95th percentile was
99 ms slower. Generation time fell 6.8% on this pair. The earlier
[5.8 measurement](RUNTIME58.md) was 89.58 tok/s and 110.92 s. Timing
varies with system load. This comparison measures the combined changes
and cannot isolate a Metal 4 speedup.

| Memory reading | 5.8 GiB | 5.9 GiB |
|---|---:|---:|
| Peak physical footprint, including loading | 17.289 | 15.602 |
| Peak process RSS | 2.972 | 1.275 |
| Peak MLX during loading | 14.785 | 14.785 |
| MLX active after loading | 14.785 | 14.785 |
| File-backed expert mappings | 3.376 | 3.376 |
| Peak MLX across loading and generation | 15.235 | 15.148 |

These accounting domains overlap. Do not add them. The comparison uses
Darwin lifetime maximum physical footprint and maximum resident set
size alongside MLX allocator counters. System-wide swap grew by 721.5 MiB
during the 5.8 sample starting at 4,287.56 MiB. During 5.9 it started
at 6,420.12 MiB, never rose above that reading and ended at 6,332.12 MiB.
The differing initial conditions prevent attributing system swap to Axiom.

The extension selected Metal 4 and MSL 4.0 with MLX submission. All
360 wide mapped calls used split staging. The initial split-only build
reduced MLX peak but increased RSS by 1.08 GiB. Coalescing removed that
regression. Evaluating the packed weight before scales and biases also
eliminated a 5 MiB loading transient. The observations cover this workload,
machine and backend. Other contexts, models and helper modes need their
own measurements.

## Separate helper checks

The 952 KiB local Core ML build includes the executable and both compiled
models. A synthetic 33-input embedding batch took 88 ms and reached
38.69 MiB helper RSS, with the helper gone before the main model loaded.
On an eight-file shopping example, the currency file moved to first place.
The real Qwen template produced 353 tokens in both orders. The maximum
absolute cosine error against CPU reference values for eight candidates
was 0.000268. This is a functionality check. It does not establish a
retrieval-quality gain on user projects.

The first small draft network had a CPU-preferred plan. Both final
scorers showed Neural Engine preference on all planned layers. An early
1,620-row fit missed the intended majority in an ambiguous synthetic
control. The final fit includes 3,180 candidate rows with the
additional frequency prior. The forced controls exercise both cache
outcomes and compare all following unforced tokens with ordinary Qwen.
The initial unforced probe had zero hits on four proposals across three
prompts. Neither forced outcomes nor the development controls estimate
a real acceptance rate.

Four additional prompts were authored independently after the scorer
was frozen. Qwen accepted 3 of 10 proposals across these prompts,
including follow-up tokens. Shipping had 0/2, the direction change 1/2,
code 0/2 and colors 2/4. On those four short requests, the median was
about 0.26 s without drafting and 0.79 s with drafting. This includes
starting a local helper per request. The high-swap policy correctly
declined live drafting. We invoked the verifier directly for the diagnostic.

All nine diagnostic pairs, including controls, matched Qwen token IDs,
text and finish reasons. The draft helper peaked at 5.74 MiB of physical
footprint measured at scoring time. This transient overhead fits inside
the reserved budget but is extra work relative to an identical short
request without the worker. The helper tests are separate from the public
memory comparison. Leave drafting off for routine use.

The local verification run completed 806 passing tests with 12 skips
and five passing execution fixtures. Both compiler paths passed the
separate eight-test Metal check. There is no release or deployment step.
