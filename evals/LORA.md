# Axiom LoRA pilot, 24 December 2026

**Keep the base models as the defaults.** Three local adapters tied the
untuned workflow at 20/60 on newly written tasks after repair. They solved
five fewer on the first attempt and needed six more retries. The original
100-task suite lost two final passes, and the 21-task transfer suite was
unchanged. These results measure a labelled benchmark with known domains.
Axiom's chat, code and agent commands still use their existing models.

## New 60-case comparison

| Domain | Cases | Base first | LoRA first | Base final | LoRA final | Final gains / losses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Reasoning | 20 | 2 | 3 | 2 | 3 | 1 / 0 |
| JavaScript | 20 | 13 | 7 | 14 | 13 | 0 / 1 |
| Blender Python | 20 | 3 | 3 | 4 | 4 | 3 / 3 |
| **Total** | **60** | **18** | **13** | **20** | **20** | **4 / 4** |

First-attempt accuracy fell from 30.0% to 21.7%. The base workflow
recovered 2 of 24 eligible failures. The tuned workflow recovered 7 of
30, including six JavaScript cases. Both finished at 33.3%. No cases
were skipped and there were no runner errors in any of the six matched runs.

The only extra reasoning pass was the shortest-route task. That single
change offers little evidence of a general reasoning improvement. The tuned
JavaScript model lost six first-attempt passes and gained none. For example,
its median function returned a slice instead of a number. Blender had equal
totals but different successes. It gained conditional shading, mesh taper
and metadata, and lost world positioning, Euler rotation and curve creation.

### How much did similar exercises matter?

| Selection from the same 60 cases | Base first | LoRA first | Base final | LoRA final |
| --- | ---: | ---: | ---: | ---: |
| Exclude 13 close training matches | 16/47 | 11/47 | 17/47 | 16/47 |
| Also exclude 13 related tasks | 12/34 | 8/34 | 13/34 | 12/34 |

These are sensitivity checks on the original results. The 47-case selection
excludes the CSV's `close` rows. The 34-case selection also excludes
`related` rows, such as adapting a rectangular transpose to ragged arrays.
Neither selection shows a gain. Their domain mix differs from the full set.

## Previously published suites

| Suite | Base first | LoRA first | Base final | LoRA final | Change in final passes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original 100 | 66 | 69 | 73 | 71 | −2 |
| Transfer 21 | 9 | 9 | 10 | 10 | 0 |

On the original suite, JavaScript improved from 6 to 8 first-attempt passes
and Blender from 3 to 4. Reasoning stayed at 4. Repairs recovered 7 of 20
eligible failures for the base and 2 of 17 for LoRA. The final JavaScript
score fell from 11 to 9. The tuned workflow gained `js_ordinal` and lost
`js_toggle`, `js_query` and `js_selection`. Final results on every other
original task and all 21 transfer tasks were unchanged. The untuned repair
model sees the first implementation and diagnostic, so different first
answers can lead to different recoveries.

The ordinary automatic workflow again scored [69/100 and 10/21](ASSISTED.md)
with 2,048-token prefill. The 128-token control used the same first-attempt
models and prompt lengths on those suites. Twelve first replies in the
original suite differed and four more tasks passed after repairs. Comparing
71 to 69 would conflate these run differences with tuning. An initial
60-case control also switched prefill size under load. It was set aside
and rerun with 128 tokens throughout.

## What changed in training

| Domain | Training / validation examples | Optimizer steps | Trainable parameters | Validation loss before → after | Peak MLX | Peak macOS footprint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Reasoning | 160 / 16 | 80 | 262,144 | 1.219 → 1.203 | 2.92 GiB | 3.44 GiB |
| JavaScript | 64 / 8 | 64 | 1,400,832 | 1.113 → 0.277 | 3.59 GiB | 4.38 GiB |
| Blender | 64 / 8 | 64 | 1,400,832 | 1.094 → 0.209 | 4.36 GiB | 5.22 GiB |

Each [training run](../tuning/README.md) used a fixed final checkpoint.
The base weights stayed frozen. Reloading all three adapters from disk
reproduced the recorded validation losses to within 0.000001. All 52
initially zero LoRA B matrices had finite, nonzero updates. Lower validation
loss means better prediction of the example answers, including repeated
code formatting. It does not guarantee more correct programs or decisions.

The memory columns measure training. MLX allocations and the process
footprint from `/usr/bin/time -l` overlap. They should not be added.
This was a 32 GB M1 Max running macOS 27.0.1, Python 3.11.17, MLX 0.33.0,
MLX-LM 0.32.2, Node 16.15.1, PHP 8.5.11 and Blender 5.3.0. A physical 16 GB Mac
remains untested.

## How the comparison was run

The [new cases](independent_cases.py) and the training examples were
written independently and frozen before optimization. No normalized prompt
appeared in both supervised data and evaluation. Some tasks still share
algorithms and API operations. The [case-level scores](lora-pilot.csv) mark
the two similarity groups identified by a reviewer who saw no model outputs.
For example, computing a median and removing a parent while preserving a
world transform were covered by training. The groups are judgement calls.
Pretraining exposure is unknown. The published cases are now regression
tests for future work.

Both arms used the same labelled first-attempt base models, assisted
instructions, local references, greedy decoding, thinking disabled,
1.08 repetition penalty, 4,096-token context, 128-token prefill and
384-token reply limit. One reasoning prompt would otherwise route to
the coding model. Only the tuned arm loads an adapter on the first
attempt in its own domain. Both arms retain the same untuned Qwen3.5 4B
repair model and one retry for eligible executable failures.

The [runner](workflows.py) checks exact answers and executes code with
Axiom's required sandbox. All 108 handwritten executable controls passed
across the three suites. All 40 negative controls for the new suite failed
as intended. The [reasoning tests](../test_independent_cases.py) derive
the 20 new expected answers separately. Assertions check specific examples
and scene properties. Passing one fixture cannot establish correctness
across all possible inputs or visual quality.

Follow the [comparison commands](README.md#compare-the-lora-adapters).
In the CSV, first and final columns use 1 for pass and 0 for fail.
Retried columns indicate whether a second attempt ran. The adapter column
describes the tuned arm. No generated answers or adapter weights are in Git.

## Run identifiers

| Input | Revision or SHA-256 |
| --- | --- |
| Qwen3.5 4B 4-bit | `0e7ffd5c629ef7719d4cbc04069232580bfa9d9c` |
| Qwen3 4B Instruct 2507 4-bit | `50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b` |
| Reasoning adapter | `fa9b5745d023d333512ad1d9196c68066f1ce8991861503b0228c8e0e62c00de` |
| JavaScript adapter | `0d1a6b4f91f1a67e5cc3e960cb24583ca3e8f0150f9b69c894fa05b59353d0a4` |
| Blender adapter | `f51efae68ae12fa9437090f7c3635207a832bd37b826353cb382f56e1859cba3` |
| New 60 cases | `69cc04b8890b5e0b36ff369fb009a053a24750b98ab9e6bdfa30c9c70905c99b` |
| Original 100 cases | `feebdc56605d8bb8b637f71a26713a0bd459acadffbc1812886cc618e227a734` |
| Transfer 21 cases | `0c5f01a0491a50dbad97f9690ac28d02eccca75f901805bd1c29b2650ec1ce8a` |
| Benchmark runner | `f470e6777ee6413c460c6feadd03333f8f3cdb6b577629eb4e7672db9a620053` |
| Guidance and reference modules | `67caf6c119651a62bb4f6c90cfc8d5cbe908868f05aa7999db8039f9b7e9dbf9` |
