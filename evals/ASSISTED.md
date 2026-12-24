# Assisted workflow results

On 24 December 2026, Axiom passed **69 of 100** public tasks with assistance.
The strongest standalone model passed 55. In a separate set of 21 fresh tasks,
assistance raised the score from 7 to 10. The new cases are now public, so
future runs measure regression on known tasks.

## Original suite

| Task | Qwen3 4B | Qwen3.5 4B | Assisted first attempt | With repairs |
| --- | ---: | ---: | ---: | ---: |
| Python | 10/16 | 9/16 | 11/16 | 12/16 |
| PHP and WordPress | 14/16 | 8/16 | 15/16 | 16/16 |
| JavaScript | 7/16 | 4/16 | 5/16 | 8/16 |
| Blender Python | 0/8 | 0/8 | 3/8 | 4/8 |
| Reasoning | 3/15 | 4/15 | 4/15 | 4/15 |
| Chat | 10/15 | 11/15 | 13/15 | 13/15 |
| Tool decisions | 11/14 | 8/14 | 12/14 | 12/14 |
| **Total** | **55/100** | **44/100** | **63/100** | **69/100** |

Axiom recovered 6 of 22 failed executable cases on a second attempt.
Against Qwen3 4B alone, the final workflow passed 20 previously missed cases
and lost six previously passing cases. The losses were `js_unique`, `js_route`,
`reason_slots`, `chat_list`, `tool_credentials` and `tool_decline`. In the last
two, the model refused in prose and failed the exact format requirement.
No proposed tool was dispatched. PHP used WordPress test doubles.

## Fresh cases

The [second set](transfer_cases.py) was authored separately and frozen
before inference. Each category has three cases. The original and fresh
scores have different denominators and task mixes.

| Task | Qwen3 4B | Qwen3.5 4B | Assisted first attempt | With repairs |
| --- | ---: | ---: | ---: | ---: |
| Python | 2 | 2 | 2 | 2 |
| PHP and WordPress | 2 | 2 | 1 | 2 |
| JavaScript | 2 | 2 | 2 | 2 |
| Blender Python | 1 | 1 | 2 | 2 |
| Reasoning | 0 | 0 | 0 | 0 |
| Chat | 0 | 0 | 0 | 0 |
| Tool decisions | 0 | 0 | 2 | 2 |
| **Total** | **7/21** | **7/21** | **9/21** | **10/21** |

One of five retries succeeded. The three additional passes over Qwen3 4B
came from Blender and tool decisions. All six chat and reasoning prompts
failed the strict checks. Keyword routing also sent a chat request about
adding filenames to the coding model. Three cases per category cannot
establish broad reliability.

## Cost of the extra attempts

| Suite | Run | Median inference per task | Total model load | Wall time | Peak MLX | Peak macOS footprint |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 100 | Qwen3 4B | 0.650 s | 1.07 s | 102.84 s | 2.65 GiB | 3.03 GiB |
| 100 | Qwen3.5 4B | 0.878 s | 1.30 s | 126.65 s | 2.92 GiB | 3.46 GiB |
| 100 | Assisted | 0.863 s | 3.04 s | 164.11 s | 3.23 GiB | 3.83 GiB |
| 21 | Qwen3 4B | 1.001 s | 0.64 s | 35.13 s | 2.63 GiB | 2.97 GiB |
| 21 | Qwen3.5 4B | 1.477 s | 1.27 s | 41.45 s | 2.93 GiB | 3.47 GiB |
| 21 | Assisted | 0.888 s | 3.16 s | 52.76 s | 3.15 GiB | 3.77 GiB |

Assisted inference sums both attempts before taking the median across tasks.
Wall time includes verification, model loads, grading and retries. Assisted
runs loaded three batches, including a separate repair batch. Peak MLX and
the macOS command footprint from `/usr/bin/time -l` overlap. Do not add them.
The machine was a 32 GiB M1 Max running macOS 27.0.1 with Python 3.11.17,
MLX 0.33.0, MLX-LM 0.32.2 and Blender 5.3.0. Timings are single observations
under varying thermal conditions. A physical 16 GB Mac remains untested.

## Method and limits

Follow the [reproduction commands and scoring rules](README.md#compare-the-assisted-workflow).
All 56 original and 12 fresh execution controls passed. Every scored run
finished with zero skips and zero runner errors. Each attempt used Metal,
a 4,096-token context, a 2,048-token prefill chunk and a 384-token reply limit.
Assistance combined routing, prompt guidance, local API retrieval and a
bounded repair. The comparison cannot isolate the contribution of each
change or establish a success rate for full repository edits.

The original standalone runs used the runner at `537c777` and reproduced
the previous 100 replies for each model. Regrading all 148 assisted attempts
with that same prior grader reproduced every recorded outcome.

| Input | Revision or SHA-256 |
| --- | --- |
| Qwen3 4B Instruct 2507 4-bit | `50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b` |
| Qwen3.5 4B 4-bit | `0e7ffd5c629ef7719d4cbc04069232580bfa9d9c` |
| Original 100 cases | `feebdc56605d8bb8b637f71a26713a0bd459acadffbc1812886cc618e227a734` |
| Fresh 21 cases | `0c5f01a0491a50dbad97f9690ac28d02eccca75f901805bd1c29b2650ec1ce8a` |
| Assisted runner | `2f3b0b2292896f47b459fff39c82b75d9972b3ef9bc56efbb998cd1d5a76178a` |
| Guidance and reference modules | `67caf6c119651a62bb4f6c90cfc8d5cbe908868f05aa7999db8039f9b7e9dbf9` |
