# Axiom Nano 2.1 results

**Keep Nano 2.1 experimental.** It reduced generator memory and sped up
decoding on the M1 Max. The integrated version handled more reworded
Python requests and solved two additional older coding tasks. It matched
2.0 on the public samples and on the independent 40-task evaluation.
The standalone generator lost earlier successes. The
[decision criteria](PLAN.md) therefore rule out scaling this recipe.
Keep 1.9 as the earlier reference and 2.0 available for direct comparison.

## Public comparison

| Public sample | Nano 2.0 | Nano 2.1 | Raw Qwen3.5-4B (4-bit) |
|---|---:|---:|---:|
| Four suites | 17/57 | 17/57 | 40/57 |
| Additional Python | 2/16 | 2/16 | 13/16 |
| Original seven suites | 29/70 | 29/70 | 38/70 |

These [matched local public samples](../../evals/nano21_results.json)
are known regression tasks. The two Nano versions include readers and
earlier models. Raw Qwen3.5-4B uses its own chat format, thinking
disabled, and the pinned 4-bit weights. All use the same task text,
greedy first responses, 2,048 context tokens and a maximum of 384 output
tokens. We reverified the saved 2.0 and Qwen records. These samples do
not estimate full benchmark scores.

| Public suite | Nano 2.0 | Nano 2.1 | Raw Qwen3.5-4B (4-bit) |
|---|---:|---:|---:|
| Four suites, Compact RepoQA | 12/15 | 12/15 | 15/15 |
| Four suites, IFEval | 0/16 | 0/16 | 16/16 |
| Four suites, BFCL | 4/10 | 4/10 | 7/10 |
| Four suites, GSM8K | 1/16 | 1/16 | 2/16 |
| Additional HumanEval+ | 1/8 | 1/8 | 7/8 |
| Additional MBPP+ | 1/8 | 1/8 | 6/8 |
| Original HumanEval+ | 5/10 | 5/10 | 6/10 |
| Original MBPP+ | 6/10 | 6/10 | 9/10 |
| Original Polyglot | 0/10 | 0/10 | 0/10 |
| Original Compact RepoQA | 10/10 | 10/10 | 10/10 |
| Original IFEval | 0/10 | 0/10 | 6/10 |
| Original BFCL | 8/10 | 8/10 | 6/10 |
| Original GSM8K | 0/10 | 0/10 | 1/10 |

The integrated decoder deferred **all 143 public questions** to 2.0.
Both independent Nano generators scored 0/143. The new reader never
activated on these public tasks. Better performance on a known Python
wording pattern did not extend to these requests.

## Unseen instruction and execution tests

The [new packet](../../evals/unseen21.py) was reserved before fitting.
The [2.0 and Qwen responses](../../evals/nano21_controls.json) were
collected before the 2.1 fit. Each pair changes a requirement. Both
responses must pass to earn a complete pair.

| Independent task | Nano 2.0 | Nano 2.1 | Raw Qwen3.5-4B (4-bit) |
|---|---:|---:|---:|
| Instructions | 1/20 | 1/20 | 8/20 |
| Python execution | 0/20 | 0/20 | 19/20 |
| Total | 1/40 | 1/40 | 27/40 |
| Complete pairs | 0/20 | 0/20 | 11/20 |

Of the 40 requests, 36 went to 2.0 and four received a signature
followed by one generated body. All four returned function definitions.
None passed the Python grader. The single success was unchanged. Neither raw Nano generator
solved a new task. There are only 20 independent pairs. The comparison
shows no transfer gain on this set.

A separate source-blind CLI check on the Mac found that 2.1 failed
three everyday requests. It repeated irrelevant words for a named
reminder with a deadline, reversed a list instead of cleaning each tag,
and returned one word to a client communication question. 2.0 also
failed all three. For the list request 2.1 kept the specified function
name while 2.0 changed it. Both bodies were incorrect. These prompts
are now known. They are outside the tables.

## Preservation of earlier skills

| Previous integrated tests | Count | Gains | Lost successes |
|---|---:|---:|---:|
| Public samples | 143 | 0 | 0 |
| 1.9 transfer tasks (24 pairs) | 48 | 2 | 0 |
| 2.0 transfer tasks (30 pairs) | 60 | 0 | 0 |
| Other reading and historical | 2,200 | 0 | 0 |
| Familiar | 1,792 | 0 | 0 |
| Total | 4,243 | 2 | 0 |

The two gains were execution-verified Python answers on the 48 earlier
tasks (10 to 12 passes, still one complete pair). On the 60 previous
2.0 tasks both versions scored zero. Only 22 of the 4,243 earlier
requests used a changed path. The rest used the same 2.0 decoder.
Zero measured losses relies on fallback. The raw generator separately
lost four earlier successes across the 143 public and 108 prior transfer
cases, including one Python solution.

The [worker](../../evals/nano21_worker.py) received only IDs and prompts.
For historical cases with unchanged paths, we reused prior outcomes.
Changed paths were compared directly. [First-answer hashes](../../evals/nano21_first.json)
and a [separate routing replay](../../evals/nano21_routes.json) on all
4,283 prompts were committed before [isolated grading](../../evals/nano21_sandbox.json)
of 264 Python submissions. The two loader precisions produced identical
raw completions and token counts on all 291 public and transfer prompts.
Only the routing decision was replayed for unchanged historical cases.

## Development and retention of the standalone generator

The [language diagnostic](../../evals/nano21_language.json) compares
installed 2.0, a repeat of the 2.0 recipe, and the revised fit at the
same fixed endpoint. Both fits start from 1.9. They predict equal numbers
of tokens, with different inputs, batch shapes and optimizer step counts.
The control took 692 + 1,067 updates (398 s) and the revised fit took
1,983 + 938 (784 s). These are timed training loops. Matching targets
did not match compute. The repeated 2.0 prose checkpoint matched the
original digest. The final checkpoint differed, so the rerun cannot
replace installed 2.0 as a baseline.

| Raw generator diagnostic | Installed 2.0 | Control | Revised 2.1 |
|---|---:|---:|---:|
| Prose loss, 42,967 targets (lower is better) | 4.991 | 4.993 | 5.118 |
| Familiar exact | 810/1,792 | 824/1,792 | 787/1,792 |
| Earlier development exact | 281/384 | 280/384 | 271/384 |
| Instruction exact | 0/128 | 0/128 | 6/128 |
| Tool decision exact | 0/64 | 0/64 | 13/64 |
| Python exact | 0/128 | 0/128 | 0/128 |
| Arithmetic exact | 0/64 | 0/64 | 0/64 |

Exact rows require every predicted token including the stop token to
match the reference with the correct preceding tokens supplied. On
the first 16 greedy answers per new development group, raw 2.1 matched
two instructions and two tool decisions, one complete pair in each.
It solved no arithmetic or execution-checked Python tasks. Both raw
baselines scored zero on all four subsets. The integrated path kept
the previous decoder on all 64 and scored zero. Exact wording can reject
other useful answers.

| Raw 2.1 compared with | Familiar gains / losses | Earlier development gains / losses |
|---|---:|---:|
| Installed 2.0 | 105 / 128 | 18 / 28 |
| Repeated control | 99 / 136 | 20 / 29 |

These losses alone block scaling. Integrated 2.1 deferred all 384 earlier
development prompts to 2.0. Retention on that set comes from fallback.

## Repeating the known wording failure

The [matched review diagnostic](../../evals/nano21_rephrase.json) takes
29 program prompts from the 2.0 development split and replaces the
opening “Define” with “I need a Python implementation of”. Task bodies
and names stay fixed. Each first response has a 160-token limit.
The [check](../../evals/nano21_rephrase.py) requires both versions of
each prompt to be in the reserved review list.

| Exact reference matches | Original | Reworded | Both |
|---|---:|---:|---:|
| Integrated 2.0 | 29/29 | 0/29 | 0/29 |
| Integrated 2.1 | 29/29 | 21/29 | 21/29 |
| Raw 2.0 | 28/29 | 5/29 | 5/29 |
| Raw 2.1 | 1/29 | 3/29 | 1/29 |

The integrated path assembled 30 programs, supplied a signature for 14
and deferred 14 to 2.0. The raw generator lost 27 original successes.
These familiar tasks informed the design. Exact text agreement here
provides no independent evidence of correctness on new programs.

## Apple Silicon measurements

[MLX 0.33.0 on a 32 GiB M1 Max](../../evals/nano21_speed.json) used
the same final weights with two loaders. The original stores FP32
matrices and casts them during the forward pass. The compact loader
stores those matrices as FP16. Generator parameter storage fell from
261,556,228 to 130,811,908 bytes (249.4 to 124.8 MiB). This excludes
the previous models, cache, activations and allocator overhead.

| Input tokens | First token, original / compact (ms) | Decode, original / compact (tokens/s) | 32 steps, original / compact (ms) | Total speedup |
|---:|---:|---:|---:|---:|
| 64 | 8.44 / 6.76 | 290 / 434 | 115.67 / 79.63 | 1.45× |
| 512 | 17.43 / 17.47 | 313 / 465 | 116.71 / 84.77 | 1.38× |
| 1,500 | 34.05 / 32.72 | 305 / 445 | 135.35 / 103.23 | 1.31× |

These are medians of eight alternating pairs per size after one warm-up
pair. The compact generator finished sooner in all 24 pairs. The first
token alone was slightly slower at 512. Inputs are synthetic token IDs.
Each run takes 32 greedy steps including any stop ID, with all IDs equal
across loaders. Decode rates exclude the first token. CPU export
verification overlapped part of the timing session.

The frozen **2.0 dependency load** inside the integrated path took
0.97 s with scoped verification versus 6.51 s originally. These medians
use two fresh loads each in a warm process, alternating in reverse order
on the second pair. File cache was left intact. Both loaders materialized
the bridge head. The measured tensor hash count fell from 61 to 10,
two checks per dependency, and total bytes hashed from 12.94 to 1.68 GB.
This measures one part of startup. Full CLI latency, peak memory,
battery life and sustained training speed were outside this comparison.

## Next decision

Keep the earlier installations. Do not promote these weights or increase
the budget. First test whether a more varied instruction and program
corpus improves standalone execution on unseen operation combinations
and preserves earlier exact successes. Separate name copying, semantic
accuracy and runnable code. Use new authors and independent prompts for
the next decision. Treat every set reported here as previously seen.
