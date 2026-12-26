# Results of the Nano curriculum pilot

**Keep the installed models.** Neither pilot solved any of the 40 new
tasks. The new material reduced next-token prediction loss but did not
improve unaided execution or instruction following. It also cost earlier
correct answers. The [predefined criteria](PLAN.md) block expansion.
There is no new release or decoder change.

## Public comparison

| Public sample | Nano 2.0 | Nano 2.1 | Raw Qwen3.5-4B (4-bit) |
|---|---:|---:|---:|
| Four suites | 17/57 | 17/57 | 40/57 |
| Additional Python | 2/16 | 2/16 | 13/16 |
| Original seven suites | 29/70 | 29/70 | 38/70 |

These are the [same verified local public samples](../nano21/RESULTS.md)
for the two latest installed Nano versions and raw Qwen3.5-4B. They
cover a subset of each benchmark. Integrated
Nano includes earlier checkpoints and readers. We recounted the saved
comparison and kept the unassisted training experiment separate.

| Raw generator on the same public samples | Original 2.1 | Repeat control | New material |
|---|---:|---:|---:|
| Four suites | 0/57 | 0/57 | 0/57 |
| Additional Python | 0/16 | 0/16 | 0/16 |
| Original seven suites | 0/70 | 0/70 | 0/70 |

## Independent transfer

The [new evaluation](../../evals/unseen22.py) uses 20 pairs with
one requirement changed in each pair. Both answers must pass for
a pair to count. Raw Qwen uses its own chat template with thinking
disabled. Greedy first answers use a 2,048-token context and up to
384 output tokens. No retries or tuning followed evaluation.

| Model | Instruction | Python execution | Tasks | Complete pairs |
|---|---:|---:|---:|---:|
| Integrated Nano 2.1 | 0/20 | 0/20 | 0/40 | 0/20 |
| Raw Nano 2.1 | 0/20 | 0/20 | 0/40 | 0/20 |
| Repeat control | 0/20 | 0/20 | 0/40 | 0/20 |
| New material | 0/20 | 0/20 | 0/40 | 0/20 |
| Raw Qwen3.5-4B (4-bit) | 14/20 | 15/20 | 29/40 | 11/20 |

These are [frozen pilot results](../../evals/nano22_results.json).
The new 40 tasks differ from the 40 introduced for 2.1. Twenty pairs
provide a small test, and the ties at zero cannot distinguish the
models' broader ability.

## What changed during training

The [matched runs](fits.json) used 155,648 answer and stop targets
each on the M1 Max. The new training material includes ten instruction
families and twelve Python families. Its programs are longer and use
more explicit control flow. Replacing old material also changed the
number of examples, the number of updates and prior exposure.
See [data quality and limitations](README.md).

| Development measure | Raw 2.1 | Repeat control | New material |
|---|---:|---:|---:|
| Instruction loss per target | 6.099 | 6.249 | 2.368 |
| Python loss per target | 3.527 | 3.521 | 1.448 |
| Exact first instruction responses | 0/120 | 0/120 | 0/120 |
| First responses passing ten Python checks | 0/120 | 0/120 | 0/120 |
| One parseable Python function | 61/120 | 55/120 | 28/120 |
| One function with the requested name | 0/120 | 0/120 | 0/120 |

[Prediction loss](../../evals/nano22_retention.json) supplies the correct
preceding tokens. The first-answer evaluation requires the model to
produce those tokens unaided. Exact instruction grading can reject
valid paraphrases. Inspecting the first new-arm example in each of the
ten development families also showed omitted or invented facts,
repeated phrases and code appearing in prose.

A [post-hoc syntax check](../../evals/nano22_syntax.py) parsed the
frozen development answers without running them. Of the 28 complete
function definitions from the new run, 11 contained loops and none
reproduced the requested parameter list. Only three of its 120 coding
answers reached the output limit. A longer output limit alone cannot
explain the errors. Name mismatches fail the interface requirement, so
these data do not identify how many bodies might work if callers were
changed.

## Earlier skills

| Earlier set | Raw 2.1 | Repeat control | New material | New gains / losses vs 2.1 |
|---|---:|---:|---:|---:|
| Familiar prompts | 787/1,792 | 791/1,792 | 789/1,792 | 50 / 48 |
| Earlier development | 271/384 | 279/384 | 273/384 | 12 / 10 |
| 1.9 transfer | 8/48 | 8/48 | 8/48 | 1 / 1 |
| 2.0 transfer | 1/60 | 2/60 | 0/60 | 0 / 1 |
| 2.1 transfer | 0/40 | 0/40 | 0/40 | 0 / 0 |

The first two rows use exact predictions through the stop token with
the reference prefix. The remaining rows use saved first answers and
the original execution and instruction graders. Raw 2.1 was rerun on
the first two sets and reproduced the reference counts. Higher totals
concealed 48 and 10 previously correct answers lost on those sets.
The repeat control also lost 36 familiar and four earlier development
answers. The installed 2.1 runtime never loaded either trial checkpoint.

## Evidence and next step

The [baseline hashes](../../evals/nano22_controls.json) predate training.
We froze [first responses and grader inputs](../../evals/nano22_first.json)
before checking [664 Python submissions](../../evals/nano22_sandbox.json).
They comprise 360 development responses, 100 independent responses and
204 responses on previous public and transfer tests. Earlier 2.1 answers
and grades were verified and reused. Use `PYTHONPATH=src local/qwen-env/bin/python -B -m evals.nano22_syntax`
to recount the syntax diagnostic with the local records.

The next useful test is to separate copying from implementation. On new
development examples, compare unconstrained generation with a
prompt-derived function declaration while keeping the same total output
budget. Measure body execution, exact names, and old losses independently.
For writing, test whether the model preserves named entities and key
facts before adding more long responses. Keep this evaluation packet
out of that work.
