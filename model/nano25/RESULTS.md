# Axiom Nano 2.5 results

**Keep the retained model and installed CLI unchanged.** The integrated
preview solved two more reading questions than the primary 2.4 trial.
It solved no complete reading pair and lost 11 earlier successes.
Both language updates lost skills. Neither path met the
[original criteria](PLAN.md). The [direct reader](README.md#explicit-extraction)
is available for experiments with short passages.

## Matched public samples

| Public sample | Nano 2.4 | Nano 2.5 | Raw Qwen3.5-4B |
|---|---:|---:|---:|
| Compact RepoQA | 22/25 | 22/25 | 25/25 |
| IFEval | 0/26 | 0/26 | 22/26 |
| BFCL | 12/20 | 12/20 | 13/20 |
| GSM8K | 1/26 | 1/26 | 3/26 |
| HumanEval+ | 6/18 | 6/18 | 13/18 |
| MBPP+ | 7/18 | 7/18 | 15/18 |
| Polyglot | 0/10 | 0/10 | 0/10 |
| **Total** | **48/143 (33.6%)** | **48/143 (33.6%)** | **91/143 (63.6%)** |

Both Nano columns use integrated previews. The public comparison uses
the [same local samples as 2.4](../nano24/RESULTS.md). It cannot estimate
full-suite performance. We reverified historical responses and verdicts,
reusing unchanged decisions. The new reader changed four public answers
without changing any verdict. Models used their native prompts, greedy
first answers, a 2,048-token context and up to 384 output tokens. Raw
Qwen used 4-bit weights and thinking disabled. Qwen was a control only.

The standalone generators for 2.4 and 2.5 both scored **1/143**, on
the same HumanEval+ item. We graded the 46 new standalone code answers
in isolation. The underlying retained generator scored 0/143.

## First test on independently authored requests

| Assessment | Nano 2.4 | Nano 2.5 | Raw Qwen3.5-4B |
|---|---:|---:|---:|
| Reading | 6/40 | 8/40 | 39/40 |
| Complete reading pairs | 0/20 | 0/20 | 19/20 |
| Instructions | 0/20 | 0/20 | 12/20 |
| Python execution | 0/20 | 0/20 | 20/20 |
| Broad tasks combined | 0/40 | 0/40 | 32/40 |
| Complete broad pairs | 0/20 | 0/20 | 14/20 |

Two related requests must both pass for a pair to count. The new
[questions](../../evals/unseen25.py) differ from the tests used to
report 2.4. Compare models within this table. We froze the
[controls](../../evals/nano25_controls.json) before fitting and
[all candidate answers](../../evals/nano25_first.json) before grading.
The test included 120 isolated Python submissions across six arms.
The integrated 2.5 path inherited all 40 broad responses.

The 2.4 column uses the prior experiment's primary preview.
The separate 2.4 preservation policy used as the 2.5 starting point
scored 7/40 on reading with zero complete pairs. The new reader added
one correct answer to that path. The two-answer change from primary
2.4 provides little evidence of generalization.

## What the language updates learned

The [matched fits](fits.json) each used 6,908 checked examples, two
epochs, 432 updates and 139,418 supervised answer tokens. Both used
a penalty for drifting from the retained generator on rehearsal.
See [data quality, method and limitations](README.md#data-and-training).

| Generator | Trainable parameters | Update loop | Development exact | Token loss |
|---|---:|---:|---:|---:|
| Retained through 2.3 | 0 | n/a | 6/60 | 4.439 |
| Rank-16 adapter | 350,208 | 125.6 s | 5/60 | 3.442 |
| Full update | 65,389,057 | 186.6 s | 8/60 | 3.417 |

Times are single runs on one M1 Max, excluding selection and saving.
We checked five weight fractions per method. All ten lost at least
one earlier development success. Under the preregistered selection
rule, the full update tied for most exact answers and had the lowest
loss. It lost seven successes on 640 earlier development checks. The
12.5% adapter tied at eight exact answers and lost one, with higher
loss. The selection rule gave no preference to fewer losses once every
variant had failed the zero-loss requirement. We retained the selected
full update for measurement only.

| Earlier raw checks | Correct / 2,176 | Gained | Lost |
|---|---:|---:|---:|
| Retained generator | 1,058 | 0 | 0 |
| 2.4 update | 1,061 | 88 | 85 |
| 2.5 adapter | 1,069 | 30 | 19 |
| 2.5 full update | 1,057 | 53 | 54 |

Development and raw retention require correct predictions for all
answer tokens including the end marker, given the preceding reference
tokens. The [raw checks](../../evals/nano25_raw.json) reproduced the
exact IDs of earlier successes. The smaller update lost fewer of them.
The data and optimization also changed from 2.4, so this comparison
cannot isolate the effect of the penalty.

On the new first-answer tests, the selected standalone generator
scored 0/40 for reading and 0/40 for broad tasks, matching the retained
base. Raw 2.4 scored 3/40 and 1/40 respectively. The adapter was
evaluated on development and retention only.

## Retention and routing

The integrated 2.5 reader changed 106 of 5,869 decisions relative
to the 2.4 preservation policy. It gained nine successes, lost eleven
and left no unresolved grades. Six losses came from earlier retention
checks and five from previous development tasks. The
[original report](../../evals/nano25_results.json) identifies each one.
No credit for the 23 historical gains of the starting policy was added
to the 2.5 gains.

After the first run, a [coverage audit](../../evals/nano25_coverage.json)
found that the reader proposed 33 answers on the 40 reading questions.
Twenty were correct and six pairs were complete. Only two replacements
made it through the guards. Seventeen possible improvements and two
changes that would have lost correct answers were blocked. This is an
exploratory diagnostic from exposed examples. No routing rule changed.

## Separate extraction check

The [follow-up plan](READER_CHECK.md) evaluated the same reader
directly on 20 new passages and 40 literal questions. This measures
a specialist. It cannot demonstrate a stronger generator. Two
abstentions counted as failures.

| Follow-up | Nano 2.4 | Nano 2.5 | Direct reader | Raw Qwen3.5-4B |
|---|---:|---:|---:|---:|
| Original prompts, exact matches | 7/40 | 8/40 | 12/40 | 0/40 |
| Explicit answer format, exact matches | 7/40 | 9/40 | 12/40 | 37/40 |
| Explicit answer format, complete pairs | 0/20 | 0/20 | 1/20 | 17/20 |

The [original check](../../evals/nano25_check.json) required exact
strings without asking for that format. Qwen included the reference
substring in 38 answers, often alongside explanations. Substring
presence alone does not establish correctness. Keep that first row
for the audit only. The [repeat](../../evals/nano25_format.json)
appended the same exact-answer instruction to every prompt without
changing the passages, references, models or grader. It is a repeat
on exposed questions. Direct extraction gained six answers and lost
three against integrated 2.5. One extra complete pair is weak evidence.

On macOS 27.0.1 arm64 with Python 3.11.17, a source-blind reviewer
changed a scarf color in two prompts. Both the integrated and raw
previews missed both answers. Direct extraction answered both correctly.
A separate source-blind check of the direct command tracked two different
folder owners but returned an owner's name when asked for an absent
creation date. Do not rely on it to recognize missing information.

## Verification and next step

The original evaluator wrote the report and then rejected its own
serialized list of lost case IDs because it compared lists with Python
tuples. The [recount](../../evals/nano25_recount.py) verified the
original loss pairs, every other report field and the pinned evidence.
The [decision](../../evals/nano25_decision.json) remains negative
for both paths. No predictions, labels or grades were replaced.

For the next experiment, keep direct extraction opt-in. Test a learned
choice between the retained answer, a source phrase and abstention on
independent examples containing hard distractors and missing facts.
Keep zero lost successes as a hard stop for replacing the base. Compare
a smaller update only if it clears that check before fresh evaluation.
