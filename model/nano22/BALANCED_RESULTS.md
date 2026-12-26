# Axiom Nano 2.2 experiment

**Keep the 2.1 installation.** The new curriculum improved performance
on a controlled Python task family. It did not improve public or fresh
results. The trained language model lost earlier correct responses.
The [predefined criteria](BALANCED.md) and [recounted decision](../../evals/nano22b_decision.json)
rule out promotion. The local research preview keeps the trained Python
clause mapping and uses the entire unchanged 2.1 generator instead.

## Matched public samples

| Public sample | Nano 2.1 | Nano 2.2 | Raw Qwen3.5-4B (4-bit) |
|---|---:|---:|---:|
| Four suites | 17/57 | 17/57 | 40/57 |
| Additional Python | 2/16 | 2/16 | 13/16 |
| Original seven suites | 29/70 | 29/70 | 38/70 |
| Total | 48/143 | 48/143 | 91/143 |

Both Nano columns use the integrated decoder. These are samples of the
public suites. The 2.2 trial inherited the fallback path for all 143
questions. Its policies could not improve these scores. The raw 2.1,
raw 2.2 and repeat generators each answered **0/143** correctly. The
comparison [reuses verified 2.1 and Qwen public records](../nano21/RESULTS.md).
All models use greedy first answers, 2,048 context tokens and at most
384 generated tokens with their own prompt formats.

## New independent evaluation

A separate author reserved [20 pairs](../../evals/unseen22b.py) with one
requirement changed per pair. The 2.1 and raw Qwen first responses were
[pinned before training](../../evals/nano22b_controls.json). Qwen used its
4-bit snapshot with thinking disabled. The earlier pilot's 40 prompts
are a separate regression set.

| Model | Instructions | Python execution | Total | Both answers correct |
|---|---:|---:|---:|---:|
| Integrated 2.1 | 0/20 | 0/20 | 0/40 | 0/20 |
| Integrated 2.2 trial | 0/20 | 0/20 | 0/40 | 0/20 |
| Raw 2.1 | 1/20 | 0/20 | 1/40 | 0/20 |
| Repeat control | 1/20 | 0/20 | 1/40 | 0/20 |
| Raw 2.2 | 1/20 | 0/20 | 1/40 | 0/20 |
| Raw Qwen3.5-4B | 9/20 | 12/20 | 21/40 | 7/20 |

All 40 integrated requests took the inherited fallback. The raw models
solved the same single instruction. We [froze responses](../../evals/nano22b_first.json)
before collecting [1,086 coding verdicts](../../evals/nano22b_sandbox.json)
with the existing isolated graders. First-answer workers received only
IDs and prompts. The [full report](../../evals/nano22b_results.json)
includes the individual suite totals, routes and changes in correctness.

## Development and retention

| Development measure | Integrated 2.1 | Integrated 2.2 trial | Raw 2.1 | Raw 2.2 | Repeat |
|---|---:|---:|---:|---:|---:|
| Exact instruction answer | 0/120 | 0/120 | 0/120 | 0/120 | 0/120 |
| Exact Python signature | 71/120 | 118/120 | 16/120 | 20/120 | 18/120 |
| Function passing all ten checks | 21/120 | 118/120 | 4/120 | 6/120 | 3/120 |
| Both functions in pair pass | 9/60 | 59/60 | 2/60 | 2/60 | 1/60 |

The new development set holds out Python identifiers, parameter tuples
and normalized bodies from the new program curriculum. It shares the
training vocabulary and style of operation clauses. **All 118 integrated
successes used the learned clause mapping.** The other two requests
deferred to the older decoder. The standalone 2.2 fit gained four
solutions and lost two relative to raw 2.1 on this set. Instruction
grading requires exact text and can reject valid alternatives.

Compared with raw 2.1, the new generator lost 54 familiar, seven older
development and three instruction successes. It gained 34 familiar,
six older development, one tool and four original or rephrased Python
successes. The [main retention check](../../evals/nano22b_retention.json)
and [additional 2.1 checks](../../evals/nano22b_prior.json) count gains
and losses separately. Familiar and development exact scores require
the reference token at every step through EOS given the correct prefix.
The 29 original and 29 revised Python requests use greedy generation
with the previous 160-token limit.

The integrated trial dropped from 12 to 11 successes on 48 earlier
transfer tasks. It retained all other earlier measured successes. The
3,992 historical decisions in the routing replay had no header routes.
The comparison verifies unchanged behavior on inherited paths without
assuming those paths were correct.

## Separate preview that preserves 2.1

After the trial failed, we removed its entire language-model update from
the default **research preview**. We kept only the fitted mapping,
applied at the existing 2.1 header decision. There is no routing by
benchmark ID, prompt list or answer key. No further fitting occurred.

This [additional check](../../evals/nano22b_preserved.json) reused the
frozen grades. It verified 5,058 inherited decisions across earlier
sets and checked another 611 entries by route. It regenerated all 148
header responses. The 118 learned responses matched the trial and the
other 30 matched 2.1, including stop status and token count. Each group
matched one complete previously scored arm. It preserved the 12/48
transfer result and all 97 new Python development gains with **zero
measured prior losses**. The counts describe checks across sets and
need not represent unique prompts. This is a post-fit diagnostic on
known examples. Independent confirmation is still outstanding.

A separate reviewer tried the local command without inspecting the
source. The retained preview missed all four requests by inspection.
It lost the reminder facts, removed internal spaces from a name, omitted
a squaring operation and omitted a doubling operation. The latter two
used the inherited fallback. A separate pair adapted from training
correctly switched the comparison from greater-than-or-equal to
less-than-or-equal. These examples show why the development gain does
not establish everyday reliability.

The next useful experiment is to measure whether a request was understood
completely before choosing a specialist. Use new wording and independently
authored tasks, preserve prior successes and keep the trial sealed.

## What changed before training

Both 65,389,057-parameter fits started from the same verified 2.1 generator
on the M1 Max. Each used **155,648 supervised targets**. The repeat
control took 76.22 seconds and the balanced fit took 81.71 seconds in
the training loops. The [fit record](balanced_fits.json) identifies the
checkpoints, data, engine and schedule.

The earlier pilot averaged small and large batches independently. This
changed task weighting and the number of AdamW updates. The
[new schedule](balance.py) takes exactly 128 optimizer steps in each
run. Each step averages 576 Python, 256 instruction and 384 rehearsal
targets, including the stop tokens. Gradient clipping happens once after
accumulation. A split answer keeps its full context on each pass and
each supervised position counts once. An MLX test on a small network
compared the resulting gradient update against the joint loss.

| Selected material | Repeat control | Balanced fit |
|---|---:|---:|
| Instructions | 1,040 | 1,436 |
| Python functions | 1,548 | 1,310 |
| Earlier-skill rehearsal | 6,132 | 6,132 |
| Python functions accepted by the unchanged validator | 1,548 | 1,310 |
| Distinct normalized Python bodies | 769 | 839 |

The [data builder](balanced_data.py) screened 5,960 protected strings,
including previous development prompts, and excluded overlapping
examples in pairs. The balanced mix has 13 instruction families and
12 Python families. [Instruction checks](balanced_instructions.py)
reconstruct facts and required outputs from each prompt. The
[program generator](balanced_programs.py) checks independent oracles,
contrast behavior and whether each operation changes an observed result.
All 4,320 new candidates, 120 development functions and 1,548 repeat
references passed ten isolated checks each. These are locally authored,
template-generated lessons. Automated checks and sample review cannot
establish general linguistic quality. Qwen supplied no labels or weights.

The [integrated decoder](balanced_runtime.py) preserves 2.1 routing.
For an existing Python declaration route, it first tries a
[clause mapping](phrases.py) fitted from the selected training examples.
The mapping supports 176 clause forms. It requires one typed interpretation,
renders trusted operations and applies the 2.1 validator. Otherwise the
new generator attempts the body using the prompt declaration within the
384-token budget. The raw generator receives no declaration or mapping.
Neither decoder executes returned code.

## Reproduce locally

These commands use the original Apple Silicon Python 3.11 environment,
MLX 0.33.0, pinned model installation and local experiment records.
The preview leaves the installed CLI and defaults unchanged. The example
below renames identifiers in a training pair and exercises a supported
clause sequence.

```sh
export PYTHONPATH=src
PY=local/qwen-env/bin/python
"$PY" -B -m evals.nano22b --public
"$PY" -B -m evals.nano22b --recount
AXIOM_TEST_BALANCE_MLX=1 "$PY" -B -m unittest discover -p 'test_nano22*.py' -q
"$PY" -B -m model.nano22 'I need a Python helper named points_total(scores, limit). Given scores of type list[int] and limit of type int, double them. Next, keep values greater than or equal to limit. Next, sum the entries. Return the result.'
```

The preview defaults to the 2.1 generator with the new clause mapping.
Use `--trial` for the integrated trial or `--raw` for its standalone
generator. The comparison command reads the frozen trial record. The full recount checks the local
responses, prior evidence and saved grades without executing model
submissions again.

The original sequence was `evals.nano22b_controls`,
`model.nano22.balanced_data`, `model.nano22.balanced_train --check`,
`model.nano22.balanced_train --train`, `evals.nano22b_retention`,
`evals.nano22b_collect`, `evals.nano22b_grades --grade`,
`evals.nano22b_prior` and `evals.nano22b --seal`. Use separate paths for
any new run. Preserve frozen first answers and grades.
