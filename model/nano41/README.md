# Axiom 4.1

**Research only.** The [plan](PLAN.md) required a public improvement
with no individual losses. The 75M candidate retained every measured
4.0 success in this study but gained no public passes. No installation
or independent generalization claim follows from this run.

## What changed

The starting point was the experimental [4.0 75M arm](../nano40/README.md).
Training updated the 74,986,116 language parameters and kept the encoder
and 2K context fixed. Three problems motivated the pilot.

* Broader language practice. Add human-aligned phrase extraction and
  screened educational paragraphs alongside earlier practice.
* Output format. Teach calls paired with computed values. On 20 public
  function-call prompts, only one 4.0 response parsed as a single call.
  Twelve contained function definitions. In a local check of 26 arithmetic prompts,
  21 answers looked like integers and none were correct.
* Forgetting. Rehearse earlier skills throughout training and reject
  unsafe weight changes at each stage.

The [data manifest](data.json) covers 288,708 distinct encoded records
and 304,455 presentations. No record appears more than twice. Token
counts include lexical prompt positions and end markers. Of 25,000,041
targets, 2,242,561 were answer targets including end markers.

| Training source | Targets |
|---|---:|
| Screened educational paragraphs | 12,156,846 |
| Previous training examples | 4,662,125 |
| Generated keyword calls and inventory arithmetic | 3,303,579 |
| Instruction, reasoning and programming examples | 2,871,834 |
| Human-aligned phrase extraction | 2,005,657 |

Educational paragraphs reuse the [Wikimedia training source](../nano11/README.md)
by Wikipedia contributors, screened again for structure and noise. Phrase
questions use [Stanford SQuAD training articles](../nano35/README.md) with
unique multiword spans and matching offsets. The [builder](data.py)
checks generated call names and values with Python syntax trees and
recomputes numerical labels. The arithmetic families are narrow. No
peer outputs enter training. These checks do not certify every fact
or resolve all natural-language ambiguity. The broader mix reuses
previous sources and includes new examples.

Development sequences had zero exact matches in the training bundle.
The [extra check](../../evals/nano41_overlap.py) found no normalized
or shared 12-word prompt matches to the fixed Python set. These checks
cannot exclude semantic overlap.

## Retention and training

The [six stages](fit.json) used AdamW with a fresh optimizer per stage,
13,796 updates and about 60 minutes of cumulative optimization on
Apple Silicon. Peak training allocation was 4,182,558,119 MLX bytes.
Timing excludes data preparation and evaluation.

| Cumulative target milestone | Base successes lost at full step | Fraction retained |
|---|---:|---:|
| 250K | 21 | 1/256 |
| 5M | 44 | 1/64 |
| 10M | 56 | 1/256 |
| 15M | 45 | 1/1,024 |
| 20M | 45 | 1/64 |
| 25M | 52 | 1/256 |

Each fraction applies to that stage's proposed parameter change relative
to its starting weights. All stages processed their full token budgets.
The unmodified proposals would have lost earlier skills. The retained
steps are very small, which may explain the limited behavioral change.
The experiment does not isolate that effect from curriculum quality.

On reload the base and integrated guard counts each went from 303
to 305 of 864. Language and arithmetic stayed at 41/282. Article
answers stayed at 15/128 for the base and 49/128 with the encoder.
These exact teacher-forced answers guided step selection. The two
paths overlap and the gains are development results.

## Matched first answers

| Correct | 4.0 75M | 4.1 | Pythia 70M | SmolLM2 135M | Raw Qwen3.5 4B |
|---|---:|---:|---:|---:|---:|
| Seven public subsets /143 | 1 | 1 | 0 | 4 | 91 |
| Reading /80 | 16 | 16 | 0 | 0 | 50 |
| Reasoning within reading /60 | 8 | 8 | 0 | 0 | 30 |
| Integer-list Python /48 | 35 | 35 | 0 | 0 | 42 |
| Both descriptions /24 | 11 | 11 | 0 | 0 | 18 |

The [replay](../../evals/nano41.json) scored new first responses and
regraded archived 4.0 answers. Other models use the same archived
[controls](../nano38/RESULTS.md). Local text comparison found eight
changed public answers, four changed reading answers and identical
Python responses. No pass changed. The function-call format distribution
stayed unchanged. The only public success remained an IFEval item.

The next experiment should test a targeted update on independently
checked instruction variants against a frozen 4.0 control. Measure
transfer on withheld task families before committing a larger budget.

## Verification

From the project Python environment with PYTHONPATH=src, run
`python -B -m evals.nano41_report` for the offline checks and
`python -B -m unittest test_nano41` for regression tests. Add
`--recount` to the report command on the training Mac to check each
batch order, token count, checkpoint and response digest. No training
data, generated responses or weights are in Git. The original run used
model.nano41.data, model.nano41.train and evals.nano41 with --grade
for isolated execution. Use separate study storage for future fits.
