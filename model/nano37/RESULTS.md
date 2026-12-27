# Nano 3.7 results

**Keep the installed model unchanged.** The unified model uses
4,264,578 fewer parameters and its full training run reproduced
exactly. It made gains in structured reasoning and some Python
exercises. It lost earlier correct answers, did worse on new
stories and fell short of the [study plan](PLAN.md).

[Architecture and training](README.md) · [Five-model report](../../evals/nano37_report.json) ·
[Previous study](../nano36/RESULTS.md)

## Seven public benchmark subsets

| Correct | Nano 3.6 | Nano 3.7 | Pythia 70M | SmolLM2 135M | Raw Qwen3.5 4B |
|---|---:|---:|---:|---:|---:|
| Compact RepoQA /25 | 0 | 0 | 0 | 0 | 25 |
| IFEval /26 | 1 | 1 | 0 | 3 | 22 |
| BFCL /20 | 0 | 0 | 0 | 0 | 13 |
| GSM8K /26 | 0 | 0 | 0 | 0 | 3 |
| HumanEval+ /18 | 0 | 0 | 0 | 0 | 13 |
| MBPP+ /18 | 0 | 0 | 0 | 1 | 15 |
| Polyglot /10 | 0 | 0 | 0 | 0 | 0 |
| Total /143 | 1 | 1 | 0 | 4 | 91 |

The [replay](../../evals/nano37_history.json) compares first answers
on local subsets. Twelve of the 143 responses changed. The same
IFEval item was the only success for each Nano checkpoint. The
total describes just these prompts. The scorer matched all 230
saved execution verdicts across the five models to identical
submissions, tests and grading tasks.

The [controls](../../evals/nano37_controls.json) use the original
model formats. Pythia and SmolLM2 receive plain text, Nano uses its
role markers, and raw Qwen3.5 4B uses the 4-bit chat checkpoint with
thinking disabled. Existing results were reused only for matching
prompts and models. All five models answered the new questions.

## Independent reading and reasoning

| Correct | Nano 3.6 | Nano 3.7 | Pythia 70M | SmolLM2 135M | Raw Qwen3.5 4B |
|---|---:|---:|---:|---:|---:|
| Primary free answers /80 | 19 | 10 | 0 | 0 | 45 |
| Complete stories /40 | 6 | 2 | 0 | 0 | 17 |
| Literal /20 | 11 | 5 | 0 | 0 | 17 |
| Relation /20 | 2 | 2 | 0 | 0 | 8 |
| Time order /20 | 2 | 1 | 0 | 0 | 11 |
| Inference /20 | 4 | 2 | 0 | 0 | 9 |
| Reasoning subtotal /60 | 8 | 5 | 0 | 0 | 28 |
| Alternate wording /80 | 19 | 13 | 0 | 0 | 51 |
| Same item under both wordings /80 | 17 | 7 | 0 | 0 | 35 |
| Complete stories under both /40 | 5 | 1 | 0 | 0 | 13 |
| Question first /80 | 20 | 11 | 0 | 0 | 42 |
| Passage first /80 | 18 | 12 | 0 | 0 | 54 |
| Primary ranking with passage /80 | 33 | 20 | 19 | 19 | 57 |
| Primary ranking without passage /80 | 7 | 22 | 18 | 21 | 24 |
| Answerable /40 | 23 | 15 | 0 | 0 | 33 |
| Missing /40 | 7 | 3 | 0 | 0 | 35 |
| Both conditions /40 | 5 | 1 | 0 | 0 | 29 |

The [independent panel](../../evals/nano37_panel.py) has 40 stories.
Each has two related items. The alternate presentation reverses
question and passage order. Exactly matching both answers is required
for a complete story. Relations, temporal order and inference make up
the reasoning subtotal. Four-choice ranking is a separate test. The
model never receives options for free answers.

The final three rows measure 40 additional pairs. In the second
version the necessary fact is replaced with a distractor. Half keep
the target word in a different role. Getting both versions right
requires answering the supported question and returning `unknown` for
its unsupported counterpart. The rows overlap and cannot be summed.

Nano 3.7 gained eight free answers and lost 17, a difference of
−11.25 percentage points. The paired 95% bootstrap interval spans
−26.25 to +3.75 points. This sample shows no reliable improvement.
The drop appears in both orders. On the ranking test the passage
changed 14 wrong answers to correct and 16 correct answers to wrong
for 3.7. The estimated passage benefit was −2.5 points with a 95%
interval from −13.75 to +8.75.

A [replay of the first 80 outputs](../../evals/nano37_trace.json)
confirmed the answer text, stop status and token counts. The new
encoder supplied 66 answers, nine correct. Those included seven
gains and 13 losses. The language model supplied 14 answers,
one correct, with one gain and four
losses. The results implicate both output paths. They do not isolate
the contributions of the architecture and the training mix.

## Fixed Python comparison

| Correct | Nano 3.6 | Nano 3.7 | Pythia 70M | SmolLM2 135M | Raw Qwen3.5 4B |
|---|---:|---:|---:|---:|---:|
| Specification /24 | 1 | 0 | 0 | 0 | 18 |
| Email /24 | 3 | 11 | 0 | 0 | 24 |
| Both versions /24 | 0 | 0 | 0 | 0 | 18 |

All [24 tasks](../../evals/nano37_history.json) have two instructions
and a common set of tests. Nano 3.7 passed 11 of 48 descriptions
compared with four for 3.6. All 11 successes were on emails. It lost
the earlier specification success and all three earlier email successes.
Of the remaining 37 outputs, 22 failed the syntax checks and
15 failed execution tests. Neither Nano model solved a task under
both descriptions. These tasks measure integer list operations in
a bounded programming domain.

## Retention

| Correct | Nano 3.6 | Nano 3.7 | Gained | Lost |
|---|---:|---:|---:|---:|
| Repeated prompts /743 | 102 | 99 | 24 | 27 |
| Sequence checks /2,176 | 1,008 | 1,021 | 13 | 0 |
| Earlier reading, free /1,048 | 280 | 306 | 149 | 123 |
| Earlier reading, ranking /1,048 | 401 | 385 | 135 | 151 |
| Familiar phrasing /80 | 25 | 30 | 17 | 12 |
| Earlier answerable questions /40 | 10 | 17 | 10 | 3 |
| Earlier missing facts /40 | 9 | 4 | 2 | 7 |
| Earlier complete evidence pairs /40 | 1 | 2 | 2 | 1 |
| Familiar Python operations /24 | 5 | 19 | 14 | 0 |
| Familiar Python prompts /24 | 12 | 21 | 9 | 0 |
| Nano 3.0 Python exercises /24 | 14 | 10 | 2 | 6 |

Results overlap. A higher total can hide individual regressions.
The 743 prompts include the seven public subsets. The earlier
sequences, familiar exercises and development questions use separate
scoring protocols. The 3.0 exercise set has known earlier training
overlap, so treat it as retention evidence only.

The [fixed CPU comparison](../../evals/nano37_reference.json) matched
3.6 exactly on 36,217 targets from 331 paragraphs. Both independent
3.7 replays gave loss 6.520818753406287 and matched the saved token
digest. The original Metal losses were 6.520839437635415 for 3.6 and
6.520839439320677 for 3.7. The small increase fails a strict Metal
comparison. The predeclared CPU check passed. There is no measured
improvement in prose prediction.

## Reading development

| Correct | Nano 3.6 | Nano 3.7 | Gained | Lost |
|---|---:|---:|---:|---:|
| Article questions /128 | 50 | 49 | 21 | 22 |
| Direct facts /192 | 151 | 121 | 33 | 63 |
| Linked facts /192 | 84 | 167 | 95 | 12 |
| All structured answers /384 | 235 | 288 | 128 | 75 |
| Both answers in a structured pair /192 | 93 | 129 | 76 | 40 |
| Structured questions without context /384 | 0 | 0 | 0 | 0 |
| Correct abstentions /192 | 177 | 109 | 1 | 69 |

The [1,088-prompt development comparison](../../evals/nano37_development.json)
uses the same templates, human article holdout, scoring and 32-token
budget as the earlier runs. Direct and linked questions make up the
structured total. They share patterns with training. The improved
structured total masks 75 previously correct answers that were lost.

## Development coding

| Correct | Nano 3.6 | Nano 3.7 | Gained | Lost |
|---|---:|---:|---:|---:|
| Exclude multiples of six /48 | 33 | 15 | 0 | 18 |
| Same function under both descriptions /24 | 15 | 6 | 0 | 9 |
| Earlier held combinations /48 | 32 | 15 | 3 | 20 |
| Same function under both descriptions /24 | 10 | 3 | 1 | 8 |
| New conditional edits /48 | 0 | 20 | 20 | 0 |
| Same function under both descriptions /24 | 0 | 2 | 2 | 0 |

Each [development set](../../evals/nano37_code_dev.json) contains
24 functions with two prompts each. The first two sets repeat
older tasks. The last set withholds conditional edits on multiples
and nonmultiples of eight. These edits must preserve all other
elements. Nano 3.7 passed 18 specifications and two emails on this
set. Just two functions passed both wordings.

The [syntax inspection](../../evals/nano37_trace.json) found the
expected exclusion test in 18 of 48 answers on the first set,
down from 33. Seventeen used the opposite predicate, four had
other structures and nine failed the restricted syntax checker.
On the new edits, 23 answers contained a conditional expression,
eight filtered elements and 17 were rejected. These are structural
observations. All reported passes use the original execution grades.

## Controlled training and runtime

| Measure | Nano 3.6 | Nano 3.7 |
|---|---:|---:|
| Parameters including the language model | 80,115,380 | 75,850,802 |
| Parameters trained in this experiment | 829,994 | 864,686 |
| New weight and vocabulary bytes | 3,342,937 | 3,481,966 |
| Reused weight and vocabulary bytes | 355,817,351 | 336,340,864 |
| Total model bytes counted | 359,160,288 | 339,822,830 |

3.7 loads the 3.1 trunk and a single new encoder. No later
checkpoint participates in its inference. The smaller dependency
set saves 19,337,458 model bytes relative to 3.6. This counts the
files the model needs. Preserved controls and training records still
occupy disk space.

The [primary fit](fit.json) and [independent repeat](reproduction.json)
each ran 8,960 updates over 34,527,456 unpadded positions in eight
passes. Both used batch size 64, peak learning rate 0.0015 and seed
3701. Initial 32-update checks matched at seeds 3701 and 3702.
Both full processes reproduced the training order, vocabulary,
per-step loss sequence and the [exact weights](candidate.json).
The mean loss fell from 1.055811 on the first pass to 0.039044
on the last. These are training losses.

The machine ran macOS 27.0.1 on Apple Silicon, Python 3.11.17 and
MLX 0.33.0. The measured peaks were 1,598,442,560 and 1,598,424,896
MLX bytes. The first training loop took 276.95 seconds. The second
reported 390.45 seconds, with a long interruption in wall time.
The measurements do not establish a speed gain, total system memory
consumption or portability to a different device. Two independent
loads matched on nine training prompts with causal and cache checks.
These prompts are excluded from accuracy claims.

## Independent command-line check

A reviewer who had not read the implementation tried the local
checkpoint on the same Mac. The integrity check passed and all six
requests completed. Two answers were correct, including one justified
`unknown`. The model chose blue instead of red and Ava instead of Leo.
For a request to add three to every value it multiplied multiples of
three by three and dropped the rest. Asked to replace negatives with
zero, it filtered, took remainders and reversed the result. The
reviewer inspected these snippets without running them. The first
four requests were also tried on 3.6. Both got the same two right.
These are additional examples, excluded from the benchmark scores.

## Decision and next experiment

Keep 3.7 for research. Only the new conditional coding combinations
and the fixed prose score met their study criteria. Training
reproduced, but the model lost prior skills. Neither checkpoint
solved a public HumanEval+ or MBPP+ problem in this sample.

For the next experiment, keep the present 3.6 control and split
the tests of data and architecture. First compare the same unified
architecture with and without the new training mix on development
data. Then test a small update to the causal model itself with
screened natural passages and executable Python beyond list
operations. Require both descriptions of each function to pass.
Use new independent stories only after freezing the next candidate.
Retain the individual regression checks before considering adoption.
