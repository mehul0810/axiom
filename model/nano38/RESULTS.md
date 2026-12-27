# Nano 3.8 results

**Keep the installed model unchanged.** Full language training
improved prose prediction. It also improved correctness on a fixed
set of Python tasks. With the 3.7 encoder, reading and reasoning
stayed flat on new stories. The model lost earlier skills. The pilot
ended after the five-million-target comparison.

[Model and training](README.md) · [Study plan](PLAN.md) ·
[Five-model report](../../evals/nano38_report.json) ·
[Previous study](../nano37/RESULTS.md)

## Seven public benchmark subsets

| Correct | Nano 3.7 | Nano 3.8 | Pythia 70M | SmolLM2 135M | Raw Qwen3.5 4B |
|---|---:|---:|---:|---:|---:|
| Compact RepoQA /25 | 0 | 0 | 0 | 0 | 25 |
| IFEval /26 | 1 | 1 | 0 | 3 | 22 |
| BFCL /20 | 0 | 0 | 0 | 0 | 13 |
| GSM8K /26 | 0 | 0 | 0 | 0 | 3 |
| HumanEval+ /18 | 0 | 0 | 0 | 0 | 13 |
| MBPP+ /18 | 0 | 0 | 0 | 1 | 15 |
| Polyglot /10 | 0 | 0 | 0 | 0 | 0 |
| Total /143 | 1 | 1 | 0 | 4 | 91 |

Both Nano models passed the same single IFEval question. Although
119 of 143 responses changed, there were no newly correct answers.
The [history comparison](../../evals/nano38_history.json) reuses
191 identical public Python submissions and their isolated grades
across the five models. It graded the remaining 39 in isolation.

The [syntax check](../../evals/nano38_syntax.py) found a top-level
Python function definition in nine of 46 public programming answers
from 3.8, up from two. None passed the tests. On BFCL, which asks for a function call,
3.8 wrote a function definition in 15 of 20 responses. This suggests
a problem with choosing what kind of answer to give.

These are fixed local subsets with one response per prompt. The
combined score depends on this mix of prompts. The
[controls](../../evals/nano38_controls.json) use plain text for the
Pythia and SmolLM2 base models, Nano's role markers for Nano and the
4-bit Qwen3.5 4B chat checkpoint with thinking disabled. The public
comparison uses verified, archived answers for unchanged models.
All five models answered the new reading and missing-fact questions.
The peers provided no training examples or inference assistance.

## Independent reading and reasoning

| Correct | Nano 3.7 | Nano 3.8 | Pythia 70M | SmolLM2 135M | Raw Qwen3.5 4B |
|---|---:|---:|---:|---:|---:|
| Primary free answers /80 | 15 | 15 | 0 | 0 | 50 |
| Complete stories /40 | 3 | 3 | 0 | 0 | 19 |
| Literal /20 | 8 | 8 | 0 | 0 | 20 |
| Relation /20 | 2 | 2 | 0 | 0 | 14 |
| Time order /20 | 2 | 2 | 0 | 0 | 8 |
| Inference /20 | 3 | 3 | 0 | 0 | 8 |
| Reasoning subtotal /60 | 7 | 7 | 0 | 0 | 30 |
| Alternate wording /80 | 14 | 13 | 0 | 0 | 48 |
| Same item under both wordings /80 | 8 | 8 | 0 | 0 | 41 |
| Complete stories under both /40 | 1 | 1 | 0 | 0 | 17 |
| Question first /80 | 14 | 14 | 0 | 0 | 43 |
| Passage first /80 | 15 | 14 | 0 | 0 | 55 |
| Primary ranking with passage /80 | 26 | 25 | 20 | 25 | 59 |
| Primary ranking without passage /80 | 15 | 21 | 17 | 28 | 19 |
| Answerable /40 | 16 | 8 | 0 | 0 | 36 |
| Missing /40 | 4 | 28 | 0 | 0 | 37 |
| Both conditions /40 | 3 | 5 | 0 | 0 | 33 |

The [new panel](../../evals/nano38_panel.py) contains 40 independent
story pairs. Within each pair, changing a fact or the question changes
the correct answer. A complete story requires both answers. We test
each item in both orders, with the question or the passage first.
The two templates also phrase the one-word instruction differently.
Each set balances the two templates. Reasoning combines
relations, temporal order and inference. Ranking compares four candidate
words with and without the passage. Generation sees no choices.

The [last three measures](../../evals/nano38_reading.json) use
40 additional pairs. The model must answer when the evidence is
present and say `unknown` when it is missing. All five models
answered 240 prompts with a limit of 32 tokens per response. The same questions
also went to both base models. Rows overlap.

Both integrated versions got exactly the same 15 primary answers
right, including seven reasoning answers. The result is specific to
these stories. The previous study tested 3.7 on a different set.
For 3.8, adding the passage to the ranking task corrected 19 items
and spoiled 15. The estimated benefit was five percentage points,
with a 95% interval of −7.5 to +17.5. The intervals use 10,000
resamples of whole story pairs.

## Language model alone

Both integrated models use the same question encoder. The language
model beneath 3.7 is the frozen 3.1 checkpoint. Removing the encoder
from each isolates the effect of the selected update.

| Correct | 3.1 base | 3.8 base |
|---|---:|---:|
| Primary free answers /80 | 8 | 12 |
| Reasoning /60 | 7 | 7 |
| Complete stories /40 | 0 | 0 |
| Alternate wording /80 | 5 | 9 |
| Same item under both wordings /80 | 5 | 7 |
| Ranking with passage /80 | 22 | 19 |
| Ranking without passage /80 | 15 | 20 |
| Answerable /40 | 10 | 0 |
| Missing /40 | 0 | 40 |
| Both conditions /40 | 0 | 0 |

The base model gained ten answers and lost six. The estimated
improvement of five percentage points has a paired 95% bootstrap
interval of −3.75 to +13.75 points. Neither base completed a story.
The numerical gain does not establish reliable reading improvement.

On the separate missing-evidence test, the 3.8 base returned
`unknown` for all 80 requests, including every supported one.
With the encoder, 3.8 gave that response to 26 of the 40 supported
requests, up from one for 3.7. It also identified 28 missing facts
correctly, up from four. The improvement in abstention came at the
cost of eight correct supported answers. Only five pairs passed both
conditions.

## What the encoder changed

The [decoder replay](../../evals/nano38_trace.json) reproduced the
first 160 reading outputs. On the 80 primary items the frozen encoder
determined 73 answers, including all 15 correct ones. It corrected
12 mistakes by the updated base model and overrode nine correct
answers. Of the seven responses left to the base, none was correct.

Even a perfect base on those seven could yield only 22/80 with
the present encoder decisions. The planned target was 28. On the
alternate wording the encoder determined 72 responses, 13 correct,
for a ceiling of 21/80. These limits apply to this panel and the
current greedy decoder. Disabling the encoder also hurt the total.

Even choosing perfectly between the two recorded outputs would
produce just 24/80 on the primary test, the 15 integrated successes
plus the nine correct base answers that were overridden. Reaching
28 also requires better answers from at least one of the models.

## Fixed Python comparison

| Correct | Nano 3.7 | Nano 3.8 | Pythia 70M | SmolLM2 135M | Raw Qwen3.5 4B |
|---|---:|---:|---:|---:|---:|
| Specification /24 | 0 | 6 | 0 | 0 | 18 |
| Email /24 | 11 | 11 | 0 | 0 | 24 |
| Both versions /24 | 0 | 6 | 0 | 0 | 18 |

The [fixed set](../../evals/nano38_history.json) tests 24 functions
on integer lists, with two requests and shared tests per function.
Nano 3.8 retained all 11 email successes and added six specifications.
Those six functions passed both wordings, meeting the target of five.
The total of 17/48 fell short of the required 20. Of the remaining
31 submissions, 11 failed the restricted syntax checks and 20 failed
execution tests.

On the [three development sets](../../evals/nano38_code_dev.json),
3.8 kept all 50 previous passes across 144 descriptions. On held
combinations it improved from 15 to 23 of 48 descriptions and from
three to five of 24 functions under both wordings. The exclusion
and conditional-edit sets stayed at 15 and 20 of 48 respectively.
These results measure familiar task formats.

## Retention

| Correct | Nano 3.7 | Nano 3.8 | Gained | Lost |
|---|---:|---:|---:|---:|
| Repeated prompts /743 | 99 | 106 | 44 | 37 |
| Sequence checks /2,176 | 1,021 | 867 | 59 | 213 |
| Earlier reading, free /1,208 | 329 | 335 | 17 | 11 |
| Earlier reading, ranking /1,208 | 424 | 425 | 57 | 56 |
| Familiar phrasing /80 | 30 | 30 | 1 | 1 |
| 3.7 answerable /40 | 15 | 9 | 0 | 6 |
| 3.7 missing /40 | 3 | 27 | 24 | 0 |
| 3.7 complete evidence pairs /40 | 1 | 4 | 4 | 1 |
| Familiar Python operations /24 | 19 | 0 | 0 | 19 |
| Familiar Python prompts /24 | 21 | 0 | 0 | 21 |
| 3.0 Python exercises /24 | 10 | 9 | 1 | 2 |
| 3.1 arithmetic /24 | 14 | 9 | 0 | 5 |

The 743 prompts include the seven public subsets. Results across
these rows overlap. The 3.0 programs have known earlier training
overlap and only measure retention. Of the 213 lost sequences, 179
were from the familiar set and 34 from its older counterpart.

The two familiar Python wordings test the same 24 tasks. The 40 lost
passes cover 21 different tasks, with 19 lost under both wordings.
Of the 48 submissions, 45 failed execution tests. The restricted
grader rejected the other three before execution. The [structure diagnostic](../../evals/nano38_syntax.py)
found 34 answers with filtering comprehensions, up from ten.
This is a change in the programs the model writes. The exact cause
of the shift has not been isolated.

## Reading development with the encoder

| Correct | Nano 3.7 | Nano 3.8 | Gained | Lost |
|---|---:|---:|---:|---:|
| Article questions /128 | 49 | 50 | 1 | 0 |
| Direct facts /192 | 121 | 129 | 14 | 6 |
| Linked facts /192 | 167 | 157 | 2 | 12 |
| Structured total /384 | 288 | 286 | 16 | 18 |
| Complete structured pairs /192 | 129 | 130 | 4 | 3 |
| Structured questions without context /384 | 0 | 0 | 0 | 0 |
| Correct abstentions /192 | 109 | 128 | 19 | 0 |

The [1,088-prompt replay](../../evals/nano38_development.json)
measures free generation on earlier development prompts. Direct and
linked questions share patterns with training. Each structured pair
requires both. On new examples, abstention came with a decline in
correct answers to supported questions.

## Held-out prose

The [fixed CPU replay](../../evals/nano38_reference.json) used the
same 36,217 next-token targets from 331 paragraphs. Average loss
fell from 6.520819 for 3.7 to 5.548407 nats per token for 3.8, a
14.9% decrease. Both 3.8 replays matched exactly. The separately
recorded Metal losses were 6.520839 and 5.548407. The improvement
is in predicting prose, with no corresponding increase in integrated
reading accuracy.

## Matched development comparison

| Measure | Frozen 3.1 | Last two layers and output blocks | Full causal model |
|---|---:|---:|---:|
| Trainable parameters | 0 | 18,692,739 | 74,986,116 |
| Article answers /128 | 1 | 8 | 15 |
| Language and arithmetic /282 | 27 | 38 | 42 |
| Guard answers /864 | 293 | 280 | 303 |
| Newly correct guard answers | 0 | 40 | 60 |
| Lost guard answers | 0 | 53 | 50 |
| Prose loss, nats per token | 6.411814 | 5.803952 | 5.425063 |
| Measured training seconds | — | 538.88 | 1,092.49 |
| Peak MLX bytes during training | — | 2,454,152,734 | 3,910,750,642 |
| Incremental checkpoint bytes | — | 74,774,908 | 299,955,048 |

The [matched fits](fit.json) used identical batches and starting
language weights. The encoder was excluded from these development
measurements. An answer counts only when all answer tokens and the
end marker match with the correct preceding tokens supplied. The
520 development paragraphs contain 55,022 prediction targets.

The full fit lost fewer guard answers and won the development
comparison. The gain of ten on the guard total conceals 50 earlier
successes it lost. Selection was frozen before measuring independent
performance. Both trained configurations fail the no-loss requirement.

The [parameter audit](audit.json) compared the saved tensors to
their starting values. All twelve original transformer layers
changed in the full fit, along with both later output blocks.
The partial fit changed the last two original layers and the output
blocks only. A reloaded training example matched the decoding path
within 0.00000006 in target probability for each arm.

An [independent process](reproduction.json) reproduced all 2,755
updates of the selected model, including the exact order, loss
sequence and weight file. The repeated run took 1,194.62 seconds
and peaked at 3,910,764,598 MLX bytes. These measurements used
Apple Silicon, MLX 0.33.0 and NumPy 2.4.6 on the same Mac. They
exclude preparation, development scoring and evaluation. MLX
allocation excludes other processes and operating system memory.

The [runtime](candidate.json) keeps 75,850,802 parameters including
the 864,686 frozen encoder parameters. The local loader still
verifies and initializes from 339,822,830 bytes of earlier artifacts
before it applies the full 299,955,048-byte language checkpoint.
This gives 639,777,878 logical bytes of model file dependencies.
New training examples, evidence and the unused partial checkpoint
are separate from that count.

## Independent command-line check

A reviewer used the local CLI on the training Mac without reading
its implementation. The identity check passed. One request initially
stopped while another model session was active. After the slot was
free, all three remaining requests completed. The integrated model
answered three of eight requests correctly. It kept the same two
successes on the six questions used for 3.7.

The model correctly answered `cocoa` and declined a question with
insufficient evidence. It chose blue instead of red and Mia instead
of Leo. Asked to add three, it multiplied by three and subtracted
three. Asked to replace negative values with zero, it doubled odd
values and sorted the result. The reviewer read these snippets
without executing them.

On a new pair, moving a drum from a loft to a cellar changed the
expected color from green to gold. The integrated model answered
gold twice. The base answered green twice. Neither followed the
change in location. These checks are separate from the benchmark
scores.

## Decision

The full update is a research checkpoint. We stopped before the
larger training run. The [adoption checks](../../evals/nano38_report.json)
required the model to retain every measured success. Both training
options failed that condition on development data, and the full
candidate lost additional skills on independent replay.

First train the base on matched examples where changing one fact
changes the answer or makes it unknowable. Use distinct training
and development sources. Require both correct answers and justified
abstentions on matched pairs. Then compare the current encoder,
base-only decoding and a learned confidence threshold on development.
Track how often both models are wrong. For Python, distinguish a
function definition from a call, and changing list elements from
filtering them. Use training-only rehearsal for prior skills and
discard updates that lose earlier development successes. Keep the
present evaluations for regression tests and use new stories after
freezing the next candidate.
