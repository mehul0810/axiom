# Nano 3.5 results

**Keep the installed model unchanged.** Nano 3.5 answered nine more
literal questions than its frozen 3.4 parent on the new stories.
It answered two fewer reasoning questions correctly, solved no Python
task under both descriptions and lost previously correct answers.
A second fit failed the exact reproduction check.

[Study plan](PLAN.md) · [Local commands and data](README.md) ·
[Five-model report](../../evals/nano35_report.json) ·
[Prior experiments](../nano34/RESULTS.md)

## Seven public benchmark subsets

| Correct | Nano 3.4 | Nano 3.5 | Pythia 70M | SmolLM2 135M | Raw Qwen3.5 4B |
|---|---:|---:|---:|---:|---:|
| Compact RepoQA /25 | 0 | 0 | 0 | 0 | 25 |
| IFEval /26 | 1 | 1 | 0 | 3 | 22 |
| BFCL /20 | 0 | 0 | 0 | 0 | 13 |
| GSM8K /26 | 0 | 0 | 0 | 0 | 3 |
| HumanEval+ /18 | 0 | 0 | 0 | 0 | 13 |
| MBPP+ /18 | 0 | 0 | 0 | 1 | 15 |
| Polyglot /10 | 0 | 0 | 0 | 0 | 0 |
| Total /143 | 1 | 1 | 0 | 4 | 91 |

Each entry counts first answers on the same fixed prompts. These
are local subsets. The total only describes these 143 cases. Both
Nano versions passed the same IFEval item. The [historical
replay](../../evals/nano35_regression.json) verified saved 3.4 and
peer results, generated new 3.5 answers and reused 230 matching
public execution verdicts across models.

The [comparison models](../../evals/nano35_reading_controls.json)
use different prompt formats. Pythia and SmolLM2 are base models
given plain text. Raw Qwen3.5 4B uses a 4-bit chat checkpoint with
thinking disabled. Nano uses its own role markers. No external
model provided labels, weights or inference to Nano.

## Independent reading and reasoning

| Correct | Nano 3.4 | Nano 3.5 | Pythia 70M | SmolLM2 135M | Raw Qwen3.5 4B |
|---|---:|---:|---:|---:|---:|
| Primary free answers /80 | 14 | 21 | 0 | 0 | 49 |
| Complete stories /40 | 2 | 5 | 0 | 0 | 22 |
| Literal /20 | 3 | 12 | 0 | 0 | 11 |
| Relation /20 | 2 | 2 | 0 | 0 | 18 |
| Time order /20 | 4 | 3 | 0 | 0 | 12 |
| Inference /20 | 5 | 4 | 0 | 0 | 8 |
| Reasoning subtotal /60 | 11 | 9 | 0 | 0 | 38 |
| Alternate wording /80 | 14 | 22 | 0 | 0 | 48 |
| Same item under both wordings /80 | 6 | 12 | 0 | 0 | 39 |
| Complete stories under both /40 | 0 | 3 | 0 | 0 | 17 |
| Question first /80 | 12 | 18 | 0 | 0 | 43 |
| Passage first /80 | 16 | 25 | 0 | 0 | 54 |
| Primary ranking with passage /80 | 20 | 29 | 20 | 19 | 66 |
| Primary ranking without passage /80 | 12 | 10 | 19 | 24 | 19 |

The [independent panel](../../evals/nano35_blind.py) uses 40 stories.
Each has two questions or two versions of a fact. The alternate
wording switches the order of question and passage for the same
80 items. The rows overlap. A complete story requires both answers.
The reasoning subtotal combines relation, time order and inference.

The [primary comparison](../../evals/nano35_reading.json) shows
12 gains and five losses. The estimated gain was 8.75 percentage
points with a 95% interval of −2.5 to +20.0. Resampling 10,000 times
by whole story allows for dependent answers. The interval includes
zero. The literal subset is small and the total gain comes from that
subset. The results provide limited evidence for generalization.

In a separate four-choice test, showing 3.5 the passage changed
25 misses to hits and six hits to misses. Its advantage was 23.75
points with a 95% interval of +10.0 to +37.5. This compares 3.5 to
itself. Free generation never saw the options.

## Python

| Correct | Nano 3.4 | Nano 3.5 | Pythia 70M | SmolLM2 135M | Raw Qwen3.5 4B |
|---|---:|---:|---:|---:|---:|
| Specification /24 | 0 | 1 | 0 | 0 | 18 |
| Email /24 | 0 | 1 | 0 | 0 | 24 |
| Both versions /24 | 0 | 0 | 0 | 0 | 18 |

On [24 fixed functions](../../evals/nano35_tasks.json), the two 3.5
successes came from different functions. Of 48 answers, four were
rejected by the restricted checker and 42 failed tests. The original
3.4 had 17 rejections and 31 failures. The separate 3.4r trial
passed seven specifications and zero emails. The original 3.4 is
the parent used for this comparison.

On [24 additional development functions](../../evals/nano35_code_dev.json)
under two wordings, both Nano versions scored 0/48. The checker
accepted 46 of 48 outputs for execution from 3.5 compared with 22
from 3.4. A [syntax tree inspection](../../evals/nano35_code_analysis.json)
found the reverse filter in 41 outputs from 3.5. The function had to
exclude multiples of six. Instead, 19 specification answers and 22
email answers selected them with `n % 6 == 0`. The analysis left all
submissions and grades intact.

## Retention

| Earlier check | 3.4 | 3.5 | Gained | Lost |
|---|---:|---:|---:|---:|
| Generated answers including public /743 | 98 | 97 | 14 | 15 |
| Whole sequences /2,176 | 1,016 | 1,008 | 0 | 8 |
| Reading answers /728 | 113 | 195 | 131 | 49 |
| Reading rankings /728 | 204 | 279 | 100 | 25 |
| Familiar phrasing /80 | 25 | 26 | 4 | 3 |
| Familiar operations /24 | 19 | 13 | 0 | 6 |
| Familiar prompts /24 | 21 | 16 | 0 | 5 |

Checks overlap and cannot be summed. The item-level requirement
forbids losing a prior success even if the total rises. Four lost
sequences came from each of the two sequence groups. Prose loss
stayed at 6.520839 on 36,217 targets in 331 paragraphs.

## Development diagnostics

| [Reading development set](../../evals/nano35_development.json) | 3.4 | 3.5 | Gained | Lost |
|---|---:|---:|---:|---:|
| Held-out article questions /128 | 9 | 47 | 39 | 1 |
| Direct facts /192 | 49 | 150 | 101 | 0 |
| Linked facts /192 | 1 | 78 | 77 | 0 |
| Both questions in a structured pair /192 | 3 | 90 | 87 | 0 |
| Structured answers without passage /384 | 0 | 0 | 0 | 0 |
| Correctly answered `unknown` /192 | 176 | 95 | 0 | 81 |

The article split covers 39 of 47 candidate titles after filtering
and the development cap. None overlap the 366 training titles with
annotated questions. Structured prompts share patterns with training.
Their gains overstate transfer to independent stories.

On [all 81 newly missed abstentions](../../evals/nano35_missing.json),
3.5 returned a single word from the prompt and stopped normally.
The passage lacked the requested fact. Training 3.5 to defer to its
parent on some prompts did not protect this behavior.

## What masked pretraining contributed

The [post-hoc control](../../evals/nano35_ablation.json) used the
same seed, vocabulary and supervised batch order, skipping the
masked pass. This comparison measures the encoder's top word before
the parent and confidence checks. It uses no answer choices.

| Correct top word | Supervised only | With pretraining | Gained | Lost |
|---|---:|---:|---:|---:|
| Held-out article questions /128 | 53 | 56 | 21 | 18 |
| Primary stories /80 | 20 | 27 | 12 | 5 |
| Alternate wording /80 | 19 | 30 | 17 | 6 |

The pretrained encoder picked one correct article word at
initialization, zero just after masked training and 56 after joint
training. With confidence thresholds applied, both trained encoders
selected 43 correct article words. These results suggest testing
masked pretraining again across multiple seeds. A single run per
condition and the failed exact repeat limit what can be attributed
to the extra training.

## Training and reproducibility

The [checkpoint](candidate.json) adds 1,915,047 trainable parameters
to a frozen 3.4 for 79,285,386 total. Weights and vocabulary add
7,833,359 bytes to 347,983,992 shared bytes. The [fit](fit.json)
ran on a 32 GB M1 Max with macOS 27.0.1, Python 3.11.17 and MLX
0.33.0. Peak MLX allocation was 1,337,466,636 bytes. This excludes
host allocations outside MLX.

One masked pass used 10,407 paragraphs, 1,043,255 positions and
136,498 prediction targets in 217 updates (7.09 seconds). Six joint
passes over 51,403 prompts used 6,426 updates (158.11 seconds),
21,298,776 positions, 181,746 word targets and 2,429,568 program
symbol targets. Seed 3501, batch size 48 and peak learning rate
0.0012 were fixed. Routing errors on 9,400 rehearsal prompts were
2, 18, 6, 0, 0 and 0 across the six passes. Perfect rehearsal still
left losses on held-out prompts.

The [same-seed repeat](../../evals/nano35_reproduction.json) matched
step counts, positions and target counts throughout. Mean masked
loss first differed by about 0.000000009. Final supervised loss was
0.036233 in the first run and 0.038012 in the repeat. The exact
record comparison failed. The repeat used temporary storage and
did not replace the evaluated model. The repeat's weight digest
was not retained, so equality of the two weight files is unverified.

A [gradient diagnostic](../../evals/nano35_stability.json) evaluated
the first masked batch six times on the GPU with fixed parameters.
The embedding gradient had six distinct hashes. The other 40
parameter tensors each had one gradient hash. In an isolated
embedding lookup with the same values and upstream gradient, using
repeated indices gave six distinct gradient hashes and unique
indices gave one. This identifies a source of numerical variation.
It does not establish the cause of every difference in the fit.

## Verification of the recorded answers

The first exercise and replay commands printed an older experiment
name after saving the correct 3.5 records. The exercise command also
raised an error while displaying grades. The first replay grading
used the scoring function directly. Both first runs remain available
locally in `experiment35/first`.

The [corrected command](../../evals/nano35_cli.py) reads its label
from the selected experiment. A [second collection](../../evals/nano35_repeat.json)
used the original model. The [comparison](../../evals/nano35_repeat.py)
checks the input identities, limits the two source changes to the
command-line calls, and compares first answers, grading decisions,
sequence measurements and scores. All 192 exercise answers and 743
historical generations matched. Timings and peak allocations may
differ. This measures replay of the saved model separately from the
failed retraining check.

All 2,176 whole-sequence decisions and the individual grading
decisions also matched. One of 331 summed paragraph losses differed
by 0.00006103515625. The per-token average changed from
6.520839439320677 to 6.520839437635415. The exact comparison fails
on this difference. The original and repeat agree on all adoption
decisions.

An independent reviewer tested the standalone CLI without inspecting
the implementation. On macOS 27.0.1 arm64 with Python 3.11.17,
`--check` verified the original checkpoint. The model answered
two swapped fruit questions correctly, gave a building type instead
of a town and returned an incorrect list transformation. The reviewer
inspected that code without running it. These four spot checks are
separate from the scored comparisons.

## Next experiment

First verify a repeatable embedding gradient on identical inputs and
repeat short fits across seeds. Test explicit missing-evidence labels
alongside paired answerable questions. Pair each coding instruction
with its logical opposite and require the generated programs to pass
under both phrasings. Keep the current panels for regression tests
and collect new questions and held-out program families for the next
generalization claim.
