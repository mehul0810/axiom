# Nano 3.1 results

**Keep the checkpoint experimental.** Standalone 3.1 improved on small
two-step calculations. It lost one historical instruction response and
five previously correct sequences. The earlier models and installed
defaults remain intact.

[Training and runtime](README.md) · [Acceptance plan](PLAN.md) ·
[Aggregate comparison](../../evals/nano31_report.json)

## Five-model comparison

| Correct responses | Nano 3.0 | Nano 3.1 | Pythia 70M | SmolLM2 135M | Raw Qwen3.5 4B |
|---|---:|---:|---:|---:|---:|
| Public subsets /143 | 1 | 1 | 0 | 4 | 91 |
| Independent reading /80 | 14 | 14 | 0 | 0 | 54 |
| Both answers correct /40 pairs | 0 | 0 | 0 | 0 | 22 |
| Structured reading /48 | 15 | 10 | 0 | 0 | 48 |
| Executable Python /24 | 0 | 0 | 0 | 0 | 8 |
| Single-step arithmetic /12 | 10 | 10 | 0 | 0 | 12 |
| Two-step arithmetic /12 | 0 | 4 | 0 | 0 | 10 |

Each score counts correct first responses. Each model ran with a
2,048-token context and greedy decoding. The two Nanos used their own
weights and role markers. Pythia and SmolLM2 used the unmodified FP16
base checkpoints and plain prompts. Raw Qwen3.5 4B used the pinned
4-bit snapshot with chat formatting and thinking disabled. No peer
output supplied a training label. Different sample sizes and tasks
make adding the columns misleading.

## Reading

The independent set contains ten pairs each for literal, relational,
temporal and inferential reading. Half exchange two facts and half
change the question for a fixed passage. Each question has four
possible mentions. Generation sees no candidate list. Exact answers
allow only surrounding whitespace, with a 32-token ceiling.

The structured set changes the people and assignments using the same
eight verbs as training. It measures transfer within a narrow format.
The first draft had a position shortcut. Before fitting we balanced the
training positions for each verb, reducing the accuracy of a verb-only
position predictor from 75% to 25%. All three wording clarifications
to the independent set were also completed before training. The final
admission reran all data checks.

The [paired comparison](../../evals/nano31_reading.json) found zero
gains and zero losses on independent reading. Both Nanos produced
the same answer to both questions on 27 of 40 pairs. When ranked
separately by mean token log probability, both selected the right
mention on 24/80 with a passage and 22/80 without one. Rankings use
a leading space for both Nanos here. The primary free answers do
not receive choices.

On structured reading the update gained five correct answers and
lost ten, a change of −10.4 percentage points with a 95% interval
from −22.9 to +2.1, resampling whole pairs. Neither Nano solved
both questions in any structured pair. Giving the passage improved
3.1 ranking from 17/48 to 19/48. This is weak evidence of learning
the relationships expressed in the text.

The [activation check](../../evals/nano31_activity.json) found that the
update had zero weight for every independent reading question. On
45/48 structured questions it had nonzero weight and on 34 it changed
the first token. The update reached the more familiar prompts but
often chose the wrong name.

## Arithmetic

On the [new questions](../../evals/nano31_tasks.json), 3.1 gained five
answers and lost one. Both Nanos produced bare integers on all 24.
Each difficulty includes 12 distinct correct answers. Six single-step
examples require addition and six require subtraction. Two-step
questions include three of each sign combination. No held-out signed
operand tuple or permutation entered the new arithmetic lessons.
Qwen generated a bare integer on 23 questions. Pythia and SmolLM2
reached the 96-token limit on all 24. The exact-format rule therefore
also measures instruction following.

The single-step total stayed at 10. There was one gain and one loss.
The two-step total rose from zero to four. The overall gain was 16.7
percentage points. The paired exact test gives p = 0.219. This small
sample supports a narrow result. The older register arithmetic set,
which includes different operations and larger numbers, stayed at 0/12.

## Executable Python

Each task asks for one complete function on integer lists with a 96-token
ceiling. Six withheld operation combinations cover changes to slices,
neighboring values and conditional replacements. Each has four output
forms. These 24 tasks are related. In the primary comparison Nano 3.1
submitted 22 functions that failed execution tests and two rejected
responses. The baseline submitted 23 that failed and one rejection.
Qwen passed eight, failed two and had 14 rejections. The sandbox allows
a restricted Python subset. Rejection can exclude valid alternative
implementations. Scores measure success under this contract.

All 24 reference functions passed. A [second oracle](../../evals/nano31_confirm.json)
derived from the instructions checked the same submissions on 64 more
lists each. Those tests changed no verdicts. The older filter and
transform functions remained at 13/24 with no lost successes.

### Wording sensitivity

After scoring, we held the model, function specifications and checks
fixed and varied the instructions. This [separate diagnostic](../../evals/nano31_wording.json)
uses the same 24 tasks. It cannot replace the primary score or establish
general programming ability.

| Functions correct /24 | Nano 3.0 | Nano 3.1 | Pythia | SmolLM2 | Raw Qwen |
|---|---:|---:|---:|---:|---:|
| Primary, unfamiliar wording | 0 | 0 | 0 | 0 | 8 |
| Familiar operation descriptions | 0 | 19 | 0 | 0 | 10 |
| Familiar operations and surrounding instructions | 0 | 21 | 0 | 0 | 9 |

For example, “Square each of the first three entries, or all if fewer”
failed in the original prompt. Under the same surrounding instructions,
“Select the first three entries, taking only available entries. For
each, square it” passed. The held-out operation combinations were absent
from training in all three variants. The familiar vocabulary and clause
order carried much of the gain. The phrasing changed which programs the
model produced, without any execution feedback or inference-time repair.

Every result in the table was unchanged when tested with the extra
64 lists. In both additional variants, 14 Qwen submissions fell outside
the grader's accepted subset. The table compares performance within that
contract. It does not show that Nano is generally stronger than Qwen.

## Public benchmark subsets

| Public first answers | Nano 3.0 | Nano 3.1 | Pythia 70M | SmolLM2 135M | Raw Qwen3.5 4B |
|---|---:|---:|---:|---:|---:|
| Compact RepoQA /25 | 0 | 0 | 0 | 0 | 25 |
| IFEval /26 | 1 | 1 | 0 | 3 | 22 |
| BFCL /20 | 0 | 0 | 0 | 0 | 13 |
| GSM8K /26 | 0 | 0 | 0 | 0 | 3 |
| HumanEval+ /18 | 0 | 0 | 0 | 0 | 13 |
| MBPP+ /18 | 0 | 0 | 0 | 1 | 15 |
| Polyglot /10 | 0 | 0 | 0 | 0 | 0 |
| **Total /143** | **1** | **1** | **0** | **4** | **91** |

The [historical replay](../../evals/nano31_regression.json) used the same
384-token ceiling. Only Nano 3.1 generated new answers for these items.
The earlier models' responses and 230 isolated verdicts were reusable
after verifying the cases, answers and grader identities. These are
subsets of the public benchmarks. No full-suite claim follows.

## Prior skills

| Previous checks | 3.0 | 3.1 | Gained | Lost |
|---|---:|---:|---:|---:|
| All generated responses including public /743 | 94 | 93 | 0 | 1 |
| Teacher-forced whole sequences /2,176 | 1,027 | 1,027 | 5 | 5 |
| 3.0 reading exact /80 | 9 | 9 | 0 | 0 |
| Same 80 ranked with leading space | 15 | 15 | 0 | 0 |
| Same 80 ranked without leading space | 19 | 19 | 0 | 0 |
| Earlier reading exact /120 | 18 | 18 | 0 | 0 |
| Same 120 ranked without leading space | 30 | 29 | 0 | 1 |
| 3.0 Python /24 | 13 | 13 | 0 | 0 |
| 3.0 reasoning /24 | 2 | 2 | 0 | 0 |

The [replay](../../evals/nano31_regression.json) covered 743 generated
answers including the public items. A direct comparison of the private
answer strings found 742 unchanged answers and one lost instruction
success, taking the total from 94 to 93.
Separately, both Nanos matched every token and the stop marker on 1,027
of 2,176 sequences when given the correct preceding tokens. Three lost
sequences involved formatting, one involved math and one involved code
implementation. Five other sequences improved. Three of the five had
been correct before 3.0. None of the 17 earlier generated-answer losses
from 2.9 to 3.0 were recovered.

The activation check used the prompt prefix only. It measured nonzero
weight on 46 of 2,176 sequences, including all five losses. The update
was inactive on every prior Python and reasoning item, and active on
all 24 fresh arithmetic prompts. Limited activation reduced interference
but did not eliminate it.

Across 331 held-out paragraphs and 36,217 targets, mean loss moved
from 6.5208394393 to 6.5208394410 nats per token. This is numerically
negligible and still misses the strict non-increase criterion. The
lost responses independently disqualify the checkpoint.

## Training and resources

The [recorded fit](fit.json) used 5,888 screened turns over six passes.
Of these, 3,840 were new lessons and 2,048 were rehearsal constraints.
The 2,208 updates supervised 210,984 new answer tokens including repeats
and stops. The mixed training objective fell from 1.413 to 0.276.
It combines several terms and does not estimate test accuracy.

| Development check | Frozen 3.0 | Constrained 3.1 | Full update |
|---|---:|---:|---:|
| Reading exact /80 | 15 | 15 | 7 |
| Reading ranking /80 | 24 | 24 | 19 |
| Code agreement /48 | 1 | 1 | 0 |
| Arithmetic agreement /48 | 1 | 1 | 1 |
| Rehearsal agreement /96 | 30 | 30 | 17 |

The last column forces the learned correction to supply the whole
distribution on development controls. The last three checks use
teacher-forced agreement. The predetermined constrained model supplied
all evaluation answers.

On an Apple M1 Max with 32 GiB, the 4,884,098 trainable parameters
added 18.6 MiB to 302.1 MiB of shared dependencies, 320.8 MiB total.
The six passes took 100.1 seconds excluding development checks, with
a peak MLX allocation of 1,375.9 MiB. Replay generated 3,886 tokens
including stops over 743 prompts in 69.09 seconds after loading.
Peak worker MLX allocation was 805.5 MiB. These are single-run MLX
measurements, excluding other processes and whole-system memory.

A second fit in temporary storage on the same Mac with MLX 0.33.0
reproduced the exact checkpoint SHA-256, example order, all six
reported loss values and development scores. Only the original
18.6 MiB update persists. A clean Git archive without local weights or
private answers passed all 62 Nano 3.0 and 3.1 tests and printed the
same comparison.

## Independent CLI check

A source-blind reviewer tested the checkpoint on macOS 27.0.1 arm64
with Python 3.11.17. Verification and the aggregate report worked.
The CLI rejected whitespace-only requests and limits outside 1–384.
All six generation commands completed. Only one answer met its
request. These observations are separate from the frozen comparisons.

- The model gave 29 for six trays of eight rolls with 19 sold.
- On two questions about keys it answered “solar” and “silver key
  opens”. The second included the correct metal with extra text.
- When the departure times of two trains were exchanged, the model
  picked the other train's time twice.
- The requested function was to preserve the order of positive
  numbers. It changed the function name and reversed the list.
  The reviewer assessed the text without executing the program.

## Next experiment

Train on several independently worded descriptions of each verified
operation. Hold out entire phrasing families as well as new functions.
For reading, use natural paired questions with annotated evidence
spans across different relationships, sentence orders and distractors.
Check that the answer follows a changed fact and that the model can
distinguish two questions about the same text. Keep measuring lost
answers individually. Broaden the rehearsal examples with independently
verified formatting and instruction contrasts before another larger run.
