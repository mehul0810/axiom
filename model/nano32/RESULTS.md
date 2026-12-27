# Nano 3.2 results

[Training and reproduction](README.md) · [First plan](PLAN.md) ·
[Retention plan](RECOVERY.md) · [Initial evidence](../../evals/nano32_report.json) ·
[Confirmation evidence](../../evals/nano32_confirmation.json)

## Decision

**Keep the installed model.** Neither candidate passed all the
requirements. On new passages 3.2r ranked five more answers correctly
than 3.1. It produced only two more correct free answers, and that
difference is uncertain. It retained all previously successful generated
answers on the historical replay but lost two logic sequences. Neither
candidate solved a new function under both unfamiliar instructions.

The second experiment is a response to the first failure. It uses fresh
reading items and a second pair of coding instructions. Compare each
against 3.1 on its own packet. The historical controls are familiar.
They measure retention and cannot establish generalization.

## Public benchmarks

| Correct | 3.1 | 3.2 | 3.2r | Pythia 70M | SmolLM2 135M | Raw Qwen3.5 4B |
|---|---:|---:|---:|---:|---:|---:|
| Compact RepoQA /25 | 0 | 0 | 0 | 0 | 0 | 25 |
| IFEval /26 | 1 | 0 | 1 | 0 | 3 | 22 |
| BFCL /20 | 0 | 0 | 0 | 0 | 0 | 13 |
| GSM8K /26 | 0 | 0 | 0 | 0 | 0 | 3 |
| HumanEval+ /18 | 0 | 0 | 0 | 0 | 0 | 13 |
| MBPP+ /18 | 0 | 0 | 0 | 0 | 1 | 15 |
| Polyglot /10 | 0 | 0 | 0 | 0 | 0 | 0 |
| **Total /143** | 1 | 0 | 1 | 0 | 4 | 91 |

These are the same seven public subsets used for the previous releases,
with a 384-token ceiling. Both new checkpoints generated fresh answers.
The evaluator rechecked item and grader fingerprints before reusing the
sealed 3.1 and peer submissions. The [first replay](../../evals/nano32_regression.json)
and [second replay](../../evals/nano32_confirm_regression.json) record
the executed and reused verdicts. These subsets do not give full-suite
scores.

## Unseen reading and instruction transfer

Each model answered the fresh reading and Python prompts using greedy
decoding and a 2,048-token context. The Nanos used their own tokenizer and
role markers. The Pythia 70M and SmolLM2 135M base models ran in FP16
with plain text. Raw Qwen3.5 4B used the pinned 4-bit weights, chat
formatting and thinking disabled. None of those models supplied training
labels. The models differ in size, training and prompt interface.

### Initial trial

| Correct | 3.1 | 3.2 | Pythia 70M | SmolLM2 135M | Raw Qwen3.5 4B |
|---|---:|---:|---:|---:|---:|
| Exact free answers /80 | 14 | 16 | 0 | 0 | 58 |
| Both answers correct /40 | 2 | 3 | 0 | 0 | 26 |
| Ranked with passage /80 | 25 | 26 | 20 | 20 | 62 |
| Ranked without passage /80 | 20 | 20 | 18 | 19 | 23 |
| Contract /24 | 0 | 0 | 0 | 0 | 24 |
| Request /24 | 0 | 1 | 0 | 0 | 24 |
| Python under both styles /24 | 0 | 0 | 0 | 0 | 24 |

On [40 unseen stories](../../evals/nano32_blind.py) the initial update
gained two answers and lost none. Both gains were on question-first
items that changed facts. The improvement was 2.5 percentage points,
with a 95% paired interval of 0 to 7.5 points. It solved both questions
on one additional story. The lower bound missed the strict reading
requirement. Its [activation check](../../evals/nano32_activity.json)
found a nonzero correction on just three of the 80 prompts.

The [coding checks](../../evals/nano32_tasks.json) found one success
under a conversational request and none under a compact contract.
The new block activated on all 24 conversational prompts and none of
the contracts. It also activated on all 48 familiar coding prompts
from 3.1 and all 24 older coding prompts from 3.0. In those settings
it often produced an unrelated multiplication and shift.
All 34 lost whole-sequence matches were on prompts where the correction
was active. Freezing parent weights alone failed to preserve behavior.

### Retention trial

| Correct | 3.1 | 3.2r | Pythia 70M | SmolLM2 135M | Raw Qwen3.5 4B |
|---|---:|---:|---:|---:|---:|
| Exact free answers /80 | 12 | 14 | 0 | 0 | 60 |
| Both answers correct /40 | 2 | 3 | 0 | 0 | 24 |
| Ranked with passage /80 | 22 | 27 | 16 | 27 | 63 |
| Ranked without passage /80 | 19 | 12 | 22 | 23 | 19 |
| Specification /24 | 0 | 0 | 0 | 0 | 18 |
| Email /24 | 0 | 0 | 0 | 0 | 24 |
| Python under both styles /24 | 0 | 0 | 0 | 0 | 18 |

On the [second 40 stories](../../evals/nano32_confirm_blind.py),
3.2r gained three correct free answers and lost one relative to 3.1.
The net change was +2.5 percentage points, with a 95% paired interval
of −2.5 to +8.75. Both models produced answers outside the four
mentions on 36 of 80 questions. Out of 20 questions per skill, 3.2r
answered 7 inferential, 3 literal, 3 relational and 1 temporal question
correctly. It solved one more complete pair than 3.1.

Ranking improved by 6.25 points, with a paired interval of +1.25 to
+12.5. The model ranked both answers correctly on 6 stories, up from 3.
Ranking without a passage fell from 19 to 12 correct. The larger
with-versus-without gap therefore partly reflects worse control scores.
These secondary results are exploratory. The primary free-answer
interval still includes zero.

The [activation diagnostic](../../evals/nano32_confirm_activity.json)
explains the lack of change on passage-first prompts. The neural score
proposed 37 changes there, but the support rule allowed none. It allowed
17 of 40 question-first prompts. Across the 48 familiar-wording
coding checks, the support rule blocked all 40 proposed changes.
The other eight fell below the neural threshold. The correction
stayed inactive on all 48, protecting previously correct functions.
The correction was active on all 24 new email-style requests and
inactive on all 24 specifications. Neither style produced a passing function.
Of all 48 [new submissions](../../evals/nano32_confirm_tasks.json),
41 were rejected and 7 failed the tests. The model still has trouble
expressing the requested operation as an admissible function.

### Same questions with familiar instructions

After the main evaluations, a [paired diagnostic](../../evals/nano32_phrasing.json)
reused the 80 confirmation passages, questions and answers. It changed
only the surrounding instruction and line breaks, preserving the order
of question and passage. Both models used greedy decoding without
choices. The [diagnostic](../../evals/nano32_phrasing.py) did not
change weights, thresholds or the primary comparison.

| Free answers | Unfamiliar /80 | Familiar /80 | Gains | Losses | Complete pairs before and after |
|---|---:|---:|---:|---:|---:|
| 3.1 | 12 | 13 | 7 | 6 | 2 to 1 |
| 3.2r | 14 | 23 | 15 | 6 | 3 to 5 |

The 3.2r improvement under familiar wording was +11.25 percentage
points with a paired 95% interval of −1.25 to +23.75. The update
became active on 29 additional questions. These accounted for nine
gains and two losses. The result suggests sensitivity to phrasing,
with considerable uncertainty. Even in the familiar format, 3.2r
solved both questions on just 5 of 40 stories.

### Reading breakdown

| Trial | Slice | 3.1 /40 | Trial /40 | 95% paired change (pp) |
|---|---:|---:|---:|---:|
| 3.2 | passage first | 5 | 5 | 0.0 to 0.0 |
| 3.2 | question first | 9 | 11 | 0.0 to 15.0 |
| 3.2 | facts | 10 | 12 | 0.0 to 15.0 |
| 3.2 | question | 4 | 4 | 0.0 to 0.0 |
| 3.2r | passage first | 5 | 5 | 0.0 to 0.0 |
| 3.2r | question first | 7 | 9 | -5.0 to 17.5 |
| 3.2r | facts | 4 | 6 | 0.0 to 15.0 |
| 3.2r | question | 8 | 8 | -7.5 to 7.5 |

Each style has 20 two-question stories, with distinct stories per
style. Style differences also reflect the stories assigned to each.
The change categories cut across those same 40 stories. A fact swap
keeps the question fixed. A question change keeps the text fixed.
The intervals resample complete pairs 10,000 times. Each reading
packet has ten pairs per skill across literal, relational, temporal
and inferential questions. The full [first](../../evals/nano32_reading.json)
and [second](../../evals/nano32_confirm_read.json) reports retain
those subdivisions.

The models generated free answers without choices, with a 32-token
ceiling. Scoring ignores only outer whitespace. A separate diagnostic
ranks four answers by mean token log probability with or without the
passage. Nano rankings
use a leading space. Alternative token boundaries are also checked
for regressions. Rankings cannot substitute for a correct free answer.

### Coding protocol

Both studies held back six combinations of multiplier and signed
shift, each with four result forms. Every one of those 24 functions was
requested twice per trial with a 96-token ceiling. The primary measure
counts a function only when both responses pass ten tests independently.
No failed answer is repaired. The isolated grader can reject otherwise
valid implementations outside its supported Python subset.

The [second packet](../../evals/nano32_confirm_code.py) changes both
instructions for the same withheld computations. It tests new wording
on known operations. It does not establish general programming ability.
The [first](../../evals/nano32_code_cases.py) and second packets each
include 48 positive controls for new prompts and 168 for earlier tasks,
including the original and extended test inputs.

## Retention

| Prior check | 3.1 | 3.2 | 3.2 lost | 3.2r | 3.2r lost |
|---|---:|---:|---:|---:|---:|
| Generated /743 | 93 | 87 | 6 | 94 | 0 |
| Complete sequences /2,176 | 1027 | 993 | 34 | 1025 | 2 |
| Reading exact /328 | 51 | 51 | 0 | 51 | 0 |
| Reading ranked /328 | 87 | 87 | 0 | 87 | 0 |
| 3.0 Python /24 | 13 | 0 | 13 | 13 | 0 |
| 3.0 reasoning /24 | 2 | 2 | 0 | 2 | 0 |
| 3.1 arithmetic /24 | 14 | 14 | 0 | 14 | 0 |
| 3.1 Python /24 | 0 | 0 | 0 | 0 | 0 |
| Known operations /24 | 19 | 0 | 19 | 19 | 0 |
| Known instructions /24 | 21 | 0 | 21 | 21 | 0 |

The first trial lost six generated answers and 34 complete sequences.
The second preserved every generated success and gained one language
answer in the historical confirmation set. It lost two familiar logic
sequences. Both were among the three sequence prompts on which the
correction remained active. Per-token loss on 36,217 prose targets
across 331 paragraphs stayed at 6.520839 for both trials and 3.1.

The historical set of 743 generated answers includes the 143 public
items. The 2,176 teacher-forced sequences require every target token
including the end marker to match given the correct prefix. The
328 reading tasks retain their original scoring conventions. The
familiar-operation and familiar-prompt checks reuse the 24 functions
from 3.1. Additional input checks reuse those same submissions. Avoid
summing the overlaps. The comparison protects 3.1 successes. Older
skills that 3.1 had already lost are outside that claim.

## Resources and evidence

| Measurement | 3.2 | 3.2r |
|---|---:|---:|
| Updates | 3888 | 6360 |
| Targets including end markers | 506,528 | 1,320,960 |
| Training seconds | 51.1 | 89.5 |
| Peak training MLX MiB | 1330.6 | 921.9 |
| Added bytes including support | 3,118,076 | 5,215,356 |
| Replay tokens | 4190 | 3885 |
| Replay seconds | 67.0 | 71.0 |
| Peak replay MLX MiB | 809.3 | 811.3 |

Both fits reproduced their exact weights and update order on the
training Mac. The second run also reproduced the signed support table.
The training timer covers optimizer steps on the local Apple Silicon
Mac. The historical generation timer includes the actual token count
with stop tokens. MLX peak allocation excludes other processes and
is not a system memory measurement. Both checkpoints share the same
336,340,864 bytes of parent weights. Only aggregate evidence and
source files are in Git. Models, the signed support table, private
training inputs and model responses remain local.

## Next experiment

Test whether the model learns the relation between question and
passage before expanding parameter count. Split by passage, author
and instruction family. Use a separate development set to compare
the same question across unseen phrasings, including passages where
the question comes last. Train on the difference between the right
span and a plausible distractor from the same passage. Include
independently generated logic examples as protected rehearsal.
Use fresh stories for the final check. Keep the current reading,
coding and item-level retention gates.
