# Axiom Nano 2.6 results

**Keep the installed model unchanged.** The guarded preview preserved all
measured 2.5 successes in replay. The standalone update lost earlier skills.
The first integrated trial regressed on math and instruction following.
Keep the original and the repair separate when comparing progress.

## Same public sample

Counts are correct first answers. The guarded column is a post-trial
replay of the earlier decisions under the restored protection. Raw Nano
uses only generator weights. Integrated Nano uses the retained model with
its routing and reading components. Qwen3.5-4B 4-bit runs without tools
or thinking. These are 143 selected local examples, not full leaderboard
scores. The primary run used the pinned public Qwen answers from 2.5.

| Public sample | Nano 2.5 | 2.6 first trial | 2.6 guarded | Raw Nano 2.5 | Raw Nano 2.6 | Raw Qwen |
|---|---:|---:|---:|---:|---:|---:|
| Compact RepoQA /25 | 22 | 22 | 22 | 0 | 0 | 25 |
| IFEval /26 | 0 | 0 | 0 | 0 | 0 | 22 |
| BFCL /20 | 12 | 12 | 12 | 0 | 0 | 13 |
| GSM8K /26 | 1 | 0 | 1 | 0 | 0 | 3 |
| HumanEval+ /18 | 6 | 6 | 6 | 1 | 0 | 13 |
| MBPP+ /18 | 7 | 7 | 7 | 0 | 0 | 15 |
| Polyglot /10 | 0 | 0 | 0 | 0 | 0 | 0 |
| **Total /143** | **48** | **47** | **48** | **1** | **0** | **91** |

## First-use evaluation and exposed replay

The original [first record](../../evals/nano26_first.json) preceded
[grading](../../evals/nano26_results.json). All models used native prompts,
greedy generation, a 2,048-token context and a 384-token output budget.
The original 400 questions and the separately authored 80-question
[confirmation](../../evals/nano26_confirmation.json) were new to the
first trial. Both were exposed by the time of the
[guarded replay](../../evals/nano26_recovery.json). They cannot establish
independent transfer of the repair.

| Group | Nano 2.5 | 2.6 first trial | 2.6 guarded | Raw Nano 2.5 | Raw Nano 2.6 | Raw Qwen |
|---|---:|---:|---:|---:|---:|---:|
| Reading /200 | 41 | 44 | 42 | 10 | 11 | 162 |
| Instructions /100 | 4 | 3 | 4 | 1 | 0 | 40 |
| Python /100 | 0 | 0 | 0 | 0 | 0 | 78 |
| **Total /400** | **45** | **47** | **46** | **11** | **11** | **280** |
| Both answers correct /200 pairs | 5 | 6 | 6 | 0 | 0 | 114 |
| Second reading set /80 | 13 | 16 | 15 | 6 | 5 | 72 |
| Second set complete pairs /40 | 3 | 3 | 3 | 0 | 0 | 32 |

The original integrated result gained three reading answers and lost one
instruction answer. Its overall change was +0.5 percentage points, with
a descriptive paired bootstrap 95% interval of −0.5 to +1.5 points and a
two-sided sign-test p of 0.625. Questions in each pair share evidence.
We resample pairs and count net changes by pair. These interval estimates
describe this sample only. Tests are unadjusted. Three additional answers
on the second reading set did not improve complete pairs (p = 0.25 for
net answer changes within pairs, three favorable and zero adverse).
The number of complete pairs stayed at three. No reliable broad gain was
established.

Pooling both value groups, the integrated 2.6 trial scored 29/100 on
straightforward questions and 15/100 on indirect ones. The corresponding
2.5 scores were 28 and 13. Qwen scored 97 and 65. The raw Nano generators
did slightly better on indirect questions. Wording and value groups are
author judgments. We do not know their frequency in earlier training.

## What the protection fixed

* Across 6,029 historical decisions, the initial reader proposed 540
  answers and changed 180. It gained 29 and lost 71. All losses displaced
  replies containing digits. On arithmetic it could copy a given number
  instead of retaining the calculated answer. The GSM8K loss was one
  of these 71. The public cases overlap the historical check.
* The [repair](RECOVERY.md) reapplied the existing protection. Only two
  changes survived, with one gain, zero losses and zero unresolved grades.
  This preserves 2.5 on these checks. Neither trial recovered the 11
  inherited losses against the earlier protected path. The replay checks
  proposals and reuses unchanged decisions. It does not claim 6,029 new
  generations.
* Raw 2.6 matched 2.5 at 1,057/2,176 teacher-forced historical sequences,
  with 51 losses and 51 gains. Against the pre-update generator
  (1,058/2,176), it gained 14 and lost 15. On the 400 first answers it
  exchanged six gains for six losses against raw 2.5. No raw update
  qualified for replacement.

The [training report](TRAINING.md) explains selection, earlier skill
checks and why the large data experiment was stopped. The guarded preview
uses the existing generator with the new reader. It never silently routes
to the failed generator update.

## Independent check after the repair

An independent author wrote [120 new questions](../../evals/freshguard26.py).
A separate reviewer checked the 72 literal answers, eight missing facts
and 40 calculations. These cases were new to the guarded preview. The
[first record](../../evals/nano26_guard_first.json) and
[scored comparison](../../evals/nano26_guard_check.json) are separate from
the exposed replay. Each computation required a digits-only answer.

| Group | Nano 2.5 | 2.6 guarded | Raw Nano 2.5 | Raw Nano 2.6 | Raw Qwen |
|---|---:|---:|---:|---:|---:|
| Reading /80 | 19 | 19 | 8 | 6 | 62 |
| Computation /40 | 2 | 2 | 0 | 0 | 3 |
| **Total /120** | **21** | **21** | **8** | **6** | **65** |
| Both correct /60 pairs | 2 | 2 | 0 | 1 | 26 |

The guarded preview had zero gains and zero losses against 2.5. The
original integrated trial would have scored 24/120. The protection
changed eight reading answers and four computation answers compared with
that trial. It discarded three correct reading answers and made no net
change on computation. This is a cost of the protection. The new cases
do not show an improvement in math or generalization.

## Verification and next decision

On macOS 27.0.1 arm64, Python 3.11.17 and MLX 0.33, the project checks
completed with 1,281 core tests run (32 skipped), five Qwen tests,
50 image checks and all five execution fixtures passing. The primary
evaluation reused 620 distinct isolated verdicts for 876 model-specific
submissions, sharing only identical code for an identical case and grader.
The original, confirmation, recovery and independent recounts use the
saved responses. Model files and replies stay private.

An independent CLI check verified the guarded manifest and observed
correct answers on an arithmetic example and a location question. On a
missing-color question it returned the word “color”. The raw model also
answered “Aqua” when a separate note explicitly supplied “green”. These
are informal checks outside the tables.

Do not spend the larger training budget on additional copies of these
scenes. The next experiment needs a reviewed source of diverse natural
explanations and a development split that distinguishes copying a value
from calculating one. Test both skills in matched pairs with the same
numbers and different requested operations. Keep the next hidden set
separate. Require better standalone first answers and complete pairs
with zero lost earlier successes before integrating a new generator.
