# Nano 3.4 results

**Keep the installed model unchanged.** Neither checkpoint meets
the [original acceptance criteria](PLAN.md). Both matched 3.3 on
the new stories, reasoning questions and seven public subsets.
The corrective checkpoint solved seven Python specifications,
but none under the alternate wording. Both lost previously
correct answers or sequences.

[Run locally](README.md) · [3.4 report](../../evals/nano34_report.json) ·
[3.4r report](../../evals/nano34_recovery_report.json) ·
[3.3 parent](../nano33/RESULTS.md)

3.4 and 3.4r are separate experiments over the same frozen 3.3
checkpoint. 3.4 uses a new transformer. 3.4r uses a word scorer
and constrained Python layouts. The comparison evaluates each
candidate against 3.3. No external model runs inside Nano.

## Seven public benchmark subsets

| Correct | Nano 3.3 | Nano 3.4 | Nano 3.4r | Pythia 70M | SmolLM2 135M | Raw Qwen3.5 4B |
|---|---:|---:|---:|---:|---:|---:|
| Compact RepoQA /25 | 0 | 0 | 0 | 0 | 0 | 25 |
| IFEval /26 | 1 | 1 | 1 | 0 | 3 | 22 |
| BFCL /20 | 0 | 0 | 0 | 0 | 0 | 13 |
| GSM8K /26 | 0 | 0 | 0 | 0 | 0 | 3 |
| HumanEval+ /18 | 0 | 0 | 0 | 0 | 0 | 13 |
| MBPP+ /18 | 0 | 0 | 0 | 0 | 1 | 15 |
| Polyglot /10 | 0 | 0 | 0 | 0 | 0 | 0 |
| Total /143 | 1 | 1 | 1 | 0 | 4 | 91 |

The tasks are fixed subsets, so the total describes these 143
items only. [3.4 replay](../../evals/nano34_regression.json)
and [3.4r replay](../../evals/nano34_recovery_regression.json)
generated new Nano answers and verified previously saved 3.3 and
peer answers on the same prompts. The public generation limit was
384 tokens. All 230 public execution verdicts per comparison matched
existing submissions and were reused.

All models used greedy decoding within 2,048 tokens. Nano used its
own role markers. Pythia 70M and SmolLM2 135M were FP16 base
models with plain-text prompts. Raw Qwen3.5 4B used its 4-bit chat
checkpoint with thinking disabled. Model size, training history and
prompt formatting differ.

## Independent reading and reasoning

| Correct | Nano 3.3 | Nano 3.4 | Nano 3.4r | Pythia 70M | SmolLM2 135M | Raw Qwen3.5 4B |
|---|---:|---:|---:|---:|---:|---:|
| Primary free answers /80 | 12 | 12 | 12 | 0 | 0 | 52 |
| Complete stories /40 | 2 | 2 | 2 | 0 | 0 | 19 |
| Literal /20 | 5 | 5 | 5 | 0 | 0 | 18 |
| Relation /20 | 3 | 3 | 3 | 0 | 0 | 11 |
| Time order /20 | 1 | 1 | 1 | 0 | 0 | 12 |
| Inference /20 | 3 | 3 | 3 | 0 | 0 | 11 |
| Reasoning subtotal /60 | 7 | 7 | 7 | 0 | 0 | 34 |
| Alternate wording /80 | 11 | 11 | 11 | 0 | 0 | 51 |
| Same item under both wordings /80 | 9 | 9 | 9 | 0 | 0 | 43 |
| Complete stories under both /40 | 2 | 2 | 2 | 0 | 0 | 16 |
| Question first /80 | 13 | 13 | 13 | 0 | 0 | 50 |
| Passage first /80 | 10 | 10 | 10 | 0 | 0 | 53 |
| Primary ranking with passage /80 | 19 | 19 | 19 | 16 | 19 | 56 |
| Primary ranking without passage /80 | 12 | 12 | 12 | 12 | 20 | 22 |

The [independent set](../../evals/nano34_blind.py) contains 40 new
stories with two questions each. In 20 stories the question changes.
In 20 the facts change. Each type has ten question-first and ten
passage-first stories. The second run reverses the instruction layout
on those same stories. The reasoning subtotal includes relation,
time order and inference. Complete stories require both answers.

[The first comparison](../../evals/nano34_reading.json) collected new
answers from all five models. [The second](../../evals/nano34_recovery_reading.json)
generated the 3.4r responses and verified the same four control runs.
This gives a paired comparison on a single test panel. Both models
saw only the prompts for free generation. The scorer trims whitespace
and requires an exact match within 32 tokens. Four-choice likelihoods
with and without the text are separate diagnostics. Intervals use
10,000 bootstrap samples of whole stories.

3.4 matched 3.3 on every primary free-answer decision. Supplying
the passage helped 3.4 rank 14 items and hurt on seven, a net
8.75 percentage points with a 95% interval from −1.25 to 18.75.

3.4r also had zero primary gains or losses against 3.3, with a
paired 95% interval of 0 to 0 percentage points on this panel.
Its passage comparison matched 3.4. Neither cleared the required
positive lower bound. Identical observed outcomes on this panel
do not establish equal performance on other populations.

The [3.4 encoder](../../evals/nano34_diagnostic.json) favored
preserving the old answer on 77 primary questions and reporting
missing evidence on three. Its strongest source position was
correct on 17 questions. Only five of those answers were correct.
Two response strings changed and neither gained credit.

The [3.4r diagnostic](../../evals/nano34_recovery_diagnostic.json)
found the target word among the candidates on every primary item.
The scorer preferred it on only 6/80. None of the six cleared the
confidence threshold. The update made zero primary proposals and
one incorrect proposal on the alternate wording. Lowering the
threshold alone would expose more selection errors.

The 38 earlier reading gains were concentrated in one structured
set. Accuracy there went from 10 to 42 out of 48. On the other
520 earlier prompts the net gain was six. This distribution helps
explain why aggregate gains on old prompts overstated transfer.

## Fixed Python exercises

| Correct | Nano 3.3 | Nano 3.4 | Nano 3.4r | Pythia 70M | SmolLM2 135M | Raw Qwen3.5 4B |
|---|---:|---:|---:|---:|---:|---:|
| Specification /24 | 0 | 0 | 7 | 0 | 0 | 18 |
| Email /24 | 0 | 0 | 0 | 0 | 0 | 24 |
| Both versions /24 | 0 | 0 | 0 | 0 | 0 | 18 |

The [same 24 functions](../../evals/nano34_tasks.json) were used
in prior versions. Each task had two descriptions and a 96-token
limit. The [restricted grader](../../evals/nano30_tasks.py) accepts
whole functions without repairs. Seven responses from 3.3 reached
execution and all failed. With 3.4, 31 reached execution and all
failed. [3.4r](../../evals/nano34_recovery_tasks.json) passed 7,
failed 18 and had 23 rejected before execution.

The corrective model proposed a program for all 24 specifications
and none of the emails. None of the 24 reference strings fit its
four fixed token layouts exactly. Equivalent Python can use
different syntax, which explains why execution matters here.
The 7 passes show a gain under one instruction. Requiring a
correct solution to the same problem under both descriptions
removes that gain.

For the current and earlier program checks combined, 3.4 reused
191 matching implementation verdicts and graded 25 changed outputs.
3.4r reused 180 and graded 36. Recounts check the saved verdicts
without executing submissions again.

## Retention against Nano 3.3

Counts in parentheses give individual gains and losses against
the frozen parent. The rows overlap and should not be added.

| Check | 3.3 | 3.4 | 3.4r |
|---|---:|---:|---:|
| Generated answers including public /743 | 98 | 98 (+0, −0) | 106 (+14, −6) |
| Whole sequences /2,176 | 1,017 | 1,016 (+0, −1) | 1,016 (+0, −1) |
| Earlier free answers /568 | 90 | 90 (+0, −0) | 128 (+38, −0) |
| Earlier ranked answers /568 | 166 | 166 (+0, −0) | 193 (+27, −0) |
| Familiar reading instructions /80 | 25 | 25 (+0, −0) | 25 (+0, −0) |
| Earlier coding /24 | 13 | 13 (+0, −0) | 13 (+0, −0) |
| Earlier arithmetic /24 | 14 | 14 (+0, −0) | 14 (+0, −0) |
| Familiar operations /24 | 19 | 19 (+0, −0) | 17 (+0, −2) |
| Familiar programming instructions /24 | 21 | 21 (+0, −0) | 17 (+0, −4) |

The 743 items include the 143 public tasks. Some older partitions
lack peer answers. All six generated losses for 3.4r occurred in
the 160-item older set, where six gains left its score at 24/160.
It lost two operations and four instructions in the earlier
exercise checks. Those exercises also have repeated variants.
The first trial preserved all 13 exercise controls. Neither trial
recovered the three generated answers or eight sequences lost by
3.3, or the two earlier missing logic cases.

A whole sequence requires every target token and the stop marker
given the correct prefix. The two models lost different prior
successes. 3.4 missed a familiar implementation sequence and 3.4r
missed one from the earlier set. Mean loss over 36,217 tokens
in 331 paragraphs was 6.5208394376 for 3.3, 6.5208394393 for 3.4
and 6.5208394410 for 3.4r. These differences are too small for a
practical degradation claim. Both still fail the literal no-increase
criterion. The individual losses alone prevent adoption.

## What changed in development

The [first fit](fit.json) trained a shared transformer on 38,010
screened prompts per pass. Of these, 7,840 descriptions cover 392
distinct Python programs, and 2,508 questions ask for a word after
a unique quotation in natural prose. The other tasks use paired
stories, missing facts and prior prompts for rehearsal. A total of
139 groups failed admission. All 424 training and development
functions passed ten independent checks each. Pythia, SmolLM2 and Qwen
supplied no labels, weights or answers for training. Nano 3.3 provided
the frozen weights and the baseline for calibration.

On the [first development run](../../evals/nano34_development.json)
the model said `unknown` on 188 of 192 answerable two-step cases.
It solved no development programs. We kept this checkpoint and fit
[one corrective trial](RECOVERY.md) on the original 3.3 parent and
the same training data. Neither trial trained on development labels.
We froze the second model and its threshold before opening the
first trial's public, historical or independent reading scores.

| Development measure | Nano 3.3 | Nano 3.4 | Nano 3.4r |
|---|---:|---:|---:|
| Direct answers /192 | 49 | 49 | 65 |
| Two-step answers /192 | 26 | 1 | 86 |
| Combined /384 | 75 | 50 | 151 |
| Both members of a pair /192 | 4 | 3 | 41 |
| Without passage /384 | 0 | 0 | 0 |
| Correct abstentions when evidence was missing /192 | 0 | 176 | 110 |
| Unwarranted abstentions on two-step questions /192 | 0 | 188 | 0 |
| Python requests passed /96 | 0 | 0 | 44 |
| Programs passed in all three styles /32 | 0 | 0 | 8 |

[3.4r development](../../evals/nano34_recovery_development.json)
shows a tradeoff. The model answered more two-step questions
and missed more cases where a fact was absent than the first trial.
The 384 controls without a passage contain 91 distinct prompts.
[The coding test](../../evals/nano34_recovery_code_dev.json) holds
out eight combinations of two numeric parameters across four output
modes. Each program appears under three new instructions. Passes
fell from 24/32 in the first style to 12 and 8 in the others.
All 96 reference responses fit the learned layouts. All 96 outputs
reached execution, and 52 failed. These are observed development
results within a limited family.

The reader's unfiltered word proposal was correct on all 512
calibration items. Nano 3.3 matched 79 full targets under teacher
forcing. The other 433 items set the 3.4r threshold of 0.8593315.
These examples help fit the decision, so the perfect proposal
score says little about new stories.

## Reproduction and local cost

Each update uses the same frozen Nano 3.3 parent. Training and
inference ran on an Apple M1 Max Mac with 32 GB, Python 3.11.17,
MLX 0.33.0 and NumPy 2.4.6. The transformer used seed 3401, batches
of 32, eight passes and 9,504 updates. It learned from 166,160
word positions and 1,631,360 output tokens including stops.
Average training loss fell from 1.4369 to 0.4076. 3.4r used CPU
regression and a small word scorer with seed 3441.

| Local measurement | 3.4 | 3.4r |
|---|---:|---:|
| Trained parameters including calibration | 830,390 | 44,722 |
| Total parameters | 77,370,339 | 76,584,671 |
| New weight file including embedded metadata | 3,324,692 bytes | 394,383 bytes |
| Shared parent files | 344,659,300 bytes | Same files |
| Main fit loop | 162.2 s | 6.7 s |
| Peak MLX allocation during training | 1,132.1 MiB | CPU fit, unmeasured |
| Tokens generated in replay including stops | 3,854 | 3,877 |
| Replay generation time | 80.4 s | 84.6 s |
| Peak replay MLX allocation | 979.5 MiB | 815.4 MiB |

Fit timers exclude admission, calibration and evaluation.
The CPU timer includes feature construction. The MLX counters
exclude application and CPU memory. Replay used 743 identical
prompts. Generation lengths differ.

On the same Mac the second 3.4 fit reproduced the weight file,
supervision counts, loss curve, calibration and update order. The
CPU refit for 3.4r also reproduced the exact stored weights. The
standard local suite completed with 32 skips. All 55 focused Nano
3.4 tests passed, as did all five execution fixtures.

The [commands](README.md) distinguish reading committed aggregates
from a local recount. Each sealed report was recalculated from local
first responses and stored verdicts. The Git checkout contains
manifests, code and aggregate scores. The weights, training files
and model responses remain on the training Mac.

## Independent CLI check

A reviewer used the command-line interfaces without reading the
implementation on macOS 27.0.1, arm64, Python 3.11.17. Both
checkpoint checks, help screens and aggregate reports succeeded.
Both programs rejected empty prompts with exit code 2.

On four separate prompts, 3.4 answered `amber` twice when the
gate and door colors swapped. 3.4r gave the two correct gate
colors in order. Both returned `blue bag` when the instruction
required the color alone. Both named the requested `double_odds`
function `double_odool`. The reviewer did not execute that code.
These spot checks are separate from all benchmark totals.

## Next test

Before another large fit, measure source-word selection on new
natural paragraphs with independently written questions, plausible
distractors and explicit answer spans. Require holdout progress
before adding a confidence override. For code, pair equivalent
requests from different authors, hold out whole operation families
and require execution under both phrasings. Protect earlier successes
at the item level throughout. Keep the current 40 stories for
regression checks and use a new blind panel for confirmation.
