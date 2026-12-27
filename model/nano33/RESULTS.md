# Nano 3.3 results

[How to run](README.md) · [Plan fixed before training](PLAN.md) ·
[Verified comparison](../../evals/nano33_report.json) ·
[Post-training diagnostics](../../evals/nano33_diagnostic.json)

**Keep the installed model unchanged.** Nano 3.3 answered 9 of 80
unseen questions correctly against 7 for 3.2r. The uncertainty
interval includes zero. Both solved just one complete story out of
40. The new reader improved some rankings, but the public score
stayed at 1/143 and earlier successes were lost. Four requirements
failed, covering reading confidence, complete stories, coding under
both instructions and preservation of prior skills.

3.2r is the retention experiment from [Nano 3.2](../nano32/RESULTS.md).
It is the frozen parent and comparison checkpoint here. It also did
not qualify for installation.

## Seven public subsets

| Correct | Nano 3.2r | Nano 3.3 | Pythia 70M | SmolLM2 135M | Raw Qwen3.5 4B |
|---|---:|---:|---:|---:|---:|
| Compact RepoQA /25 | 0 | 0 | 0 | 0 | 25 |
| IFEval /26 | 1 | 1 | 0 | 3 | 22 |
| BFCL /20 | 0 | 0 | 0 | 0 | 13 |
| GSM8K /26 | 0 | 0 | 0 | 0 | 3 |
| HumanEval+ /18 | 0 | 0 | 0 | 0 | 13 |
| MBPP+ /18 | 0 | 0 | 0 | 1 | 15 |
| Polyglot /10 | 0 | 0 | 0 | 0 | 0 |
| **Total /143** | **1** | **1** | **0** | **4** | **91** |

These are fixed public subsets. They do not estimate a full leaderboard
score. The [replay](../../evals/nano33_regression.json) generated new
3.3 responses and reused the verified previous submissions from the
other four models. It checked the same tasks, 384-token ceiling and
grader identities. All 230 execution verdicts across the five models
matched saved evidence and could be reused.

All five models used greedy decoding with a 2,048-token context.
Nano used its own role markers. Pythia and SmolLM2 were FP16 base
models with plain-text prompts. Raw Qwen used the 4-bit checkpoint
with its chat format and thinking disabled. These comparisons involve
models of different sizes, training histories and prompt interfaces.

## Unseen reading

| Correct | Nano 3.2r | Nano 3.3 | Pythia 70M | SmolLM2 135M | Raw Qwen3.5 4B |
|---|---:|---:|---:|---:|---:|
| Primary free answers /80 | 7 | 9 | 0 | 0 | 39 |
| Both answers on a story /40 | 1 | 1 | 0 | 0 | 13 |
| Reversed instruction style /80 | 8 | 11 | 0 | 0 | 43 |
| Same question right under both styles /80 | 5 | 7 | 0 | 0 | 23 |
| Both answers under both styles /40 | 0 | 0 | 0 | 0 | 6 |
| Question first /80 | 7 | 10 | 0 | 0 | 26 |
| Passage first /80 | 8 | 10 | 0 | 0 | 56 |
| Primary ranked with passage /80 | 15 | 19 | 14 | 22 | 52 |
| Primary ranked without passage /80 | 17 | 19 | 15 | 21 | 23 |

All five models generated new answers on the [same independent test](../../evals/nano33_blind.py)
using a 32-token limit. The evaluator checked exact answers after
trimming whitespace. Only after generation did it score four possible
mentions by likelihood, with or without the passage. Rankings are
diagnostics. They cannot replace the free answer.

Each of 40 stories has two items. Half change the question about an
unchanged passage. Half change the evidence for a fixed question.
The primary set uses one of two unfamiliar instructions per story.
The crossover uses the other one. Question-first and passage-first
rows each realign all 80 items to one style. The second wording
is a repeated measure. The [paired analysis](../../evals/nano33_reading.json)
resampled entire stories 10,000 times.

- **Free answers.** Three gains and one loss put 3.3 ahead by 2.5
  percentage points. The paired 95% interval runs from 0 to 6.25
  points, missing the required positive lower bound. Neither Nano
  solved more than one complete story on the primary set.
- **Changing questions.** Accuracy rose from 4 to 6 out of 40
  in the primary set and from 5 to 8 with reversed wording.
  With changing facts it stayed at 3/40 in both runs. These are
  small subgroups. The primary skill counts were 2/20 inference,
  2/20 literal, 4/20 relational and 1/20 temporal.
- **Passage use.** The four-option rank improved by 5 points over
  3.2r with a paired 95% interval from 1.25 to 10 points. But giving
  3.3 the passage helped on 13 questions and hurt on 13 others.
  Its net advantage over its own no-passage control was zero
  (95% interval from −11.25 to +11.25 points). Qwen gained 34
  and lost 5. A higher comparative rank alone cannot establish
  that Nano reliably uses the evidence.

### Where the reader fails

The [diagnostic](../../evals/nano33_diagnostic.py) checks which
source position the new reader favors for the first answer token.
It then compares that decision to the complete free answer, without
giving the model any candidate words. These checks explain behavior
after training and did not guide checkpoint selection.

| Measurement | Development /384 | Primary /80 | Crossover /80 |
|---|---:|---:|---:|
| Correct source position | 111 | 15 | 22 |
| First token eligible for a correction | 13 | 5 | 4 |
| Correct source with a protected first token | 109 | 14 | 20 |
| Correct source and correct free answer | 6 | 2 | 5 |
| All correct free answers, 3.2r | 23 | 7 | 8 |
| All correct free answers, 3.3 | 23 | 9 | 11 |

The reader chose the wrong starting position on 65 primary items.
Even when it chose correctly, the rule preserving a token from the
prompt kept the parent's first prediction in 14 of 15 cases.
In 12 of those 14 the token ID differed from the expected
space-prefixed token. Different tokenizations can still yield the
same text. A protected token does not prove a lost answer.
Later tokens can change independently, and seven of the nine
correct free answers had a different preferred source position.

A separate descriptive split compared the answers with the 368
case-folded target words in the 3.3 lessons. On 50 questions with
a word absent from those targets, scores rose from 3 to 5. On
the other 30 they stayed at 4, with one gain and one loss.
Words absent from the new labels may have appeared during earlier
training. Development scores also stayed flat with one gain and
one loss, even though 94 response strings changed.

## Coding and arithmetic

The [fixed 24-function test](../../evals/nano33_tasks.json) asks for
the same Python programs in a specification and an email. These
functions were already evaluated in 3.2r. They test instruction
transfer on a known exercise set.

| Correct | Nano 3.2r | Nano 3.3 | Pythia 70M | SmolLM2 135M | Raw Qwen3.5 4B |
|---|---:|---:|---:|---:|---:|
| Specification /24 | 0 | 0 | 0 | 0 | 18 |
| Email /24 | 0 | 0 | 0 | 0 | 24 |
| Correct under both /24 | 0 | 0 | 0 | 0 | 18 |

All 192 earlier exercise responses matched 3.2r exactly. The 24
specifications yielded 17 distinct strings. Six met the execution
requirements. The emails yielded only two distinct strings and one
eligible submission. The seven eligible submissions failed their
tests. The remaining 41 were rejected before execution. All 48
reference checks and 168 earlier reference checks passed. The
[grader](../../evals/nano30_tasks.py) restricts the accepted Python
syntax and tests whole functions without repairs.

All 13 prior exercise controls preserved their individual successes.
These include 13/24 on 3.0 coding, 14/24 on 3.1 arithmetic, 19/24 on
familiar operations and 21/24 on familiar instructions. Several
controls reuse the same programs, so they cannot be added together.
The update used prior coding and arithmetic prompts only for
abstention. It provided no new program or calculation targets.

## Retention against 3.2r

| Check | 3.2r | 3.3 | Gains | Losses |
|---|---:|---:|---:|---:|
| Generated answers including public /743 | 94 | 98 | 7 | 3 |
| Whole sequences /2,176 | 1,025 | 1,017 | 0 | 8 |
| Previous free reading answers /408 | 65 | 70 | 5 | 0 |
| Previous rankings /408 | 114 | 127 | 19 | 6 |
| Familiar instruction /80 | 23 | 25 | 3 | 1 |

For the 408 reading items the scorer retained each test's primary
tokenization convention. It separately rechecked the alternate
answer boundaries on four earlier sets. Those checks lost 4, 3,
2 and 5 ranks respectively. They reuse items in the table.

The [historical replay](../../evals/nano33_regression.json) includes
the 143 public items. The full 743-item comparison covers only the
two Nano models because three older partitions lack peer submissions.
The 2,176 whole-sequence checks require each token and stop marker
to match when given the correct preceding tokens. Of the 1,025 earlier
successes, 3.3 lost five in logic and three in formatting. It also
failed to recover either of the two logic cases lost by 3.2r. The
average loss on 36,217 tokens from 331 paragraphs was essentially
unchanged at 6.520839 for both models.

A separate replay of the eight lost sequences located the first
mistake at the first target token in seven cases. One first diverged
on the third token.

## Cost and reproducibility

The training Mac used Apple Silicon, Python 3.11.17 and MLX 0.33.0.
The [fit](fit.json) took 7,344 updates over 445,728 target tokens
including stops. The mean training objective declined from 1.8773
in pass one to 0.2419 in pass eight. It includes the contrast and
confidence terms and cannot serve as a comprehension score.

| Local measurement | Nano 3.3 |
|---|---:|
| Optimizer loop | 121.6 s |
| Peak training MLX allocation | 934.3 MiB |
| Added weights | 3,103,080 bytes |
| Shared weights and support data | 341,556,220 bytes |
| Historical generation | 3,827 tokens including stops in 74.5 s |
| Peak replay MLX allocation | 816.0 MiB |

Peak allocations exclude other processes. The timers cover the
optimizer loop and replay generation respectively. Neither includes
setup, screening, grading or the external comparison models.

On the same Mac, a second training run reproduced all eight epoch
losses, the supervision counts, the update order and the exact
weight digest. A separate local recount matched the sealed answers
and grading decisions. Only aggregate evidence is included in Git.

An independent reviewer used the CLI without reading the source on
macOS 27.0.1 arm64 with Python 3.11.17. The checkpoint check and
saved report loaded. Invalid token limits and a blank prompt returned
exit code 2. With a 12-token limit the model copied both label words
correctly when the fact changed from “willow” to “pebble”. It answered
23 for 17 + 8. These three informal checks are outside the scored sets.

## Next experiment

Use the development families to test whether the model responds to a
change in evidence. Train a shared question and passage encoder on a
broader set of independently checked relationships and explicit
no-answer examples. Compare its selected word against the frozen
parent's proposed word before allowing a correction. Train this
decision on separate examples where each model is right or wrong.
A copied alphabetic start can block a correction even when the
answer is wrong.
Simply removing it risks more logic and format regressions.

Require a clear advantage over the no-passage control and improvements
on both members of a story before running another fresh test. Keep
the existing item-level checks. Evaluate coding separately with
execution-verified targets and unfamiliar instruction families.
A copy-only objective gives the model little practice writing programs.
