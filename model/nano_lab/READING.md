# Can standalone Nano select an answer before generating it?

**Keep the current model.** On 120 new questions Nano 2.9 ranked the correct
word first 31 times. Removing the passage left 30 correct. On 55 of 60
pairs it preferred the same word even though the correct answer changed.
The two training trials made little headway on their own lessons. The
development winner lost nine previously correct generated answers and
34 historical sequences.

[Protocol](READING_PLAN.md) · [Screening](../../evals/reading_samples.json) ·
[Blind results](../../evals/reading_comparison.json) ·
[Public and retention results](../../evals/reading_regression.json)

## Blind comparison

Separate authors prepared [40 development pairs](../../evals/reading_dev.py)
and [60 blind pairs](../../evals/reading_blind.py). A separate reviewer
checked both sets. Each pair has two different correct answers. Half the
pairs change the question about the same passage. Half keep the question
and swap two facts. Literal, relational, temporal and inference questions
have equal representation. The correct word occurs equally often in each
of the four mention positions. Each alternative appears exactly once
in the passage. The [screen](../../evals/reading_cases.py) checked earlier
material and split overlap. These controls cannot exclude prior exposure
to similar tasks. These examples are now regression material.

| Standalone configuration | Exact /120 | Ranked /120 | Question only /120 | Adjusted /120 | Both ranked /60 | Same choice /60 |
|---|---:|---:|---:|---:|---:|---:|
| Nano 2.8 | 4 | 31 | 30 | 28 | 0 | 55 |
| Nano 2.9 instruction | 4 | 31 | 30 | 28 | 0 | 55 |
| Nano 2.9 prose | 0 | 30 | 35 | 32 | 0 | 58 |
| Answer supervision (`copy`) | 5 | 31 | 27 | 29 | 1 | 57 |
| With alternate-answer loss (`contrast`) | 4 | 32 | 29 | 28 | 1 | 54 |
| Pythia 70M | 0 | 23 | 23 | 21 | 0 | 44 |
| SmolLM2 135M | 0 | 31 | 26 | 29 | 3 | 40 |
| Raw Qwen3.5 4B | 107 | 112 | 39 | 96 | 53 | 3 |

- **Exact** compares the first greedy response with the requested word
  after trimming outer whitespace. No answer list is in the prompt.
  The limit is 32 generated tokens within a 2,048-token context.
- **Ranked** scores each possible continuation separately on the generation
  prefix. Take the highest mean natural log probability per answer token,
  excluding prompt and end tokens. A tie counts as a miss. Pythia tied on
  18 items. **Question only** removes the passage. **Adjusted** subtracts
  the corresponding question-only score for each word before ranking.
- **Both ranked** requires two correct first choices on a pair. **Same
  choice** counts pairs with an unchanged, unique top word. Uniform
  independent guessing averages 30 correct items and 3.75 complete pairs.
  Repeated choices violate that independence assumption.
- Pythia and SmolLM2 are FP16 base models. They and Nano prose use plain
  completions with a space before the candidate. Nano instruction models
  use role markers. Qwen uses its own chat template, 4-bit weights and
  thinking disabled. Formats, tokenization and pretraining differ. All
  [external models](../../evals/reading_comparison.json) are comparison only.

[Intervals](../../evals/reading_scores.py) resample entire pairs 10,000
times. Nano 2.9 ranked 25.8% correctly (95% interval 19.2% to 31.7%).
Adding the passage gained 15 successes and lost 14, a change of +0.8
percentage points (−6.7 to +8.3). Qwen gained 75 and lost two, a change
of +60.8 points (+52.5 to +69.2). Nano's median rank of the correct
first token was 40. It generated a response outside the four alternatives
106 times. Shared initial tokens can make first-token rank optimistic.

The selected trial gained five rankings and lost five against 2.9
(−4.2 to +5.0 points). Exact answers gained two and lost one
(−1.7 to +4.2 points). Its one extra complete pair does not establish a
reliable gain. The 2.9 instruction mode can shorten an inherited answer
and the [prose mode](../nano29/README.md) uses a different output block.
Neither improved ranking over 2.8 here.

## What the two trials learned

On [development](../../evals/reading_baseline.json), 2.9 instruction
ranked 16/80 correctly with the passage, 17/80 without it and solved 0/40
pairs. It missed the predeclared thresholds of 50% ranked, 20% complete
pairs and ten points of passage benefit. That triggered the matched
alternate-answer experiment. The [selection record](../../evals/reading_training.json)
preceded blind collection. Complete pairs took priority, followed by
ranked and then exact answers. Both trials got zero complete pairs.
Ordinary answer supervision won 19 to 18 ranked and 3 to 2 exact.

The [fit](reading_fit.json) reused the approved 2.9 language split.
From 5,662 turns, [filtering](reading_pairs.py) kept 1,888 pairs with
different questions, two nonoverlapping answer spans on the same line,
unique mentions in both prompts and no unknown answers. Each alternate
is the other question's answer. These checks verify spans and rely on
the existing labels for meaning. This was a single pass over existing
material. No peer supplied labels. No evaluation examples entered the loss.

Both runs froze the 65,389,057-parameter standalone 2.8 trunk and trained
one new 4,547,840-parameter residual layer initialized to preserve the
trunk's output. Each used seed 2941, AdamW, the same order, 236 updates
and 14,859 positive targets including end markers. The second added
a pairwise logistic loss on mean answer-token probabilities in log
space, excluding end markers. The [CPU audit](../../evals/reading_audit.py)
reconstructed every turn, role boundary, label and batch from source.
It also checks earlier pins for the mask and replay dependencies.

### Exploratory checks after selection

[Training fit](../../evals/reading_learning.json) compares each verified
answer only with its paired alternative. This is a two-way test on
training material. It cannot measure transfer.

| Configuration | Preferred correct /3,776 | Both /1,888 | Mean ranking loss |
|---|---:|---:|---:|
| Frozen 2.8 | 1,899 | 43 | 1.465 |
| Answer supervision | 1,916 | 53 | 1.280 |
| With alternate-answer loss | 1,918 | 70 | 1.131 |

The added objective reduced loss but still ranked just 50.8% of training
answers correctly. Equal scores would give a loss of 0.693. Even on
these lessons the models often prefer one word for both questions.
This leaves open whether training duration, the frozen trunk, answer
scoring or the examples are limiting learning.

A separate [preference check](../../evals/reading_signal.json) compares
the sum of the two correct scores with the sum for the reversed assignment.
A constant preference for either word cancels. Nano 2.9 favored the correct
assignment on 37/60 pairs, including 22/30 changed questions and 15/30
swapped facts. The overall two-sided sign test gave p = 0.092. Qwen
favored it on all 60. These exploratory tests exclude ties and have
no correction for multiple comparisons. They cannot select a model.

## Public controls and retention

Only the development winner repeated the [original standalone protocol](../nano29/RESULTS.md).
The other columns reuse the verified first responses for these 143 public
subset items. The separate integrated 2.8 reader is outside this comparison.
Generation used the original 384-token limit. The 92 code submissions
produced 80 distinct isolated checks after matching grader, case and answer.

| Public subset | Nano 2.8 | Nano 2.9 | Answer supervision | Pythia | SmolLM2 | Raw Qwen |
|---|---:|---:|---:|---:|---:|---:|
| Compact RepoQA /25 | 0 | 0 | 0 | 0 | 0 | 25 |
| IFEval /26 | 0 | 0 | 0 | 0 | 3 | 22 |
| BFCL /20 | 0 | 0 | 0 | 0 | 0 | 13 |
| GSM8K /26 | 0 | 0 | 1 | 0 | 0 | 3 |
| HumanEval+ /18 | 0 | 0 | 0 | 0 | 0 | 13 |
| MBPP+ /18 | 0 | 0 | 0 | 0 | 1 | 15 |
| Polyglot /10 | 0 | 0 | 0 | 0 | 0 | 0 |
| **Total /143** | **0** | **0** | **1** | **0** | **4** | **91** |

The one GSM8K success matched the requested integer. One changed outcome
gives p = 1.00 on the paired test. It cannot establish improved calculation.

| Repeated check | Nano 2.9 | Answer supervision | Gained | Lost |
|---|---:|---:|---:|---:|
| Original 2.9 questions /80 | 9 | 8 | 0 | 1 |
| Confirmation /80 | 7 | 8 | 1 | 0 |
| Earlier questions /160 | 16 | 18 | 3 | 1 |
| Earlier confirmation /80 | 9 | 9 | 3 | 3 |
| Earlier transfer /120 | 11 | 13 | 5 | 3 |
| 2.9 comprehension /80 | 3 | 5 | 3 | 1 |
| All generated, including public /743 | 55 | 62 | 16 | 9 |
| Separate teacher-forced sequences /2,176 | 1,063 | 1,059 | 30 | 34 |

In the last row every position receives the correct preceding tokens
and the entire sequence must pass. Held-out prose loss rose from 5.590
to 6.203 nats per token on the same 36,217 targets in 331 paragraphs.
The answer trial has no dedicated prose block. Retention fails regardless
of the net gain in generated answers. No trial was installed or promoted.

## Recheck

From the repository root with project dependencies, print the saved
aggregates or run the CPU tests. Only the last command requires the
training Mac's private files. It reconstructs the training inputs and
recounts sealed responses and isolated verdicts without fitting models,
executing generated code or collecting new predictions.

A reviewer using only the CLI on macOS 27.0.1 arm64 with Python 3.11.17
confirmed that the saved and recounted tables matched. The private
checkpoints, training examples and individual responses stay on that Mac.
The training-fit table is a separate GPU measurement. The CPU recount
checks its inputs and leaves that measurement unchanged.

```sh
export PYTHONPATH=src
PY=local/qwen-env/bin/python
"$PY" -B -m evals.reading_report
"$PY" -B -m unittest -q test_reading_diagnostic test_reading_peers test_reading_training
"$PY" -B -m evals.reading_report --recount
```

## Next decision

Run a small learning check before expanding the corpus. Use a fixed subset
of verified training pairs, require the model to learn both directions,
then test separate development passages with swapped facts. Compare
the same added layer with a matched run that also updates the last two
trunk layers on a private copy. Track learning curves, answer preference,
and losses of earlier skills. Use fresh blind passages for the next
decision. Defer a 100M-token run, teacher training and quantization
until there is clear learning and transfer with retention.
