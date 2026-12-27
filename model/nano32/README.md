# Axiom Nano 3.2

Two research checkpoints measure whether a small, independently trained
model can handle unfamiliar phrasing and keep previously correct answers.
Both start from the same [Nano 3.1](../nano31/README.md) weights. The
installation, default CLI and previous checkpoints stay unchanged.

[Results and decision](RESULTS.md) · [First study](PLAN.md) ·
[Retention trial](RECOVERY.md) · [First fit](fit.json) ·
[Retention fit](retention_candidate.json)

## Read the evidence

From the repository root with the project's Python dependencies, these
reports use only tracked aggregates. Neither command loads a model.

```sh
export PYTHONPATH=src
PY=local/qwen-env/bin/python
"$PY" -B -m evals.nano32_report
"$PY" -B -m evals.nano32_report --confirmation
```

Read each table against its own 3.1 baseline. The reading passages are
different. The second experiment changes how it asks for the same Python
functions. Historical controls, including public subsets, remain fixed.
The implementation calls the second checkpoint **3.2r**. Its raw seals
use that identity. The shared scorer uses the 3.2 column internally.
The [report](../../evals/nano32_report.py) verifies the identity, style
mapping and weight digests and displays the actual names.

## Run locally

The following commands require the original private checkpoints. Generation
also requires Metal. With 3.2r the token limit applies only to generation
and is ignored by `--check`. Treat generated answers as untrusted, especially code.
The model never runs its own output.

```sh
"$PY" -B -m model.nano32 --check
"$PY" -B -m model.nano32.conservative --check
"$PY" -B -m model.nano32.conservative --ask "Lara took the train. Omar drove. Who drove? Answer in one word." --max-tokens 16
```

## What changed

The [decoder](network.py) shares the full 74,986,116-parameter 3.1
model and adds 778,791 trainable parameters, for 75,764,907 total.
A four-layer transformer of width 128 reads the prompt in both directions.
It attends only to past and current answer tokens as it generates. It
uses the existing embeddings, token shape, repeated mentions and local
sentence boundaries. A source prediction assigns probability to a
particular input position. A separate projection can generate 38 symbols
from the verified Python targets and end marker. Repeated copies of the
same token contribute to the same vocabulary probability.

A scalar at the first assistant marker controls the whole correction.
The blend is `sigmoid(s) × clip((s − 6) / 4, 0, 1)`. With zero weight,
the original log probabilities are returned directly. The update applies
only to positions 0 through 255 within the original 2,048-token window.
The parent handles the remaining positions and text without an assistant
marker. The correction recomputes its short prefix from the parent's token
cache. The additive storage cost is small, but inference has extra work.

For 3.2r an additional [support check](conservative.py) learns token
pair frequencies from training prompts only. Each pair of tokens one to
three positions apart counts once per prompt. A pair earns a vote only
if seen in at least 32 prompts and exclusively in the new lessons or
exclusively in rehearsal. Two distinct positions must support the update.
A contrary vote prevents it. The table stores full signed IDs, discards
hash collisions and contains no answers. The neural confidence threshold
still applies. This favors preservation and can leave novel prompts
unchanged. Neither model uses a task parser or external teacher.

## Training quality

| Prompt group | 3.2 | 3.2r |
|---|---:|---:|
| Authored associations | 4,608 | 8,064 |
| Prior screened passage questions | 3,072 | 5,332 |
| Verified Python instructions | 1,728 | 5,179 |
| Rehearsal, prompt only | 6,144 | 6,844 |
| **Total** | **15,552** | **25,419** |

- The [association generator](language.py) swaps two facts or changes a
  question about an unchanged scene. The base curriculum balances the
  target position across domains, forms and contrast types. The original
  576 scenes yield multiple instructions each. A checker independently
  resolves the unique supporting fact from the rendered text.
- [Passage admission](prepare.py) reuses the [screened training split](../nano29/prepare.py).
  The 384 eligible contrasts have two questions and distinct answer spans.
  Both kinds of reading lesson require exactly one contiguous source
  span after tokenization. Prompt count overstates semantic diversity.
- [Coding lessons](coding.py) vary the wording of 216 list transformations.
  A second implementation uses repeated addition. All 240 distinct training
  and reserved programs passed ten tests each in isolation. Each added
  paraphrase must reuse a verified target. Execution checks the function,
  and does not prove that every phrasing is unambiguous to a reader.
- The [first screen](data.json) excluded the 3.1 coding lesson family
  because its phrasing overlaps an earlier diagnostic. The
  [second screen](recovery_inputs.json) admitted 700 differently framed
  prompts from that family. Rehearsal targets are removed before training.
  Rehearsal optimizes only the strength of the correction.
- [New training forms](recovery_data.py) vary the order of the requirements
  and mix phrasing independently. The admission step checks duplicates,
  answer boundaries, protected items and earlier comparisons. The optimizer
  reconstructs only admitted training material. Existing source and
  response fingerprints are rechecked. These are constrained, partly
  synthetic lessons with automatic validation and sampled review.

## Reproduction

Use one Metal session at a time. These checks run on the training Mac
with its private data and macOS execution sandbox. The two reproduction
commands train in temporary storage and compare exact digests. The
recounts verify sealed responses without generating or executing them.

```sh
"$PY" -B -m model.nano32.prepare
"$PY" -B -m model.nano32.recovery_data
"$PY" -B -m model.nano32.train --smoke
"$PY" -B -m model.nano32.train --reproduce
"$PY" -B -m model.nano32.conservative --reproduce
"$PY" -B -m evals.nano32_report --recount
"$PY" -B -m evals.nano32_report --confirmation --recount
"$PY" -B -m evals.nano32_phrasing
```

The original run used `model.nano32.train` followed by `model.nano32.runtime`.
The second fit used `model.nano32.conservative --fit`. Both used seed
3201, batch size 32, eight passes, AdamW and peak learning rate 0.001.
Only the final update was evaluated in each trial. The private output
directory is `local/nano/experiment32`. No optimizer states or duplicate
parent weights are retained.

| Experiment | Code | Replay | Reading | Activation |
|---|---|---|---|---|
| 3.2 | [Tasks](../../evals/nano32_tasks.py) | [Replay](../../evals/nano32_replay.py) | [Reading](../../evals/nano32_reading.py) | [Coverage](../../evals/nano32_activity.py) |
| 3.2r | [Tasks](../../evals/nano32_confirm_tasks.py) | [Replay](../../evals/nano32_confirm_replay.py) | [Reading](../../evals/nano32_confirm_read.py) | [Coverage](../../evals/nano32_confirm_activity.py) |

Code, replay and reading use `--collect` once. Code and replay additionally
use `--grade` to run controls and eligible submissions in isolation. The
report uses `--seal` once per experiment. Use new evidence paths and fresh
held-out material for future studies.

The [wording diagnostic](../../evals/nano32_phrasing.py) used
`--collect` after the confirmation reading answers were sealed. It
reuses the same questions and holds the presentation order fixed.
