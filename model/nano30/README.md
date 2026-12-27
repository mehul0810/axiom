# Axiom Nano 3.0

A standalone research checkpoint for Apple Silicon. The 70,102,018-parameter
model uses one decoder for reading, reasoning, code and ordinary text.
It runs without an external model, task router, answer list, arithmetic
engine or code execution. It missed the [acceptance criteria](PLAN.md).
The installed Nano CLI and existing exports are unchanged.

[Results](RESULTS.md) · [Training inputs](data.json) ·
[Matched experiment](fit.json) · [Checkpoint](candidate.json)

## Run locally

From the repository root, use the project environment. The directory
name reflects the shared MLX environment. No Qwen weights are loaded
for Nano inference or training.

```sh
export PYTHONPATH=src
PY=local/qwen-env/bin/python
"$PY" -B -m model.nano30 --check
"$PY" -B -m model.nano30 --ask "Give the opposite of north in one word." --max-tokens 16
"$PY" -B -m evals.nano30_report
```

The first two commands need the training Mac's local files. Generation
also requires a process with access to Metal. The last
prints the aggregate comparison with just the checkout and dependencies.
A fresh clone contains code, task definitions, checks and fingerprints.
The full model, approved local training material, peer snapshots,
generated responses and private benchmark data remain off Git. Predictions
can be wrong. Keep generated code as text outside the isolated grader.

## Architecture

[Decoder](network.py) reuses the 12-block standalone 2.8 language trunk,
including causal Recall at block six. The protected 2.9 instruction
path already uses this trunk and can shorten its output. It is the
evaluation baseline. 3.0 learns a new distribution on the same vocabulary.

At each generation step an added causal block produces a vocabulary
distribution, a query and a scalar mixing weight. The query attends
to keys from the source text. The model adds probabilities when the
same token occurs at several positions. Role markers, future tokens
and generated tokens cannot supply copy mass. With no visible words
the vocabulary distribution receives all the mass. The key cache and
the trunk caches advance together. Full inference returns log
probabilities. Reconstructing logits from final hidden states alone
would omit copying, so the historical grader uses the full decoder.

[Training](train.py) gathers only supervised positions. It calculates
the same mixture on the target token without expanding the copy
distribution over the vocabulary. Each example gets equal weight.
All answer tokens and one end marker contribute. The first ten blocks
remain frozen. AdamW updates the added block and attention mechanism.
The second configuration also updates blocks 11 and 12 at 12% of the
new parameters' learning rate. Both runs start with identical effective
parameters and shuffle order. The learned gate is shared across domains.

## Curriculum and repeatability

[Admission](prepare.py) checks the previous approved split, removes
duplicates, checks earlier assessments and excludes overlap with the
new tasks. It retains 512 question pairs. The first 256 pairs use
single-word answers with a common passage and two separate question
lines. The other 256 keep their original prompts. Reading targets use
a leading space so the same word can use its in-passage tokenization.
The other turns comprise 384 rehearsal examples, 128 arithmetic or
extraction examples and 512 new [compositional exercises](exercises.py).

Each new Python reference has ten independent input and output checks.
Training and assessment reserve different filter and transformation
combinations. Arithmetic answers agree with composed affine functions.
Two-hop route answers are checked by reversing both steps. The assessment
uses different operation orders, names and numerical ranges. The
examples are deliberately constrained and share task structure.

The first phase repeats 64 pairs for 24 passes. Phase two includes
those pairs in three passes over 2,048 turns. Each arm uses seed 3010
and batches of 16. The two peak rates for the added parameters are
0.0008 and 0.00045. Loss, target counts, ordering hashes, initial
parameter hashes, learning curves and development decisions are in the
[fit record](fit.json). Reuse the original trunk file. Only the selected
update persists, with no second trunk, losing checkpoint or optimizer
state. Earlier dependencies are shared and must remain available.

On the training Mac the following commands validate the sources and
reference programs, exercise both gradient boundaries, rerun the
two fits in temporary storage and recount the sealed evaluations.
The first command and the code graders require the macOS sandbox.
The training commands use the GPU. Run one GPU job at a time.

```sh
"$PY" -B -m model.nano30.prepare
"$PY" -B -m model.nano30.train --smoke
"$PY" -B -m model.nano30.train --reproduce
"$PY" -B -m evals.nano30_report --recount
```

The original study used `model.nano30.train` and `model.nano30.runtime`
to record the first fit and seal the development winner. Collection
and grading are separate. Only `--collect` on the
[reader](../../evals/nano30_reading.py), [exercise evaluator](../../evals/nano30_tasks.py)
and [replay](../../evals/nano30_replay.py) invokes models. The last two
use `--grade` for isolated execution. Collection refuses to replace
sealed results. The aggregate report uses `--seal` once. The default
report and its private recount never execute generated code.

For a new experiment, keep the recorded protocol and evidence intact.
Use a separate run directory and new manifests, with fresh assessment
examples. The [shared scheduling and encoding utilities](../nano_lab/README.md),
development controls and paired scorer can be reused. These particular
assessment examples become regression tests after this study.
