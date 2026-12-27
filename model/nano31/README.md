# Axiom Nano 3.1

A standalone 74,986,116-parameter research decoder for Apple Silicon.
The weights stay on the training Mac. The default CLI, previous
checkpoints and exports are unchanged.

[Acceptance plan](PLAN.md) · [Results](RESULTS.md) ·
[Training inputs](data.json) · [Fit](fit.json) · [Checkpoint](candidate.json)

## Using the checkpoint

Run from the repository root with the shared Python environment.
The directory name reflects the environment's history. Training and
inference use Axiom weights only.

```sh
export PYTHONPATH=src
PY=local/qwen-env/bin/python
"$PY" -B -m model.nano31 --check
"$PY" -B -m model.nano31 --ask "What is 7 + 4? Just the number." --max-tokens 16
"$PY" -B -m evals.nano31_report
```

The first command verifies all three local weight files. The second
needs Metal. Model responses can be wrong. Keep untrusted generated
code as text outside the isolated grader. The last command reads the
tracked aggregate results and needs no weights or private answers.

## How the update works

The [decoder](network.py) freezes the entire 3.0 model. A new causal
block learns a correction from its hidden states. The output can assign
probability to vocabulary tokens and to tokens in the input. Repeated
mentions add their probability mass. In addition to answer prediction,
a position loss supervises the exact sequence of source tokens in the
association lessons. The vocabulary stays unchanged. Each existing
decimal token gets fixed magnitude and periodic features, projected
through a learned matrix. No expression evaluator, code executor,
retrieval index or second language model supplies the answer.

The prompt determines one scalar for the whole answer. A learned
projection combines the current hidden state with a length-normalized
sum over token features. Only an assistant marker contributes a score,
so ordinary prose retains its original predictions. The same causal
cache handles initial prompts and subsequent tokens.

For a score `s`, the model blends the prior distribution P and the
new distribution Q with weight `g = sigmoid(s) × clip((s − 4)/4, 0, 1)`.
The mixture assigns at least `(1 − g)P` to every token. Consequently
`KL(P || mixture) ≤ −log(1 − g) ≤ softplus(s)`. Rehearsal uses
`softplus(s + 4)`, a more conservative bound. New examples encourage
activation with `softplus(9 − s)`. The constraint has a weight of
0.15 and the evidence term a weight of 0.5. Only the new lessons
supply answer cross-entropy. The rehearsal examples constrain the
update without teaching the model to imitate potentially wrong answers.

## Data quality and scope

[Admission](prepare.py) checks the frozen 3.0 inputs, historical
overlap screens, disjoint evaluation prompts, role boundaries,
tokenization and all new Python references. The [training code](train.py)
uses only the training turns for gradients. Development results are
diagnostic. They never choose weights, epochs or activation thresholds.

- [Reading](lessons.py) uses 768 contrast pairs. The same scene can
  change a fact or the question. Each verb has exactly 24 training
  answers at each position for each contrast type. A second check
  resolves each object from the rendered text. Each complete answer
  has exactly one contiguous token span in the source.
- [Arithmetic](lessons.py) uses 768 single-step and 768 two-step
  examples. We check the result by counting one unit at a time and
  reversing the two shifts. The held-out split excludes reordered
  versions of the same signed operands from new training. These are
  small positive balances with results from 1 through 24.
- [Python](coding.py) uses 256 functions each for slicing and mapping,
  adjacent pairs, and conditional edits. Every reference is run on ten
  inputs in isolation. Six operation combinations are held out across
  four output forms. All 792 training and held-out programs have
  distinct signatures on the checks.
- [Rehearsal](../nano30/data.json) reuses all 2,048 prior screened
  training turns. The prior model and its shared trunk remain live
  dependencies. One additional checkpoint is stored without optimizer
  state. Raw submissions, model files and private inputs stay off Git.

## Reproducing the work

On the training Mac with the approved local data, the following commands
recheck admission, run a mixed batch, repeat training in temporary storage
and recount existing evaluations. Run one Metal session at a time.
The admission command needs the macOS execution sandbox.

```sh
"$PY" -B -m model.nano31.prepare
"$PY" -B -m model.nano31.train --smoke
"$PY" -B -m model.nano31.train --reproduce
"$PY" -B -m evals.nano31_report --recount
"$PY" -B -m evals.nano31_confirm
"$PY" -B -m evals.nano31_wording
```

The initial study used `model.nano31.train` and `model.nano31.runtime`
once to save and verify the checkpoint. First-response collection
uses `--collect` on the [exercise](../../evals/nano31_tasks.py),
[replay](../../evals/nano31_replay.py) and
[reading](../../evals/nano31_reading.py) modules. Only the first two
use `--grade` for bounded execution. The [aggregate report](../../evals/nano31_report.py)
uses `--seal` once after the private recount. A new study needs its
own evidence paths and previously unused test items.

The [additional Python inputs](../../evals/nano31_confirm.py),
[alternate phrasing](../../evals/nano31_wording.py) and
[activation measurements](../../evals/nano31_activity.py) are separate
diagnostics. Confirmation uses `--grade`. The alternate prompts have
their own `--collect` and `--grade`. The activation check only measures
the first-token distribution and cache state and requires Metal.
