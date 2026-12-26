# Axiom Nano 1.6

An opt-in local experiment in multi-step reasoning and verified recursive
self-improvement (RSI). Read the [results](RESULTS.md) before use. Chat,
the Nano default (1.0) and every earlier export stay unchanged.

## Run an installed model

```sh
./axiom nano --version 1.6 --check
./axiom nano --version 1.6 'Calculate 3 * 9 - 4 * 5.'
./axiom nano --version 1.6-rsi 'Calculate 3 * 9 - 4 * 5.'
./axiom nano --version 1.5 --check
```

The example should return 7. The first 1.6 option uses the fixed curriculum
selected under the [development rule](SELECTION.md). The second runs the
matched adaptive reader. Both live in one local package with a common
[identity](candidate.json). An individual prompt allows 1–384 response
tokens, default 96, within a 2,048-token context. Use 1.5 explicitly to
fall back to the previous experiment. A clone has no weights or private
model outputs.

## What the model learns

This is a hybrid of learned modules and constrained decoding. The package
includes the original 67,218,351-parameter Nano 1.5 intact. Each event
reader adds 327,680 coefficients. Sparse classifiers and discrete counts
are stored separately. Neither retrieving an answer nor running user code
is part of inference. Deterministic structure contributes to the results,
which measure the combined system. There is no Qwen teacher or runtime
dependency.

- [Expression and program decoding](program.py) uses supervised operator
  actions and branch preferences [induced from checked examples](induce.py).
  A fixed grammar recursively combines subtrees through learned decimal
  transitions. Named slots permit references across straight-line assignments.
  Digits are bounded to 0–999, with a second factor or divisor up to 20.
  Teachers for the digit emissions are local and deterministic. They added
  30 previously unseen cells while keeping every existing cell fixed.
  This subset cannot represent arbitrary Python or JavaScript, floats,
  loops or negative intermediates.
- [Relational decoding](relations.py) learns lexical roles from
  [validated scenes](facts.py). It follows simple ownership changes,
  unambiguous orders and connected facts with deterministic graph traversal.
  A matching word or unique path can still imply the wrong relationship.
- [Typed output](fields.py) uses two [averaged perceptrons](field_data.py)
  to label the request and align keys, values and tool names to the source.
  The 1.3 serializer produces flat JSON or a tool description. No call runs.
- [Inventory reasoning](story.py) uses a trained linear classifier over
  local language features to select operations, quantity references and
  irrelevant numbers. Grouped transfers store a second intermediate value.
  Low confidence or an invalid plan defers. Unsupported language may
  still trigger an incorrect choice.

The [decoder](runtime.py) tries a typed request first, then numeric or
relational actions. A deferral uses the unchanged 1.5 response path.
No prompt is retried. The [last-block training trial](language_trial.json)
failed retention and is excluded.

## Verified practice

[Training](train.py) starts both policies with identical weights learned
from 2,048 anchor stories. Each of three rounds creates 4,096 new pairs.
Each pair keeps the amounts and reverses an event. A second reading of
the printed facts checks actor, item, direction, grouping and final answer.
Decimal supervision checks the plan separately. The learner never supplies
a training label. [Exclusions](prepare.py) reject protected text, matching
12-word sequences and normalized numeric forms. These checks cannot rule
out every semantic overlap.

Each policy trains on 1,024 pairs plus the same 512 replay examples per
round. The adaptive policy retains half the uniformly selected pairs and
uses its own missed steps and uncertainty to select the other half. Both
see the same number of supervised quantities and updates. Both score
the entire pool for diagnostics, so the uniform baseline also incurs this
extra work. Each policy evaluates 24,576 practice prompts for selection
across the three rounds. Only the adaptive policy uses those scores to
choose examples. There is no automatic promotion, online learning or
unbounded loop.

## Reproduce locally

Use the Apple Silicon environment and verified local data, checkpoints
and public evaluation cache required by [Nano 1.5](../nano15/README.md).
The existing comparison environment includes NumPy, safetensors and MLX.
The training commands are offline. They refuse to overwrite a completed
experiment. Use an unoccupied experiment directory on a fresh installation
with prerequisites in place. Never delete a checkpoint to rerun a test.

```sh
export PYTHONPATH=src
local/nano-env/bin/python -B -m model.nano16.language
local/qwen-env/bin/python -B -m model.nano16.train
local/nano-env/bin/python -B -m model.nano16.facts
local/nano-env/bin/python -B -m model.nano16.field_data
local/qwen-env/bin/python -B -m model.nano16.export
local/qwen-env/bin/python -B -m evals.nano16_retention
local/qwen-env/bin/python -B -m evals.nano16 assess
```

The last command audits the archived local reports against their pins.
Exact reports contain machine timings and cannot be recreated byte for
byte by a new inference run. The [controls](../../evals/nano16_controls.py)
and [comparison runner](../../evals/nano16.py) keep completed runs private
under `local/public`. On the original installation, the audit rechecks
the first responses, unchanged fallbacks, prompts and grades without
rerunning model-generated code. Separate experiments need new local
evidence and independent questions.
