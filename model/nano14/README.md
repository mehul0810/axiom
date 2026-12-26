# Axiom Nano 1.4

Nano 1.4 is a local reasoning experiment built on the frozen
[1.3 model](../nano13/README.md). It failed the [planned](PLAN.md)
retention and generalization checks. The [evaluation](RESULTS.md)
reports the first responses and lost answers. The Nano default stays at 1.0.

## Running the local checkpoint

```sh
./axiom nano --version 1.4 --check
./axiom nano --version 1.4 'There are 17 tickets. 6 were used. How many are left?'
./axiom nano --version 1.3 --check
```

The self-contained export uses the original tokenizer, a 2,048-token
context and a maximum reply budget of 384 tokens. It runs on Apple
Silicon using MLX. No external model, tool execution, retrieval or
answer correction is involved. Numbers written in words can be difficult
because the new numeric path selects decimal integers from the prompt.

## Model

The [new head](head.py) takes a second path through the first two
transformer blocks of Nano 1.3. A rank-32 residual adapter connects those
blocks. It starts with zero output. The head aligns the contextual states
to word endings and learns to select an action from the user's text.
The existing 1.3 output heads keep priority. If the new head abstains,
the unmodified language model generates the response. An earlier language
answer can therefore change. The assessment checks this by individual ID.

The new actions share a 0.96 confidence threshold and support up to
256 word or punctuation positions. A text span requires probability
0.50 and can cover at most 16 positions. A typed action predicts source
roles and lengths, including objects, lists and separately ordered columns.
The [serializer](layout.py) validates the predicted layout. It preserves
numeric spelling and rejects duplicate keys and incomplete containers.
Its two supported tool envelopes use `name` with `arguments` or `tool` with
`args`. The returned string never invokes a tool.

For a numeric action, the network selects two or three **distinct** decimal
positions and one or two operations, in order. Each operation needs
probability 0.75 and each position 0.55. A [decimal decoder](digits.py)
reads the learned next-digit and carry distributions. The place order,
allowed operations and bounds are architectural choices. The operands,
operations and decimal transitions come from the trained model. The
[teacher](batches.py) computes the intermediate labels only during data
preparation. Missing transitions or invalid predictions defer to the
parent. This is a specialized numeric capability with strong structural
assumptions. It does not establish general mathematical reasoning.

The decoder supports nonnegative three-digit inputs and results. Addition
and subtraction consume corresponding digits. Multiplication, floor division
and remainder use a small second operand up to 20. Division by zero and
overflow are unsupported. Program output training covers short arithmetic
snippets. The model has no interpreter.

## Data and training

The [manifest](curriculum.json) records 515,503 examples and 25,000,407
non-padding byte-pair turn tokens. The final complete group in each category
can cross the requested budget. The trainer learns action, span, role,
operation, operand and digit labels. The token count measures the source
turns. Training uses supervised decisions instead of next-token loss.

| Source | Turn tokens | Examples |
|---|---:|---:|
| [Arithmetic](quantities.py) | 5,000,004 | 216,060 |
| [Logic](relations.py) | 5,000,059 | 68,052 |
| [Program output](quantities.py) | 3,750,006 | 96,026 |
| [Structured records](structured.py) | 3,750,228 | 36,706 |
| [Reading](relations.py) | 2,500,004 | 33,814 |
| [Rehearsal from 1.3](prepare.py) | 5,000,106 | 64,845 |

The builder verifies unique normalized prompts, tokenizer round trips,
context limits, arithmetic derivations, rendered relations, literal spans
and typed labels. A duplicate or overlap removes the entire group.
Counterfactual pairs must require different answers. The filter screens
both prompt and answer against 1,782 reserved prompts for exact normalized
matches and shared 12-word sequences. It also excludes exact matches
with 1,792 familiar development turns. Template and semantic overlap
can remain. All lessons are generated locally from reviewed rules.

The [trainer](train.py) runs one shuffled pass in length buckets with
AdamW and a maximum of 128 examples per update. It checks a development
split and saves a recoverable optimizer state at each quarter. Training
does not update any parent tensor. Reloading the export requires equality
of all 154 original tensors before the new model is accepted for comparison.

## Reproduction

Use the [1.3 environment and verified inputs](../nano13/README.md),
including its training rows and original export. Work in a fresh local
experiment directory without a 1.4 export. These commands stop on existing
outputs. Keep the original data and checkpoint if reproducing separately.

```sh
PY=local/nano-env/bin/python
export RAYON_NUM_THREADS=4
"$PY" -B -m model.nano14.prepare
cmp model/nano14/curriculum.json local/nano/experiment14/data/manifest.json
"$PY" -B -m model.nano14.batches
shasum -a 256 local/nano/experiment14/batches/index.json
cat model/nano14/batches.sha256
AXIOM_TEST_NANO_GPU=1 "$PY" -B -m unittest discover -p 'test_nano14*.py'
"$PY" -B -m model.nano14.train
```

The trainer verifies the pinned index and every block. Run the same training
command after an interruption to restore the latest complete quarter.
Numerical reproduction is not guaranteed. The CLI checks the original
[candidate](candidate.json). A different export requires a separate study.

## Auditing the comparison

```sh
PYTHONPATH=src local/qwen-env/bin/python -B -m evals.nano14 assess
PYTHONPATH=src local/qwen-env/bin/python -B -m evals.nano14_retention
PYTHONPATH=src local/qwen-env/bin/python -B -m evals.nano14_numeric
```

The audit requires the local exports, the original [control files](../../evals/nano14_pins.json)
and the [pinned comparison reports](../../evals/nano14_results.json).
The [worker](../../evals/nano14_worker.py) receives only IDs and prompts.
Each complete inference is saved privately before grading. Grading can
resume from that file, but an interrupted partial inference is not saved.
The [audit](../../evals/nano14.py) checks historical controls, first responses,
provenance, counts and matched IDs. It regrades exact and structured replies.
It verifies the original hash for public code results to avoid re-execution.
The [numeric diagnostic](../../evals/nano14_numeric.py) also needs the
training data and feature cache. It checks digit predictions independently
of the model's ability to choose the operations from the text.
Raw answers, generated data, optimizer state and weights stay outside Git.
