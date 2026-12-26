# Axiom Nano 1.5

Nano 1.5 is an opt-in experiment in multi-step reasoning and preserving
prior skills. The [plan](PLAN.md) specifies the retention baseline and
decision rules. See the [results](RESULTS.md) for what transferred to
independently written questions.

## Use an installed checkpoint

Run on Apple Silicon with the local MLX environment from [Nano 1.3](../nano13/README.md).

```sh
./axiom nano --version 1.5 --check
./axiom nano --version 1.5 'What is (17 + 6) * 3?'
./axiom nano --version 1.3 --check
```

The self-contained export has a 2,048-token context. The response limit
defaults to 96 tokens and can range from 1 to 384. All prior versions
remain available. The Nano default stays at 1.0 and the separate chat
backend is unchanged. Weights, optimizer checkpoints, training data and
model responses stay local. Cloning the repository alone provides the
code, evaluation questions and integrity records.

## Model

The [decoder](head.py) has 67,218,351 parameters. It adds 1,307,920
trainable parameters to the frozen 65,910,431 in Nano 1.3. All 154
original tensors stay fixed. Earlier extraction and structured actions have
priority. If those abstain, two independently initialized readers
process the same question. They train jointly with different word
masking rates. Each combines local convolutions, attention and direct
links between repeated mentions of a word. The [features](features.py)
represent a decimal literal by its position without its value.

Each reader learns to defer, select one source word, or predict an
ordered sequence of operand positions and operations. The readers
must agree on a complete decision before it can change a response.
Each needs at least 0.98 action probability, 0.80 for a word selection
and 0.72 for each operand and operation. These are model confidence
thresholds. They do not guarantee correctness.

- Word selection covers alphabetic answers at source positions in text
  without decimal tokens. The model learns which word to copy.
- A numeric decision uses three or four decimal positions exactly once.
  The two or three operations form a chain. Subtraction, floor division
  and remainder can put the intermediate value on either side.
- The [decimal component](../nano14/digits.py) uses the place order
  and state representation introduced in 1.4. Nano 1.5 learns its own
  digit and carry weights from verified traces. Values and intermediates
  must be nonnegative and at most 999. A second factor or divisor must
  fit the range 0 through 20, with zero excluded for division and remainder.
- Unseen digit transitions, invalid positions, unsupported lengths, low
  confidence and disagreement return control to the original generator.
  One learned decision can still replace a correct language response,
  which is why the evaluation checks each previously correct answer.

No external teacher, prompt-specific answer list, retrieval engine,
calculator or program interpreter participates in inference. The learning
task is deliberately bounded. In particular, the numeric component
cannot represent arbitrary expression trees, signed arithmetic or loops.

## Data

The [manifest](curriculum.json) pins 264,000 distinct prompts. Their
12,139,659 non-padding turn tokens measure the original instructions
and answers. The supervised losses operate on decisions, pointers,
operations, digits and carries. Two passes revisit the same examples.

| Category | Examples | Source turn tokens |
|---|---:|---:|
| Word problems | 48,000 | 2,151,748 |
| Expressions | 48,000 | 1,175,442 |
| Program output | 48,000 | 1,975,382 |
| Transitive order | 24,000 | 885,201 |
| State changes | 24,000 | 1,422,489 |
| Linked reading | 24,000 | 1,525,488 |
| Original rehearsal | 12,000 | 567,949 |
| Later rehearsal | 36,000 | 2,435,960 |

The [arithmetic generator](problems.py) checks the rendered stories,
expressions and program text. Its parsers never execute arbitrary code.
The [relation generator](links.py) checks ordering, replays transfers
and traces links. All 108,000 new pairs must change the answer. In
10,677 numeric pairs the quantities stay fixed while the operation or
question changes. A duplicate or overlap rejects the entire group.

The [selected curriculum](SELECTION.md) includes 32,000 [additional
stories](contexts.py) about changing quantities in transit, sport, films,
school and other settings. It adds 16,000 [reading questions](bridges.py)
that follow chains of two or three facts. These replace the same number
of examples in the first trial. Both runs used the same initialization,
1,729 matched language targets and 4,126 updates.

The [builder](prepare.py) checks token round trips and excludes normalized
matches and 12-word sequences against 2,222 protected prompts. It also
excludes exact matches with 1,792 earlier development prompts. The
[audit](audit.py) rechecks the complete data and rejects overlap with
the new evaluation and development prompts after masking digit sequences
and capitalized names. This extra check can miss semantic overlap.

The [protection sample](protection.py) covers 12,800 training turns.
The frozen language model predicts the next token at every verified
answer position including the stop token, given the correct prefix.
Agreement on the whole sequence is a proxy for an existing skill.
It teaches a decision to defer and gives matched rehearsal prompts more
weight. No model-generated answer becomes a training target. Evaluation
of retention uses actual decoding on potentially changed responses.

## Reproduce and verify

Start from the [1.3 experiment](../nano13/README.md) with the local
parent export, original training arrays, manifests and evaluation
caches present. Use a fresh experiment workspace. Existing datasets,
feature caches and final exports are protected against overwriting.
Run each command from the repository root.

```sh
export PYTHONPATH=src RAYON_NUM_THREADS=4
PY=local/nano-env/bin/python
"$PY" -B -m model.nano15.prepare
cmp model/nano15/curriculum.json local/nano/experiment15/data/manifest.json
"$PY" -B -m model.nano15.audit
"$PY" -B -m model.nano15.protection
"$PY" -B -m model.nano15.batches
AXIOM_TEST_NANO_GPU=1 "$PY" -B -m unittest discover -p 'test_nano15*.py'
"$PY" -B -m model.nano15.train
```

The [trainer](train.py) checks the protection record, cache index and
every data block. Repeating the training command after interruption
resumes from an intact quarter checkpoint. Repeated training can produce
different weights. A different export needs its own experimental
identity. The original CLI requires the [pinned checkpoint](candidate.json).

Audit the run with the original local reports and weights present.

```sh
export PYTHONPATH=src
PY=local/qwen-env/bin/python
"$PY" -B -m evals.nano15 assess
"$PY" -B -m evals.nano15_retention
"$PY" -B -m evals.nano15_retention --development
"$PY" -B -m evals.nano15_diagnostics
```

The [inference worker](../../evals/nano15_worker.py) receives identifiers
and prompts only. The [comparison](../../evals/nano15.py) verifies the
[eight control digests](../../evals/nano15_pins.json), [report digests](../../evals/nano15_results.json),
saved first responses, model identities and matched IDs. Grading can
resume from a complete private inference file. Partial inference remains
in memory. Audit checks the original public grades by digest to avoid
re-executing generated code. The other grades are recalculated.
