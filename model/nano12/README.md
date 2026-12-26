# Axiom Nano 1.2

An experimental 65.59M-parameter model for copying a requested value,
reading a short note or selecting a function name. The [evaluation](RESULTS.md)
found a gain on new questions and no loss of earlier correct answers.
It missed the [complete-pair requirement](PLAN.md). Even very short copy
requests can fail. The application and the default Nano version are unchanged.

## Local use

With the local 1.2 export installed, run from the checkout root.

```sh
./axiom nano --version 1.2 --check
./axiom nano --version 1.2 'Owner: Noor. Reviewer: Elise. Return the reviewer’s name only.'
./axiom nano --version 1.1 --check
```

The [frozen candidate record](candidate.json) lists its SHA-256, inference
source digests, parent, optimizer step and parameter count. The 1.2 export
includes the complete original decoder. It can run without the 1.1 export.
The full benchmark audit separately requires 1.1 to verify the frozen tensors.

## How the model learns

The [head](pointer.py) reads only the user's message. It learns a probability
of copying and a joint distribution over start positions and lengths using
local convolutions and attention. Word hashes, case, spacing, punctuation,
repetition and offsets are computed from the original input. A copy needs
a probability of at least 0.98 and a span probability of at least 0.40.
Otherwise the original language decoder generates the answer. This decision
is part of the model. There are no prompt-specific rules, tool calls,
external retrieval, retries or output repair. Qwen is only a comparator.

The [span representation](spans.py) supports up to 256 word or punctuation
positions and lengths up to 16. Longer messages use the language decoder.
Both outputs obey the same byte-pair token budget. The model remains
limited to a 2,048-token context.

The [curriculum](curriculum.json) contains 61,440 distinct prompts.

- 30,720 examples teach span selection. [Original](lessons.py) and
  [additional](varied.py) generators swap two values in each pair and
  independently recover the answer from the displayed text. The answer
  must occur exactly once on word boundaries. Python examples are checked
  against trusted definitions or parsed expression trees.
- 21,504 examples rehearse earlier math, logic, formatting, schemas,
  implementation and execution tasks from the verified 1.1 pools.
- 9,216 [contrast examples](contrast.py) require quantities, ordering,
  output prediction or structured formatting. These and the rehearsal
  turns supervise the decision to use the language decoder. Their answer
  text never updates the parent weights. They do not teach new arithmetic
  or code-generation algorithms.

Each batch balances the two actions. Training masks 42% of alphanumeric
word IDs while retaining shape features. The new parameters alone receive
gradients. Every original tensor is compared with the pinned parent after
saving and loading the complete export.

## Reproduce the training run

Use the [Nano 1.1 local environment](../nano11/README.md), its verified
source pools, packed data and parent export, plus the [public cache](../../evals/PUBLIC.md).
Start with an unused `local/nano/experiment12` and no existing `local/nano/1.2`.
The builder and trainer refuse to replace existing data or exports.

```sh
PY=local/nano-env/bin/python
RAYON_NUM_THREADS=4 "$PY" -B -m model.nano12.prepare
cmp model/nano12/curriculum.json local/nano/experiment12/data/manifest.json
AXIOM_TEST_NANO_GPU=1 "$PY" -B -m unittest test_nano12 test_nano12_lessons test_nano12_varied
"$PY" -B -m model.nano12.train
```

Repeat the training command to resume at a verified epoch boundary. Only
the last two complete optimizer saves are retained. Exact numerical
reproduction on a different device or software version is unverified.

## Audit the original comparison

```sh
PYTHONPATH=src local/nano-env/bin/python -B -m evals.nano12 assess
```

The audit requires the private original comparison files and weights.
It checks all five packets against the frozen [candidate](candidate.json)
and original control results. It regrades exact and typed answers, using
the original sandboxed grades for public code. Per-case loss counts take
priority over aggregate gains. The audit never promotes a model.

For this trial, [controls](../../evals/nano12_controls.py) collected five
ungraded responses per new prompt before model selection. The
[comparison](../../evals/nano12.py) pins that exact file, including run
timings. A new collection would have a different digest and needs its
own study record. The suite commands accept `blind12`, `expanded`,
`transfer`, `grounding` or `blind11` and refuse to overwrite completed
reports. Future runs also preserve raw responses before grading, so a
grading interruption can be retried without generating new answers.
Weights, raw completions, local training data and optimizer state stay
outside Git.
