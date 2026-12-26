# Axiom Nano 1.9

An opt-in 65,389,057-parameter language model with a separate integrated
decoder for short reasoning and Python tasks. The integrated installation
also needs [Nano 1.8-guarded](../nano18/README.md) and its dependencies.
The [evaluation](RESULTS.md) distinguishes the two paths and measures
retention. Nano 1.0 remains the default. Qwen supplies only a comparison.

## Use the local experiment

```sh
./axiom nano --version 1.9 --check
./axiom nano --version 1.9 'Start at 8. Add 3, then double it. Answer only.'
./axiom nano --version 1.9 'Implement step(n) in Python. Double n, then add 1.'
./axiom nano --version 1.9-lm 'Implement step(n) in Python. Double n, then add 1.'
./axiom nano --version 1.8-guarded --check
```

The first prompt returned `22`. The integrated code example produced
`step(n)` computing `n * 2 + 1`. The generator alone returned a malformed
definition and omitted the doubling step on this example.

Both 1.9 modes verify the same [package](candidate.json). The `1.9-lm`
option generates every token from the updated weights. The integrated
[decoder](runtime.py) chooses a path before answering.

- The [arithmetic reader](sequences.py) recognizes explicit ordered
  operations and returns only bounded integer results. Some
  [wording variants](requests.py) support one owner and one unit.
- The [contrast reader](trace.py) associates fitted question patterns with
  expressions from two Python definitions. The nested call path handles up
  to eight calls over two short functions. It computes values on parsed
  expressions, with no execution of the submitted source.
- The [composer](composer.py) ranks clauses against 44 predefined operations.
  It checks type transitions, literal examples and ambiguity before emitting
  two or three operations in order. [Additional checks](constraints.py)
  reject some negations, ambiguous operands and conflicting types.
  For single expressions, [example checks](examples.py) can reject
  a conflicting candidate or select a supported replacement.
- Selected unsupported program or call requests go to the new generator.
  All other deferrals go through unmodified 1.8-guarded. Neither grammar
  coverage nor a high score on an authored lesson guarantees a correct
  answer. Review generated code before using it.

## Training and data quality

The [first fit](train.py) continued from the exact 1.8 generator. Every
epoch updated all 80 tensors, using only response targets. The [mixture](prepare.py)
included 3,200 programs, 2,560 reading contrasts, 2,048 arithmetic turns,
1,536 linked facts, 1,536 typed calls, 1,272 primitive implementations and
1,624 earlier lessons. It contained 964,122 tokens and 248,862 prediction
targets per pass. Four epochs ran with a batch of 24. Epoch two had the
lowest development loss.

The mixture uses programmatically checked examples and pinned earlier
training data. Checks include reference behavior, type and parameter
binding, changing answers across contrasts, and a screen against 4,766
normalized reserved prompts, number-masked variants and shared word spans.
The screen reduces contamination risk but cannot establish semantic
independence. Authored templates recur. The training targets exclude benchmark answers and model completions.
The model uses no Qwen weights.

The first candidate regressed on familiar turns. The [recovery](RECOVERY.md)
kept the initial checkpoint and all four epochs, blended the selected
weights with the original 1.1 weights and trained two more epochs of
10,368 examples each. The average of token losses on 724 current and 576
earlier development turns selected the first recovery epoch. These older
turns were withheld from recovery, but may have been used in earlier
training. The integrated runtime also received development feedback before
its [first evaluation](../../evals/nano19_first.json).

## Audit locally

The local Apple Silicon environment uses Python 3.11 and MLX 0.33.0.
The ignored training archives, weights, raw benchmark answers and sandbox
grades must be present. A clean clone contains code and fingerprints
only. The Python environment name below reflects the existing installation.

```sh
export PYTHONPATH=src
PY=local/qwen-env/bin/python
"$PY" -B -m model.nano19.export
"$PY" -B -m evals.nano19 --public
"$PY" -B -m evals.nano19
AXIOM_TEST_NANO_GPU=1 "$PY" -B -m unittest discover -p 'test_nano19*.py' -q
```

Export rebuilds both mixtures and verifies development selection, sources,
all six checkpoint files and the installed package. Recount verifies the
recorded first answers and saved grades without executing submissions.
Tests also replay the routing decisions on the installed model.

The original experiment followed the [plan](PLAN.md). In an empty trial
directory the stages were `evals.nano19_controls`, `model.nano19.train`,
initial export and familiar diagnostic, `model.nano19.recover`, final
export, `evals.nano19_language` and `evals.nano19_collect`. The initial
export used the earlier exporter at commit `043ba2c`. The current exporter
requires the recovery data. MLX refits can differ, and a different digest
requires a distinct experiment. After committing the first-answer hashes,
`evals.nano19 --grade` executes the submissions once in the macOS sandbox.
Use `--resume` only to finish a recount with completed, pinned grades.
Never replace an unsuccessful generation or rerun it for credit.
