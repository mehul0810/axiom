# Axiom Nano 2.1

Nano 2.1 is a local Apple Silicon experiment. The [results](RESULTS.md)
separate what the 65,389,057-parameter generator learned from what the
integrated decoder can do. Both modes are opt-in. The existing CLI
default and previous checkpoints are unchanged.

## Try it locally

With the local models installed, use these commands from the repository root.

```sh
./axiom nano --version 2.1 --check
./axiom nano --version 2.1 'Politely ask my teammate to send the revised report by Friday.'
./axiom nano --version 2.1 'Write a Python function clean(s) that strips whitespace then reverses the string.'
./axiom nano --version 2.1-lm --check
./axiom nano --version 2.1-lm 'Implement adjust(x) in Python. Double x, then add 1.'
./axiom nano --version 2.0 --check
```

- `2.1-lm` generates all tokens directly. It needs the independent 2.1
  weights, tokenizer and pinned source files.
- `2.1` also needs the complete [2.0](../nano20/README.md) installation.
  The [instruction reader](reading.py) handles bounded requests such as
  drafting a polite question or transforming a list. The [Python reader](coding.py)
  can assemble a short typed program from known operations. When it can
  read a single signature but needs the generator for the body, it first
  checks for an earlier specialist answer. The header counts against the
  output limit. A rejected body gets no second attempt.
- The [runtime](runtime.py) defers other requests to the original 2.0
  path. It never executes user examples, generated Python or tool calls.
  The shape check cannot establish that a function is correct. Review
  answers before use, particularly for ambiguous instructions, exceptions,
  unsupported types and longer programs.

## Apple Silicon

The [MLX loader](apple.py) converts matrices once to the same FP16
precision that the forward pass uses. It leaves other tensors and the
on-disk FP32 checkpoint intact. The integrated loader verifies shared
dependencies in a private scope per load. It reads each dependency once
per verification pass, checks file identities, materializes the lazy
bridge head and repeats verification. No digest cache persists between
loads. Existing session, thermal and memory limits still apply.

[Measurement](measure.py) verifies the converted values and every
greedy token in the timed runs. It separates first-token latency,
subsequent decoding and loading previous models. See the
[measured results](RESULTS.md) for scope and limits.

## Training record

Both [fits](train.py) started from the same independent
[Nano 1.9](../nano19/README.md) generator. Each predicted 1,352,392
targets in stage one and 636,434 in stage two. Stop tokens count.
Supervised prompts are masked. The control repeated the 2.0 recipe,
including its original prose rehearsal. The revised curriculum mixed
these sources in both stages with no repeated training prompts or reused
paragraphs across stages.

| Revised curriculum | Examples | Prediction targets |
|---|---:|---:|
| Screened paragraphs | 7,613 | 597,098 |
| Python implementations and repairs | 10,228 | 497,048 |
| Grounded instructions | 10,220 | 397,662 |
| Tool decisions | 2,508 | 99,404 |
| Multi-step inventory arithmetic | 4,006 | 99,351 |
| Earlier Nano tasks | 34,851 | 298,263 |
| Total | 69,426 | 1,988,826 |

- The [article pool](../nano20/corpus.py) uses the pinned November 2023
  [Simple English Wikipedia source](../nano11/README.md). Credit belongs
  to Wikipedia contributors. Source URLs remain with the local data.
  Retain attribution and applicable terms. Earlier exclusions, article
  splits and duplicate checks carry forward. [Additional screening](prose.py)
  looks for subject words, intact text, context and nonrepetitive sentences.
  The selected passages come from 6,191 articles. This is automated
  screening plus sample review. Individual facts and grammar can still
  be wrong.
- [Python examples](code_data.py) are generated locally from typed
  operations, including 1,690 repair requests. All 12,288 proposed
  training programs and 128 development programs passed ten isolated
  checks each before selection. Probes include boundary and Unicode cases.
  All 64 development function names are separate from the 5,114 selected
  training names. The development split also holds out parameter styles,
  wording and normalized program bodies. Component operations can recur.
- [Instruction pairs](instructions.py) vary facts and constraints.
  2,548 answers exceed the previous 35-token maximum, reaching 152
  tokens. The tool examples use real schemas with dispatch disabled.
  The [preparation code](prepare.py) checks arithmetic independently and
  draws rehearsal from the verified 1.2 pool. These are authored templates
  with limited coverage, particularly for arithmetic and tools.
- The [plan](PLAN.md) reserved independent tasks before training.
  The revised pipeline screened against 4,866 reserved strings and 132
  earlier review prompts. An independent sample review covered 40
  supervised examples across both stages. The first revised fit was
  quarantined without evaluation after a prose quality audit. We
  tightened selection, clarified 46 Python prompts, verified that all
  61,813 supervised answers and development records stayed identical,
  and started again from 1.9. The control uses its original data.
  No Qwen weights, completions or training labels enter Nano.

## Verification and reproduction

Git stores the [candidate manifest](candidate.json), source and aggregate
evidence. Weights, source corpora, raw responses and execution records
stay local. A clean clone alone cannot run or reproduce the models.
Use the existing Apple Silicon Python 3.11 environment with MLX 0.33.0
and the earlier local installations.

```sh
export PYTHONPATH=src
PY=local/qwen-env/bin/python
"$PY" -B -m model.nano21.export
"$PY" -B -m evals.nano21 --public
AXIOM_TEST_NANO_GPU=1 "$PY" -B -m unittest discover -p 'test_nano21*.py' -q
```

Export rechecks the training inputs, exclusions, budgets and both sets of
checkpoints. Recount uses digest-verified first answers and sandbox
verdicts. It does not execute the answers again.

For a separate research run, preserve the original records. The module
order is `evals.nano21_controls`, `model.nano21.prepare`,
`model.nano21.train control`, `model.nano21.train revised`,
`model.nano21.export`, `model.nano21.measure`, `evals.nano21_language`,
`evals.nano21_rephrase` and `evals.nano21_collect`. Keep first-answer
and routing hashes before invoking `evals.nano21 --grade` once. Use
`--resume` only to finish a recount from saved grades. Different numerical
fits require separate manifests. Never overwrite the baseline or a
previously collected answer.
