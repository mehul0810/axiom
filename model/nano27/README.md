# Axiom Nano 2.7

This opt-in Apple Silicon experiment compares two ways to improve short
English question answering. See [measured results](RESULTS.md), the
[experiment plan](PLAN.md) and the [data review](review.json). The
installed CLI is unchanged.

## Run the local preview

Use **`model.nano27.reading`** for the conservative research preview.
The [follow-up](LITERAL.md) preserves the integrated arithmetic path.
The first `model.nano27` and `model.nano27.literal` commands remain
available to reproduce the original comparison and intermediate trial.

Use the repository root and the matching private model files. The Git
revision contains source, digests and aggregate evidence. A fresh clone
has no fitted weights, sealed responses or evaluation corpus cache.

```sh
export PYTHONPATH=src
PY=local/qwen-env/bin/python
"$PY" -B -m model.nano27.reading --check
"$PY" -B -m model.nano27.reading "Copy the exact name. Leo met Vera at noon. Who met Vera?"
"$PY" -B -m model.nano27 --check
"$PY" -B -m model.nano27 --strict "The cart held 16 books. Kim added 8 books. How many books are on the cart now? Reply with digits only."
"$PY" -B -m model.nano27 "The cart held 16 books. Kim added 8 books. How many books did Kim add? Reply with digits only."
"$PY" -B -m model.nano27 --raw "Leo met Vera at noon. Who met Vera?"
"$PY" -B -m evals.nano27
"$PY" -B -m evals.nano27_literal
```

The last two commands check the evidence and recount stored first answers.
They do not regenerate answers or run untrusted programs. The local model
session is exclusive. Wait for an active evaluation to finish before
launching inference. Use `--max-tokens` from 1 to 384. The CLI writes the
route to standard error. An unfinished answer produces a warning.

* **Integrated** starts with [guarded Nano 2.6](../nano26/guarded.py).
  A trained selector can change a finished fallback answer. It checks
  the total cost of the draft, replacement and stop tokens. It keeps
  specialist answers, a supported prior text span, and numeric answers
  reachable by copying or combining any subset of the passage quantities.
  The default experiment allows changing a bare unsigned integer outside
  that set. The **strict** switch protects all earlier answers with digits.
  Neither mode uses the experimental 2.7 generator.
* **Raw** uses the updated Nano generator alone. The raw Qwen comparison
  uses a separate local Qwen3.5-4B 4-bit snapshot. No Qwen input, output
  or judgment is used to fit Nano or select its settings.

## What changed

The [quantity lessons](quantities.py) pair an extraction and a calculation
on each passage. The [language lessons](prose.py) vary roles and facts
while keeping questions fixed. Missing details also have supported variants.
Independent AI reviewers inspected both tellings of each family. Separate
tests verify the numerical derivations, literal answers, counterfactuals
and missing facts. The reviews clarified ambiguous stories and closed
an early shortcut where wording alone predicted missing answers. These
are constructed lessons with programmatic checks and model review.
There was no exhaustive human review.

The [recorded split](data.json) keeps eight numerical and twelve language
families out of training. It reserves old and independent prompts, number
patterns and twelve-word windows, rejects overlaps as whole passage pairs
and checks token round trips. Two candidate language passages were
excluded. The final training set has 2,304 extraction and calculation
pairs, 384 short explanations, 610 language pairs and 2,876 earlier
rehearsal turns. Each of the 284 distinct language question wordings in
training has at least two supported answers. No scraped backfill was used.

The [generator fit](fit.json) used one epoch, 284 optimizer steps,
582,622 unpadded token positions and 78,541 target tokens including stop
markers. All 65,389,057 parameters were trainable. It used a frozen
Nano 2.6 teacher on rehearsal examples and an interpolation grid against
the same parent. Only the selected generator was retained. The 65.4 seconds
in the record cover the training loop on the local M1 Max, excluding
validation, selection and export.

The four [conditional rankers](fit.py) learn intent, source quantity,
program and answer span. They train on the same selected lessons, using
948 language turns representable as complete pairs in the existing span
reader. A [bounded executor](arithmetic.py) permits up to four distinct
positive integers, exact division and nonnegative intermediates no
larger than one million. Each operand can be used once. No generated
Python runs in that path. Parsing can miss implicit quantities and
negations, or attach an operation to the wrong clause. The numerical
guard cannot establish correctness for every word problem.

The initial development sample was weighted toward complex calculations.
During calibration we added [12 simple developer probes](diagnostics.py)
with paired questions to check elementary operations. They influenced
selector choices only. They did not enter gradient training, generator
selection or independent scores. The [selector report](rankers.json)
compares three strengths for operation cues on 248 development questions.
It counts correct proposals before applying the prior-answer protections.
The selected strength scored 73 correct and 14 complete pairs. The code
also rejects mixed numeric notation and some compound requests. A second
independent CPU fit reproduced the same parameters and fit record.

## Verification and reproduction

```sh
"$PY" -B -m unittest -q test_nano27 test_nano27_quantities test_nano27_prose test_unseen27 test_confirm27 test_transfer27
"$PY" -B -m model.nano27.prepare
"$PY" -B -m model.nano26.guarded --check
"$PY" -B -m model.nano27 --check
"$PY" -B -m evals.nano27
```

For a fresh experiment with the original dependencies, use the module
order below in an isolated research directory. Existing first records
and fits refuse replacement. Preserve the original private 2.6 evidence
and pinned public datasets. Collection requires the local GPU and macOS
code isolation is required for first grading.

```sh
"$PY" -B -m evals.nano27_controls
"$PY" -B -m model.nano27.prepare
"$PY" -B -m model.nano27.train
"$PY" -B -m model.nano27.fit
"$PY" -B -m model.nano27.freeze
"$PY" -B -m evals.nano27_collect
"$PY" -B -m evals.nano27 --grade
```

The additional evaluation depends on the original model and follow-up
fingerprints. With those exact artifacts, run `evals.nano27_transfer`
once to collect the additional references and candidate responses and
`evals.nano27_literal` to score or recount. Both reading rules reuse the
original generator drafts. No separate generator is trained for this check.

The [two-version derived cache](../nano_lab/STORAGE.md) now indexes 2.6
and 2.7. The parent is referenced in place, and intermediate generator
trials live only in the temporary fit directory. Inspecting this run
requires the retained private evidence even after the cache rotates.
