# Axiom Nano 2.6

This is an offline research preview for Apple Silicon. See the
[comparison with Nano 2.5 and raw Qwen](RESULTS.md) and the [original
decision rules](PLAN.md). The [quality review](QUALITY.md) stopped the
10M-target experiment before any training on its encyclopedia sample.

For interactive testing, use the **guarded** command below. The original
2.6 preview overrode correct numeric answers. The [recovery](RECOVERY.md)
reinstates the existing 2.5 protections and keeps the first trial available
for research. Neither path is approved for automatic promotion.

## Use the verified local preview

Use the project root with the existing local environment and the private
artifacts that match this revision. Git contains the code, source
fingerprints and aggregate results. It does not contain weights, evaluation
responses or raw training corpora. No installed default changes.

```sh
export PYTHONPATH=src
PY=local/qwen-env/bin/python
"$PY" -B -m model.nano26.guarded --check
"$PY" -B -m model.nano26.guarded "Note: Priya mailed the parcel to Hugo. Who mailed the parcel?"
"$PY" -B -m model.nano26 --raw "Note: Priya mailed the parcel to Hugo. Who mailed the parcel?"
"$PY" -B -m evals.nano26 recount
```

The original `model.nano26` command keeps the 2.5 model and adds a separately calibrated
selector for short, literal questions. It compares source phrases with a
null option. It may return `unknown` on explicit request. A route other
than fallback, a source-supported prior answer, an unfinished answer or
insufficient remaining tokens prevents replacement. The route goes to
stderr. Token counts include both answers when a replacement occurs.
This policy can still pick the wrong phrase or retain an incorrect one.

The standalone `--raw` path uses the selected full-network update alone.
It has no extraction or repair pass. Qwen is an external evaluation
reference only. The Python environment name is historical.

`model.nano26.guarded --check` verifies and prints the recovery manifest
digest. The original `model.nano26 --check` prints the generator and selector
SHA-256 digests in that order. Generation accepts `--max-tokens` from 1
through 384, defaulting to 384. The local device accepts one model session
at a time. Let a benchmark finish before starting another preview.

## Reproduce the procedure

The following is the run order for a **new experiment** with the original
private 2.5 dependencies, Apple MLX, the pinned local Qwen snapshot and
macOS code isolation. First-response and fit files are write-once. Keep
existing records. Use a new experiment identity and new blind cases for
future trials. On an existing completed run use the recount above.

```sh
"$PY" -B -m evals.nano26_controls
"$PY" -B -m model.nano26.prepare
"$PY" -B -m model.nano26.train
"$PY" -B -m model.nano26.pilot prepare
"$PY" -B -m model.nano26.pilot fit
"$PY" -B -m model.nano26.fit_reader
"$PY" -B -m model.nano26.select
"$PY" -B -m model.nano26.runtime
"$PY" -B -m evals.nano26_collect
"$PY" -B -m evals.nano26 grade
"$PY" -B -m evals.nano26 recount
"$PY" -B -m evals.nano26_confirmation collect
"$PY" -B -m evals.nano26_confirmation recount
"$PY" -B -m evals.nano26_recovery
"$PY" -B -m evals.nano26_guard_check collect
"$PY" -B -m evals.nano26_guard_check recount
```

1. The [control collector](../../evals/nano26_controls.py) seals the
   independently authored test and four sets of answers. Training checks
   digests and excludes prompt collisions. It has no model-answer input.
   The holdout is now exposed and suitable for regression tests only.
2. [Preparation](prepare.py) checks the [lesson review](review.json)
   and selects whole contrasts, including both questions and the evidence
   swap. [Training](train.py) reuses the verified 2.5 control and repeats
   the comparison with a second seed. The [pilot](pilot.py) uses separate
   causal supervision. Its [input manifest](pilot_inputs.json) records
   source counts and repeats. The two budgets measure different objectives.
3. [Selection](select.py) ranks the standalone updates only on development.
   The [reader](fit_reader.py) fits complete contrasts expressible by the
   2.5 span features and chooses a blend and margin from the development
   answers. Reusing those 128 questions makes them selection evidence.
4. The [collector](../../evals/nano26_collect.py) verifies every integrated
   result by replaying the decision from the frozen 2.5 reply. It seals
   first answers before [grading](../../evals/nano26.py). Identical code
   is graded once for a given grader and full test case. Recount uses the
   saved verdicts. It checks all prior proposals separately and measures
   raw exact answer sequences with teacher forcing.
5. A [second author](../../evals/confirm26.py) provided 40 new reading
   pairs before the primary grades were available. The [confirmation
   runner](../../evals/nano26_confirmation.py) checks prior examples and
   decoded pilot inputs for overlap. It repeats inference on all six paths
   without any model changes. Use its `recount` command on saved evidence.
   This is a separate reading check. The first decision record always
   describes the state before confirmation.
6. [Guarded replay](../../evals/nano26_recovery.py) verifies every changed
   decision against 2.5 and the frozen trial. The [new 120-case
   check](../../evals/nano26_guard_check.py) obtains fresh candidate and
   control replies, then runs the same protection and verifies the resulting
   decisions against the guarded runtime. The integrated 2.6 column in
   the recovery reports refers to the guarded variant.

The [shared storage policy](../nano_lab/STORAGE.md) keeps two generations
of disposable cache entries. The training and inference paths still
require older shared parents and earlier evidence. A missing cache entry
is never permission to delete weights. Pilot input blocks can be rebuilt
with `model.nano26.pilot prepare` from the original sources and manifest.
