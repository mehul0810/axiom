# Axiom Nano 1.1

A 65M-parameter local research experiment on Apple Silicon. Read the
[decision criteria and conditional 2B plan](PLAN.md) before interpreting
scores. The [manifest](experiment.json) pins the actual 100,001,849
prediction targets, 1,594,000 records and all development and training arrays.
The original architecture and tokenizer are under [nano](../nano/README.md).
Local weights, source material and optimizer states stay under ignored paths.

## Use the checkpoint

From the checkout with the local environment and export in place:

```sh
./axiom nano --version 1.1 --check
./axiom nano --version 1.1 'What is 17 + 6? Answer only.'
./axiom nano --version 1.0 --check
```

The default remains 1.0. The existing application model settings are separate.
`--dev` still reads the historical 1.0 development tasks. Those templates can
overlap this curriculum and are unsuitable as blind evidence.

## Reproduce in a fresh checkout

Use Python 3.11, PHP 8 and Node 24 on PATH. Install the original Nano
[dependencies](../nano/requirements.txt) in `local/nano-env` and add
`pyarrow==21.0.0` for the source build. Prepare the cached public datasets
as described in [PUBLIC.md](../../evals/PUBLIC.md). Data preparation only
uses the evaluation prompts to reject overlaps.

The educational input is the
[Simple English Wikimedia snapshot](https://huggingface.co/datasets/wikimedia/wikipedia/tree/cf26be8eef6bc935da5d2281be5aad4813e49e90/20231101.simple)
(`train-00000-of-00001.parquet`, November 2023). The input digest is in
[sources.py](sources.py). The local collector records article URLs in
source order. Credit belongs to Wikipedia contributors. Preserve the
source terms and attribution. No raw passages ship with the code.

```sh
PY=local/nano-env/bin/python
"$PY" -B -m model.nano11.collect education --wiki /path/to/train-00000-of-00001.parquet
"$PY" -B -m model.nano11.collect lessons
"$PY" -B -m model.nano11.collect programs
"$PY" -B -m model.nano11.prepare
cmp model/nano11/experiment.json local/nano/experiment11/packed/manifest.json
"$PY" -B -m model.nano11.train --stop 25
"$PY" -B -m model.nano11.train
```

Each collector refuses to replace an existing completed pool. A mismatch
must be investigated before training. Use the same training command after a
pause to resume from verified state. Two rolling local checkpoints live under
`local/nano/experiment11/states`. Export occurs once at `local/nano/1.1`.
The seed and curriculum are deterministic. Identical numerical results on
other devices or runtime versions are unverified.

## Scope of the checks

- Natural text is screened for paragraph length, structure, repetition,
  markup, duplicate passages and other noise. It can contain errors,
  bias or incomplete context. Individual facts and authorship were not
  verified. No Qwen runtime, outputs or weights were used to create labels.
- [Programming data](programs.py) uses generated functions in Python, PHP and
  JavaScript. Each candidate is checked on four inputs against an oracle.
  Printed answers are also compared to actual interpreter output. Retrieval
  uses groups of generated functions. It does not exercise real repositories.
- [Lessons](lessons.py) use exact rational arithmetic checks, constructed
  ordering and assignment problems, explicit formatting operations, JSON
  round trips and parsed keyword calls. These labels can share patterns.
- The four context lengths are packed windows. They include multiple
  independent turns with shared causal attention. Maximum single-record
  length in the retrieval source was 1,062 tokens. A 2,048-token training
  window is not evidence of reliable long-context behavior.
- Prose and answers receive full loss. User prompts receive half weight
  during the first stage and one fifth thereafter. BOS and padding receive
  zero. Development metrics use full prose or assistant targets only.
  Full checks cover 1,024 reserved examples at stage boundaries. Lightweight
  checks sample up to 2,048 positions per category every 1,000 updates.

## Compare

Use the five-model commands in [PUBLIC.md](../../evals/PUBLIC.md). Set
`SHA` to the verified 1.1 export digest. Recount the local results with:

```sh
PYTHONPATH=src local/nano-env/bin/python -B -m evals.nano11_gate "$SHA" \
  local/public/nano11-expanded.json local/public/nano11-transfer.json local/public/nano11-blind.json
```

The gate checks case identity, budgets and counts and recomputes structured
and exact transfer grades. It relies on the original sandboxed public grades.
It produces a review decision only and cannot launch training.
