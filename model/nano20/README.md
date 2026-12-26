# Axiom Nano 2.0

A local, opt-in continuation of the independent
[Nano 1.9](../nano19/README.md) generator. The base model has 65,389,057
parameters. The integrated runtime also loads the earlier model and the
specialized readers. Qwen appears only in the comparison. See
[results and limitations](RESULTS.md) before choosing a version.

## Run locally

With both model installations and the existing Nano environment present, run

```sh
./axiom nano --version 2.0 --check
./axiom nano --version 2.0 'Write a Python function with signature def clean(text): that first trims whitespace at the beginning and end of the string and then reverses the remaining characters. Return the new string.'
./axiom nano --version 2.0 'Return only a JSON object with key "city" set to "Pune" and key "count" set to the integer 4.'
./axiom nano --version 2.0-lm 'Implement step(n) in Python. Double n, then add 1.'
./axiom nano --version 1.9 --check
```

The `2.0-lm` option bypasses readers and generates every token with the
new weights. The integrated [decoder](runtime.py) supports structured
requests, operations on lists of words, JSON binding and lookup, and
short Python functions. A typed vocabulary covers 74 operations.
The reader searches up to four steps, checking literal examples against
trusted operations. Example-only inference has limited coverage. The CLI
does not execute supplied code or model outputs. A constraint in a
trailing Python comment can be missed. Review programs before use.

For requests previously sent to the 1.9 generator, 2.0 uses its updated
generator. It can also select it on some short contextual questions if
the old span readers have no answer and the new model strongly prefers
a token in the input. Other deferrals use the complete 1.9 path.
The default remains 1.0. The 2.0 checkpoint is additional local storage.

## Data and training

The [plan](PLAN.md) reserves public, transfer and retention tests. The
[article collector](corpus.py) uses the same pinned November 2023
[Simple English Wikipedia shard](../nano11/README.md) as Nano 1.1.
Credit belongs to Wikipedia contributors. The ignored records retain
the article URLs. Preserve attribution and source terms. The collector
rejects the 109,073 URLs from the earlier pool, checks the source digest,
and retains up to four intact passages per new URL. It screens for noise,
duplicates, overlapping 12-word spans and normalized reserved prompts.
Article assignment depends only on the URL. The filters cannot verify
every fact or rule out semantic overlap.

[Pretraining](pretrain.py) starts from the verified 1.9 generator.
Independent sequences include every text token and the final stop token.
Padding and other articles never supply context. [Supervision](prepare.py)
uses response targets only, plus a sample of full training paragraphs
each epoch. Every training and validation program must pass ten
[isolated interpreter tests](verify_code.py) before either split is admitted.
A separate implementation checks the reference behavior. Function bodies
are disjoint across this stage's splits after normalizing names. Earlier
models have seen some of the same operations and chains.

The [trainer](train.py) saves each epoch and minimizes the equally weighted
mean of five development token losses for prose, instructions, Python,
passage extraction and earlier-skill rehearsal. These measurements guide
selection. The [stability check](STABILITY.md) then tested five blends
with the parent using the same development data. None met the earlier-skill
criterion. See the [full record](stability.json). Use the independent
assessment for transfer. No external teacher, generated model answer
or benchmark solution supplied labels.

## Recount and verify

Use the local Apple Silicon Python 3.11 and MLX 0.33.0 environment.
Git contains the [pinned record](candidate.json), code and summary data.
A clean clone needs the private local weights, earlier training pools,
source archives, first answers and sandbox grades to reproduce the run.

```sh
export PYTHONPATH=src
PY=local/qwen-env/bin/python
"$PY" -B -m model.nano20.export
"$PY" -B -m evals.nano20 --public
"$PY" -B -m evals.nano20
AXIOM_TEST_NANO_GPU=1 "$PY" -B -m unittest discover -p 'test_nano20*.py' -q
```

Export rechecks both stages, sources, training counts, development
selection and checkpoint digests. Recount verifies the saved first answers
and sandbox decisions without executing code submissions. The native tests
check all tensors, prompt lengths and decoder choices.

The original order for an empty experiment directory was
`evals.nano20_controls`, `model.nano20.corpus /path/to/wiki.parquet` (in
`local/nano-env` with PyArrow), `model.nano20.pretrain`, `model.nano20.prepare`,
`model.nano20.train`, `model.nano20.export`, `evals.nano20_language`,
`model.nano20.stability` and `evals.nano20_collect`. After freezing the
first-answer hashes, use `evals.nano20 --grade` once to run isolated code
tests. Only use
`--resume` for recounting an interrupted audit after saving the grade
digest. A different numerical fit requires separate records. Do not
overwrite earlier models, submissions or grades.
