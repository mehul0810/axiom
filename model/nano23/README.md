# Axiom Nano 2.3 research preview

**Keep the current installation.** This preview fixed four known failures
and preserved measured prior successes. It failed the [independent transfer
criteria](PLAN.md). Read the [matched comparison](RESULTS.md) before using it.

## Local use

Use the original Apple Silicon environment with the Nano 2.1 installation,
its earlier decoders, the [retained 2.2 mapping](../nano22/preserved.py)
and both 2.3 adapter files in `local/nano/experiment23/guarded/`.
The repository contains sources, tests and digests. The weights, training
records and private first responses stay local. These commands run from
the repository root.

```sh
export PYTHONPATH=src
PY=local/qwen-env/bin/python
"$PY" -B -m model.nano23 --check
"$PY" -B -m model.nano23 'Write a polite one-sentence request asking Ravi to send the invoice by Friday.'
"$PY" -B -m model.nano23 'Leah is taller than Mira. Mira is taller than Zoe. Who is shortest?'
```

The existing `./axiom nano` versions and defaults are unchanged.
The preview uses the same local model slot as the other Nano experiments.
Review all generated code before use. The inference process does not run it.

## What changed

The [frozen generator](../nano21/runtime.py) has 65,389,057 parameters.
A [five-way router](router.py) takes the mean and last hidden state of the
prompt. A 64-unit hidden layer and five output scores add 82,309 trainable
parameters. The classifier trains on frozen activations. It cannot write
a new answer or change the underlying language model.

The [runtime](runtime.py) asks four specialists for a complete answer.

* [Reading](reading.py) learns comparison, ranking and boundary meanings
  by keeping only interpretations consistent with example answers.
* [Sequences](transform.py) learns operations on numbers and words.
  It can compose up to four supported steps and apply an output format.
* [Writing](writing.py) learns how to frame a reminder or a polite request
  around facts copied from the prompt.
* [Python](programs.py) aligns whole clauses with typed operations from
  the syntax trees of verified reference functions. It renders known
  operations and checks the result with the existing Python validator.

A new answer needs one unambiguous proposal, a 2.2 top-level fallback or
incomplete function header, and over half the classifier probability on
that specialist. Other requests use the full preserved 2.2 path with its
original generation budget. A 2.2 fallback can itself call an earlier
specialist. Retention tests therefore check actual changed responses.

## Data and fit

[Preparation](prepare.py) screened both sides of the locally generated
lessons against 6,136 protected strings and earlier hashed review prompts.
It checked normalized duplicates, number patterns, 12-word overlaps,
tokenizer round trips and budget limits. Both members of a pair stay in
the same split. All 3,302 pairs passed. Earlier rehearsal prompts supplied
only the deferral label. Qwen supplied no training text, labels or weights.

| Route | Training prompts | Development prompts |
|---|---:|---:|
| Reading | 1,944 | 216 |
| Python | 1,786 | 198 |
| Sequences | 1,224 | 136 |
| Writing | 990 | 110 |
| Defer to 2.2 | 1,350 | 150 |
| Total | 7,294 | 810 |

Independent checks reconstructed reading targets and copied writing details.
List labels used separate reference algorithms. Each of 1,984 Python
functions passed ten distinct input checks in the existing isolated
interpreter. The 19,840 checks include development references.
Sample review covered the generated families. These are template-generated
lessons with verified properties. Their language variety proved limited.

The [first fit](preflight.json) passed the family-level development checks
but mishandled some commands and negative instructions. Before collecting
2.3 comparison answers, we tightened the writing, sequencing and confidence
checks and repeated [training](train.py) on the same split with seed 230317,
16 epochs, batches of 128 and AdamW. The [guarded fit](candidate.json)
reproduced the same router weights. It is the only fit in the comparison.

## Verification

```sh
export PYTHONPATH=src
PY=local/qwen-env/bin/python
AXIOM_TEST_NANO23_MLX=1 "$PY" -B -m unittest discover -p 'test_nano23*.py' -q
"$PY" -B -m evals.nano23
```

The recount verifies local data and weight hashes, rebuilds the
specialist states, recounts saved grades and checks the decision without
executing submissions. It requires the original private records and model
installations. A clean clone alone cannot reproduce the local evidence.

The run order was `evals.nano23_controls`, `model.nano23.prepare`,
`model.nano23.train`, `evals.nano23_collect`,
`evals.nano23_retention collect` and `evals.nano23_supplement collect`.
First responses were frozen before `evals.nano23_grades --grade`,
`evals.nano23_retention grade` and blind ratings for
`evals.nano23_supplement grade`. The later `evals.nano23_scope` diagnostic
used its own collection and independent ratings. `evals.nano23 --seal`
recorded the decision. Preserve those records and use separate paths for
future fits or new assessments.
