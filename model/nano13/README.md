# Axiom Nano 1.3

This experimental 65,910,431-parameter checkpoint improved extraction on
the [unseen comparison](RESULTS.md). It missed the [predeclared target](PLAN.md).
Use it explicitly with an installed export. The Nano default remains 1.0.

```sh
./axiom nano --version 1.3 --check
./axiom nano --version 1.3 'Copy exactly: blue'
./axiom nano --version 1.2 --check
```

## What changed

Nano 1.3 keeps the 65,590,675 parent parameters frozen. Its [output layer](head.py)
adds 319,756 parameters. If Nano 1.2 would copy text, that answer always
takes precedence. Otherwise the new head reads the user message and predicts
one of three actions using four convolutions and two attention layers.

- Select a span of up to 16 words or punctuation marks. This requires an
  action probability of at least 0.97 and a span probability of at least 0.45.
- At a typed action probability of at least 0.97, label source positions as
  keys, values or a tool name. The [serializer](values.py) writes a flat JSON
  object or a name and arguments object in source order. It validates number
  syntax, preserves decimal digits and escapes strings. The model predicts
  types, offsets and lengths. It can predict a wrong value or type. A tool
  call is plain text and never executes.
- Use the unchanged language decoder. This also covers low confidence, invalid
  structures and inputs beyond 256 word or punctuation positions.

All paths share the 2,048-token context and byte-pair output budget. The new
head can change a previously generated answer. Freezing the weights alone
cannot guarantee retention. Inference uses the single local export with no
tools, retrieval, retries or teacher model. Qwen is only a comparison model.

## Training data

Each of 1,440 updates contains 32 examples from each row of this table.
The [manifest](curriculum.json) pins the exact generators and row digest.

| Task | Examples | Checks |
|---|---:|---|
| Select a span | 46,080 | [Records and notes](bindings.py), [short instructions](short.py), [Python expressions](../nano12/varied.py) and [function declarations](functions.py). Validate a unique aligned source span. |
| Predict typed fields | 46,080 | [Formatted fields](structured.py) and [natural requests](requests.py). Check the predicted target roles against the source text, then round-trip the expected JSON. |
| Defer to generation | 46,080 | Verified earlier instructions and [contrast cases](../nano12/contrast.py) for math, logic, ordering, code, formatting, arrays and keyword calls. Only the action is supervised. |

In every positive pair a changed fact or question requires a changed answer.
The [builder](prepare.py) rejects an entire group on a duplicate or overlap.
It checked normalized exact and contiguous 12-word matches against 1,254
reserved prompts, including the new and earlier evaluations and separate
development questions. A further 768 earlier rehearsal development prompts
were excluded by exact match. Rehearsal shares instruction patterns with
those familiar sets. These checks cannot exclude paraphrases.

The final set has 138,240 distinct prompts after rejecting 174 duplicate
groups. Its 9,376,417 byte-pair tokens count prompt and answer turns for
sizing. The new layer trains on word-level decisions, not next-token loss.
The parent and the optimizer state stay separate. The trainer checks all
111 parent tensors after exporting and reloading the complete model.

## Reproduce and audit

Start with the [1.2 environment, verified data and export](../nano12/README.md)
and the [local public cache](../../evals/PUBLIC.md). Use an unused experiment
directory and export location. The commands refuse to overwrite an existing
dataset or model.

```sh
PY=local/nano-env/bin/python
RAYON_NUM_THREADS=4 "$PY" -B -m model.nano13.prepare
cmp model/nano13/curriculum.json local/nano/experiment13/data/manifest.json
AXIOM_TEST_NANO_GPU=1 "$PY" -B -m unittest discover -p 'test_nano13*.py'
"$PY" -B -m model.nano13.train
```

A completed optimizer save can be restored by repeating the training command
before export. Even on this Mac, matching input data and seeds did not always
produce identical weights. The versioned CLI and comparison require the
original [candidate digest](candidate.json). A retraining run that differs
needs a distinct study identity and its own untouched evaluation.

Audit the original comparison with the private local weights, saved responses
and reports present. Run from the repository root.

```sh
PYTHONPATH=src local/qwen-env/bin/python -B -m evals.nano13 assess
PYTHONPATH=src local/qwen-env/bin/python -B -m evals.nano13_retention
```

The [controls](../../evals/nano13_controls.py) saved six ungraded runs on the
new packet before model selection. The [comparison](../../evals/nano13.py)
checks their [digests](../../evals/nano13_pins.json) and the earlier reports.
Only prompt IDs and text cross into the [inference worker](../../evals/nano13_worker.py).
Each complete inference is stored before grading. Grading can resume from that
file. Partial inference is held in memory until the packet completes.
The [result digests](../../evals/nano13_results.json) protect the original
public grades without rerunning code. Exact and JSON answers are graded again
during assessment. Weight files, optimizer state, generated training data and
raw completions remain local and outside version control.
