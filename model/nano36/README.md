# Axiom Nano 3.6

[Results](RESULTS.md) · [Study plan](PLAN.md) · [Training inputs](data.json) ·
[Fit](fit.json) · [Independent repeat](reproduction.json) · [Model identity](candidate.json)

Nano 3.6 adds a four-layer encoder to the frozen [Nano 3.5](../nano35/README.md)
decoder. It learns when to preserve the parent, select a word, return
`unknown` or construct a short Python program. The installed model is
unchanged. Pythia, SmolLM2 and Qwen only supply comparison responses.

## Inspect the comparison

Use the project Python environment from the repository root. The
default report checks the committed aggregates and their source
identities. Reading the report requires no local questions or weights.

```sh
export PYTHONPATH=src
PY=local/qwen-env/bin/python
"$PY" -B -m evals.nano36_report
"$PY" -B -m unittest discover -q -p 'test_nano36*.py'
```

On the training Mac the following commands verify the checkpoint
and run it directly. The CLI prints generated code as text. Check
any answer before using it.

```sh
"$PY" -B -m model.nano36 --check
"$PY" -B -m model.nano36 --ask 'Beth found the scarf. Ana found the lamp. Who found the scarf? Use unknown for missing facts.' --max-tokens 12
"$PY" -B -m model.nano36 --ask 'Write process(values) in Python. Keep multiples of 4 and double each one. Return the list in input order.' --max-tokens 96
```

## What the model learns

| Supervision per pass | Prompts |
|---|---:|
| Select a source word | 35,079 |
| Explicit missing evidence | 4,178 |
| Integer-list programs | 13,568 |
| Keep the parent prediction | 5,914 |
| Total | 58,739 |

[Admission](prepare.py) checks unique normalized prompts and screens
against historical and current assessments. Of the 58,739 prompts,
42,195 also appeared in the screened 3.5 training set. The other
16,544 are new. Reusing earlier examples helps rehearse skills.
These counts include correlated variants.

The reading set includes 2,609 human questions from the previously
screened [Stanford SQuAD training split](../nano35/README.md).
The source and attribution are documented there. No new downloads
or model-generated labels are used. The [new contrasts](evidence.py)
vary role assignments, order, question direction and distracting
facts. For 2,688 new matched pairs a different statement replaces
a required fact. The number of statements stays constant. A resolver
checks the labels from the rendered statements. Another 4,608 prompts
vary temporal or relational order. Automatic checks establish specific
properties and cannot guarantee that every example is unambiguous.

The [Python curriculum](coding.py) covers 848 distinct functions under
16 instructions each. The 24 development functions have two descriptions
each. Ten isolated reference checks per function cover empty input,
zero, signs, repeated values, ordering and transformation. The held
combinations exclude three transforms for divisor nine, across both
polarities and four output modes. The earlier held predicate that
excludes multiples of six also stays out of training.

The model predicts five fields for a Python program. They describe the
family, operand, operation, argument and output order or reduction.
A bounded renderer turns compatible predictions into Python. It
accepts no text from the user. Syntax and primitives are shared across
training and evaluation. Success measures composition within this
grammar. There is no code execution, search over alternatives or
comparison with a reference at inference.

## Architecture and limits

The [encoder](network.py) uses 128 hidden dimensions, four heads per
layer and rotary positions. Inputs use a 1,024-word training vocabulary
plus [surface and question features](features.py). The parent keeps
its byte-pair tokenizer. Dense matrix multiplication during training
avoids accumulating gradients into repeated embedding indices.
Inference reads the same table directly.

The [decoder](decoder.py) uses the existing 3.5 cache and causal
response boundary. A proposal needs a routing probability of 0.985.
Selecting a source word requires probability 0.96. A confident first
parent token that starts a prompt word blocks source word selection.
Explicit abstention requires both a question mark and the word
`unknown` in the prompt. The program path requires `process` and at least 0.95
probability for each of the five fields. An uncertain, incompatible
or oversized proposal leaves 3.5 in control.

The update sees at most 191 lexical tokens. The full proposal must
fit within the first 640 parent tokens. On active steps the update
assigns 98% of the probability to the proposed token and retains 2%
of the parent distribution. The route and confidence tests do not
guarantee correctness.

## Recheck locally

These commands require the original local weights, screened corpus,
first responses and isolated execution environment. They never replace
the recorded runs. The full recount verifies matching saved submissions
and grading decisions without re-executing generated code.

```sh
"$PY" -B -m evals.nano36_gradients
"$PY" -B -m model.nano36.prepare
"$PY" -B -m model.nano36.runtime
"$PY" -B -m evals.nano36_report --recount
"$PY" -B -m evals.nano36_reference
"$PY" -B -m evals.nano36_diagnosis
```

The last two commands check the separate CPU prose reference and
the reading and coding diagnostics. Both require local inputs.
The CPU command uses the same paragraphs and loss calculation as
the [Metal probe](../../evals/nano36_prose.py). Its result is separate
from the original Metal measurements. The diagnostic replays the
80 primary answers on Metal and examines previously submitted
programs as syntax trees. It never runs the generated programs.

For a new experiment use distinct output paths. The original training
order was `model.nano36.prepare`, `model.nano36.train`, then
`model.nano36.train --reproduce` in another process. A separate
`model.nano36.runtime` step checks the fit and repeated inference
before writing the model identity. Reproduction refuses to replace
an existing confirmation. The raw training and evaluation files
remain under `local/nano/experiment36`. Keep the referenced 3.5
files as well.
