# Axiom Nano 3.7

[Results](RESULTS.md) · [Study plan](PLAN.md) · [Training inputs](data.json) ·
[First fit](fit.json) · [Repeat](reproduction.json) · [Checkpoint](candidate.json)

This research model runs one trained question and program encoder on
the frozen [3.1 causal language model](../nano31/README.md). It replaces
the five successive updates from 3.2 through 3.6. The comparison uses
the original [Nano 3.6](../nano36/README.md) checkpoint separately.
Pythia, SmolLM2 and Qwen supply comparison answers only.

## Inspect the evidence

From the repository root with the project Python environment, run

```sh
export PYTHONPATH=src
PY=local/qwen-env/bin/python
"$PY" -B -m evals.nano37_report
"$PY" -B -m unittest discover -q -p 'test_nano37*.py'
```

The report checks the recorded metrics and identities without loading
weights or private responses. A failed study criterion means the
experiment is ineligible for adoption. A successful report check
means the evidence is internally consistent.

## Try the local checkpoint

These commands require the original local assets on the training Mac.

```sh
"$PY" -B -m model.nano37 --check
"$PY" -B -m model.nano37 --ask 'Lou owns a red bag. Mina owns a blue bag. Which colour bag belongs to Lou? Answer with a single word.' --max-tokens 12
"$PY" -B -m model.nano37 --ask 'Write process(values) in Python. Subtract 2 from each integer and return the results in input order.' --max-tokens 96
```

Check responses before use. The CLI returns code as text and does
not execute it. The experiment does not change the installed CLI.

## Training data

| Supervision per pass | Prompts |
|---|---:|
| Copy a single word | 40,420 |
| Explicitly answer `unknown` | 4,928 |
| Predict a program | 20,296 |
| Keep the causal language output | 6,010 |
| Total | 71,654 |

[Admission](prepare.py) rechecks earlier exclusions and the new
independent stories. Normalized prompt identities match 58,530 prompts
from the previous curriculum. The remaining 13,124 are new. Many
prompts share a structure. Unique wording alone does not establish
diversity or label quality.

The [reading data](evidence.py) use the previously screened
[Stanford SQuAD 2.0 training source](../nano35/README.md). Paragraphs
with duplicated normalized questions are excluded, removing 17 earlier
examples. The new data add 750 pairs from the admitted training
paragraphs. Each has a human answerable question and a human-marked
unanswerable one with a plausible distractor at a checked text offset.
The distractor never becomes a gold answer. These rows share passages
with existing training material. The article development split remains
separate by title.

Another 4,608 examples cover two and three linked relations in both
directions. A single changed relation switches the answer. A separate
resolver reconstructs all edges from the rendered facts, rejecting
missing or ambiguous links and checking the expected answer. The
training generator and independent evaluation author use separate
stories. No peer model supplies training labels.

The [program curriculum](coding.py) predicts five symbols for short
Python functions on integer lists. The renderer supports shifting every
value, mapping, filtering, and modifying selected values while retaining
the others. It rejects incompatible symbols. Ten isolated checks per
function cover 1,283 training functions and 24 development functions.
The newer controls withhold selected conditional edits for divisor eight
in both polarities and four output modes. The 96 unsupported requests
train the existing preserve action. They do not guarantee a refusal.

The [behavior tests](../../test_nano37_coding.py) found 12 functions
in the 3.6 training set with the same effects as earlier 3.0 exercises.
We excluded those functions and a new sum-of-squares equivalent from
3.7 training. Earlier exercises measure retention. Their scores cannot
establish unseen performance.

## Model and reproducibility

The [encoder](network.py) has four attention layers. It refines a
question representation twice by attending to the context before
scoring source words and actions. [Prompt features](features.py)
measure word repetition, distance to question terms and links between
sentences. The word vocabulary comes entirely from training. A dense
embedding reduction is used during training for repeated indices.

The [decoder](decoder.py) makes one decision using only the prompt.
A confident first token from the language model no longer vetoes a
complete word. An action requires probability 0.90, a source word 0.55
and each program field 0.80. The explicit abstention action requires
`unknown` anywhere in the parsed prompt, including the passage.
The program action requires `process`. The decoder never searches
programs or tests a prediction against reference answers at inference.

The encoder supports up to 191 lexical tokens. The proposal must fit
the inherited 640-token response boundary. Outside those limits or
when confidence is insufficient, the language model supplies the
answer. Within an accepted proposal, the distribution assigns 98%
mass to its next token and mixes in 2% from the language model.

The [training schedule](../nano_lab/replicate.py) uses two short
repeatability checks, a full fit, then an independent process for a
second full fit. The original order was `model.nano37.prepare`,
`model.nano37.train`, `model.nano37.train --reproduce`, then
`model.nano37.runtime`. Each step is a Python module. Preserve
`local/nano/experiment37` and its dependencies. Completed fits and
first answers are protected from replacement. Use distinct output
paths for a new study.

## Recount local evidence

The following commands verify local checkpoints and first answers
against the saved evidence. Recounting checks the recorded isolated
execution decisions without rerunning generated code.

```sh
"$PY" -B -m model.nano37.runtime
"$PY" -B -m evals.nano37_reference
"$PY" -B -m evals.nano37_report --recount
```
