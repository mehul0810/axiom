# Axiom Nano 3.5

[Results](RESULTS.md) · [Study plan](PLAN.md) · [Data admission](data.json) ·
[Training record](fit.json) · [Checkpoint](candidate.json)

This research checkpoint adds a shared word encoder to the original
[Nano 3.4](../nano34/README.md). The 3.4r trial remains separate.
The parent weights and the installed CLI are unchanged. The external
models supply comparison answers only.

## Inspect the results

From the project root with the local Python dependencies available,
the default report validates committed aggregates. No model weights
or raw examples are required to read it.

```sh
export PYTHONPATH=src
PY=local/qwen-env/bin/python
"$PY" -B -m evals.nano35_report
"$PY" -B -m unittest discover -q -p 'test_nano35*.py'
```

On the training Mac with the experimental files in place, use the
following commands for standalone inference. Only generation needs
Metal. Text and code may be wrong. The model never runs its answers.

```sh
"$PY" -B -m model.nano35 --check
"$PY" -B -m model.nano35 --ask 'Lena found a coin. Neil found a ring. Who found the coin? Answer in one word.' --max-tokens 12
"$PY" -B -m model.nano35 --ask 'Write process(values) in Python. Return the squares of the even integers in input order.' --max-tokens 96
```

## Curriculum

The [screening code](prepare.py) checks the identity of previous
inputs and excludes exact matches, protected prompt shapes and
12-word fragments. The earlier affine program exercise holds out
specific operand combinations while sharing syntax. Its check keeps
the numbers intact. The dedicated public and historical benchmark
filters still apply. Admission stops if an input changes.

### Natural text and questions

[Stanford SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/),
by Rajpurkar, Jia, Liang and contributors, includes questions written
about Wikipedia passages. Stanford lists the dataset under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
Credit for article text belongs to the Wikipedia contributors.
Use the [training split](https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v2.0.json)
only. The ignored copy lives at `local/nano/experiment35/train-v2.0.json`.
The [source filter](corpus.py) pins its SHA-256 digest. This experiment
does not score SQuAD as a public benchmark.

The local processing selects paragraphs and rewrites the surrounding
answer instruction. It checks text length and variety, rejects markup,
splits by article title before vocabulary fitting, and requires a
single answer at the annotated offset with a unique eligible word.
It omits unanswerable questions and multiword answers.
Automatic checks cannot certify every author's judgment.

The 10,407 masked-language examples contain 7,890 article paragraphs
and 2,517 passages from the earlier [book training split](../nano29/README.md).
The supervised split has 2,609 human questions on 366 articles. The
128 development questions use 39 other articles. The field
`language.question_articles` in the admission record counts candidate
titles before the cap and final overlap filter. The [coverage
check](../../evals/nano35_ablation.py) counts represented titles.

### Supervised prompts per pass

| Group | Prompts |
|---|---:|
| Article questions | 2,609 |
| New paired accounts | 6,912 |
| Prior direct associations and linked facts | 7,542 |
| Prior paired scenes and passages | 10,720 |
| Prior quotation tasks | 2,508 |
| Python programs | 11,712 |
| Missing evidence and prior skill rehearsal | 9,400 |
| **Total** | **51,403** |

The [new accounts](accounts.py) change participants and questions
across 18 authored scenes. The paired prompts share structures and
are correlated. The 9,400 rehearsal examples teach the model to
leave the parent in control. These include 1,490 prompts with a
missing fact. They give no direct target for generating an abstention.

The [program curriculum](coding.py) adds informal descriptions of
392 previous arithmetic functions and 288 new list transformations.
It combines selection, mapping and aggregation. The 680 training
functions and 24 development functions each passed ten isolated
reference checks. The model never trains on the development
functions. One filter predicate is withheld across every output mode.
Numbers, other predicates and the general syntax remain familiar.

## Architecture and boundaries

The [encoder](network.py) uses five shared transformer layers with
128 hidden dimensions, four attention heads and rotary positions.
An 8,192-entry word vocabulary supplements the existing byte-pair
tokenizer. [Word features](features.py) include casing, occurrence
counts, question membership and links between sentences. A masked
word objective initializes the language layers. Joint training then
combines a three-way routing loss with source-word prediction and
causal Python token generation. Each prompt can attend to its own
words. Only preceding program symbols are visible to a code position.

The [decoder](decoder.py) computes an update using the user prompt.
Its scope is a single alphabetic answer to a question or a Python
function named `process`. It only attempts an update within the first
640 parent tokens and up to 191 lexical prompt tokens. A complete
proposal must fit. A confidence of 0.985 is required for routing
and 0.70 for a word. A confident first parent token matching a
prompt word suppresses an extractive update. This check cannot
establish that the full parent answer is correct.

Python generation uses an alphabet learned from the training programs,
a 64-symbol limit, minimum symbol probability 0.55 and geometric mean
probability of at least 0.98 including the stop. The model generates
its own program symbols without looking up a reference or testing
alternatives. During an active update, each predicted token receives
98% of the probability mass and the remaining 2% comes from the parent.
Otherwise the original distribution passes through.

## Recheck on the training Mac

The following commands require the private parent, previous evaluation
files and local corpus. Admission rechecks the authored program
references in isolation. Reproduction uses temporary storage. The
recount verifies recorded submissions and execution verdicts without
executing the generated code again.

```sh
"$PY" -B -m model.nano35.prepare
"$PY" -B -m model.nano35.train --smoke
"$PY" -B -m model.nano35.runtime
"$PY" -B -m evals.nano35_tasks
"$PY" -B -m evals.nano35_replay
"$PY" -B -m evals.nano35_report --recount
"$PY" -B -m evals.nano35_code_analysis
"$PY" -B -m evals.nano35_missing
```

These two strict checks returned nonzero in the recorded experiment.
The first detected a difference in a paragraph loss during replay.
The second detected training differences beyond timing and peak
memory. See [the measurements](RESULTS.md) before interpreting them.

```sh
"$PY" -B -m evals.nano35_repeat
"$PY" -B -m model.nano35.train --reproduce
```

The [reading comparison](../../evals/nano35_reading.py) seals independent
controls first. Each candidate run separately records development,
programming, replay and reading outputs under `local/nano/experiment35`.
Collection refuses to replace first answers. Keep both the 3.4
files and the 3.5 files for local verification. Git contains the
source and aggregate evidence only.
