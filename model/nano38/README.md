# Axiom Nano 3.8

[Results](RESULTS.md) · [Study plan](PLAN.md) · [Training inputs](data.json) ·
[Matched fits](fit.json) · [Repeat](reproduction.json) · [Parameter audit](audit.json)

This experiment tests whether updating the language model behind
[Nano 3.7](../nano37/README.md) helps on unfamiliar passages. The
[3.1 causal model](../nano31/README.md) starts both fits from identical
weights. The tokenizer, question encoder, program renderer, proposal
thresholds and decoding rules stay fixed. There is no peer inference
or search inside Axiom. Nothing here changes the installed model.

## Check the experiment

From the repository root with the project Python environment, run

```sh
export PYTHONPATH=src
PY=local/qwen-env/bin/python
"$PY" -B -m evals.nano38_report
"$PY" -B -m unittest discover -q -p 'test_nano38*.py'
```

The first command verifies the recorded comparison without private
artifacts or a GPU. Its exit status reports consistency. The eligibility
decision and individual failures describe model quality.

## Ask the local model

The following commands need the matching private files on the training
Mac. Use the same query for both paths. Review any generated code before
use. The CLI returns plain text and never runs generated code.

```sh
"$PY" -B -m model.nano38 --check
question='Nora brought figs. Ezra brought olives. What did Ezra bring? Answer with a single word.'
"$PY" -B -m model.nano38 --ask "$question" --max-tokens 12
"$PY" -B -m model.nano38 --base-only --ask "$question" --max-tokens 12
```

The base-only path excludes the 3.7 encoder. It can generate Python
with any signature. The integrated path also supports the earlier
bounded renderer for `process(values)`. A confident encoder proposal
gets at least 98% of the probability at each step. That prevents
the language update from changing those greedy responses. The
[trace](../../evals/nano38_trace.json) measures how often this helps
or overrides a correct answer on the independent reading panel.

## Training data and supervision

The [admission code](prepare.py) reads local, hash-checked training
partitions only for learning. It uses held material to reject overlaps
and to score development, with a disjoint evaluation panel. No peer
answers enter the optimizer. The training schedule has 49,688 distinct
records and 54,989 presentations. Repeated prose and rehearsal examples
appear at most twice. Variations on the same underlying program or
passage count as separate records.

| Training group | Presentations | Next tokens | Of which answer tokens |
|---|---:|---:|---:|
| Screened prose | 14,887 | 1,750,042 | 0 |
| Reading | 9,774 | 1,000,020 | 27,000 |
| Python | 8,005 | 750,070 | 223,278 |
| Arithmetic and extraction | 9,095 | 500,054 | 18,434 |
| Linked facts and order | 6,890 | 500,021 | 17,308 |
| Missing evidence | 2,641 | 250,109 | 5,282 |
| Earlier practice | 3,697 | 250,066 | 69,302 |
| **Each trainable configuration** | **54,989** | **5,000,382** | **360,604** |

- [Nano 3.5](../nano35/README.md) supplied screened paragraphs from
  the Stanford SQuAD 2.0 training split and earlier books. Article
  titles and book authors separate the corresponding held material.
- The [3.7 curriculum](../nano37/README.md) supplied 3,342 answerable
  article questions, other verified single-word answers, insufficient
  evidence, chains and temporal order. Preserve-only examples have no
  answer and are excluded.
- [Nano 2.9](../nano29/README.md) contributed checked calculations,
  earlier practice and 1,257 Python examples across 39 training families.
  These include 1,211 execution traces, 39 implementations and seven
  repairs. The other 6,748 coding prompts reuse checked list functions.
  Where a name changes, only the unambiguous declaration and matching
  request change. Each body is preserved. The 6,748 prompts cover
  1,264 distinct return statements by Python syntax tree.

An audit of the packed training records confirmed the 49,688 distinct
token sequences, with no exact matches in any of the four development
partitions. The arithmetic and extraction group has only 151 distinct
answer strings. The linked facts and order group has 194. Repeated
answers and program structures limit diversity even after prompt
deduplication. The source checks do not establish that every natural
language question has only one possible interpretation.

The [batch builder](learning.py) shuffles whole records within length
groups and then shuffles batches. Every lexical position, including
prompt text, predicts its next token according to causal order.
End markers count. Padding, begin markers and user and assistant role
markers are excluded as targets. Each answer shares 64 extra units
of weight uniformly across its tokens, including the end marker.
This emphasizes short responses without dropping prompt supervision.

## Model comparison

The [training module](network.py) exposes each parameter once. The
partial fit updates the last two of the original twelve layers and
both later output blocks, totaling 18,692,739 parameters. The full
fit enables all 74,986,116 language parameters. Its tied embedding
receives gradients from inputs and outputs. The secondary lexical
lookup alone is detached to avoid unordered additions on repeated
indices. Full training uses a dense embedding reduction on Metal.
A separate calculation checks that the optimized token probabilities
match those from the reloaded inference model.

Each fit uses 2,755 updates, seed 3801, a 2,048-position padded batch
budget, AdamW, gradient clipping at 1, 120 warmup updates and cosine
decay from a nominal peak of 0.000015. Both configurations repeat the
first eight updates before the main run. The [training harness](train.py)
compares the order and exact loss and weight digests. Development prose
loss is summed in fixed order with double precision on the host.

The unmodified language model is the frozen control. Selection minimizes
the number of lost answers on the 864 development guard questions, then
maximizes exact responses across 128 article questions and 282 language
and numerical questions. Lower loss on 520 development paragraphs breaks
ties. Exact development answers require every token including the end
marker given the correct preceding tokens. Only the independent tests
measure free generation on fresh stories. The selected fit is trained
again in a separate process before any candidate evaluation.

## Reproduce and verify

The original run prepared the training data and collected the controls
separately, then ran `model.nano38.train`, `model.nano38.train --reproduce`,
`model.nano38.audit` and `model.nano38.runtime` as Python modules.
Use an isolated study directory for new experiments. The original input
sources, peer snapshots, generated responses, grader records, weights and
prior model dependencies remain local. Completed evidence is protected
against replacement.

With the local inputs, run the following from the same environment.
Rebuilding checks the packed file byte for byte. Add `--restore` only
when the local packed data is missing. Recounting validates previously
recorded execution verdicts without running generated programs again.

```sh
"$PY" -B -m model.nano38.rebuild
"$PY" -B -m model.nano38.runtime
"$PY" -B -m evals.nano38_reference
"$PY" -B -m evals.nano38_syntax
"$PY" -B -m evals.nano38_report --recount
```
