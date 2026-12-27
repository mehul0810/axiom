# Axiom Nano 3.3

Nano 3.3 is an experimental 76,539,949-parameter standalone decoder for
testing whether a small model can follow changes in a question or the
facts in a passage. It shares the frozen [Nano 3.2r](../nano32/README.md)
checkpoint. The default CLI and installed models are unchanged.

[Results and decision](RESULTS.md) · [Acceptance plan](PLAN.md) ·
[Data manifest](data.json) · [Training record](fit.json) ·
[Model identity](candidate.json)

## Inspect the comparison

Run this from the repository root with the project Python dependencies.
The default report verifies the checked-in aggregates without loading a
checkpoint or executing a model response.

```sh
export PYTHONPATH=src
PY=local/qwen-env/bin/python
"$PY" -B -m evals.nano33_report
```

## Try the research checkpoint

These commands require the private weights and support table on the
training Mac. Generation requires Metal. Treat generated text as
untrusted. The decoder never runs its own output.

```sh
"$PY" -B -m model.nano33 --check
"$PY" -B -m model.nano33 --ask "Pia carried the box. Ben brought the stool. Who carried the box? Reply in one word." --max-tokens 12
```

## Training data

| Admitted prompts per pass | Count | Supervision |
|---|---:|---|
| New scenes | 18,432 | Copy the answer, distinguish the alternative and stop |
| Prior screened passages | 3,012 | Same objective |
| Earlier tasks | 5,312 | Preserve the parent response |
| Independent logic | 1,446 | Preserve the parent response |
| Other response formats | 1,152 | Preserve the parent response |
| **Total** | **29,354** | **55,716 target tokens including end markers** |

The [scene generator](narratives.py) uses 12 authored families with
different roles, entities and phrasings. It rotates fact order and
checks the binding between each clue and its entity. In 2,304 pairs
one question changes or two facts exchange their subjects. Each
member gets four instructions, split between question-first and
passage-first layouts. These are procedural variations of shared
patterns. The number of independent contexts is much smaller than
the number of prompts.

The [lesson builder](lessons.py) also reuses 384 contrasts from the
earlier training split. [Admission](prepare.py) requires a unique
tokenized span for each answer and distractor, excludes ambiguous
matches and drops a whole four-prompt group if one member fails.
Fifteen such groups were dropped. Checks cover repeated prompts,
reserved material and shared passages or long fragments. A separate
development set contains 96 pairs from three other families under
two different instructions. The [independent test](../../evals/nano33_blind.py)
was fixed before training. Only training groups enter the optimizer.

Rehearsal examples teach the reader to abstain. They supply no answer
tokens. The logic prompts include ordering and entailment. Other
formats use familiar reading scenes with explanation, quotation or JSON
requests. Pythia, SmolLM2 and Qwen supplied no training weights or labels.

## Model and limits

The [reader](network.py) adds 775,042 parameters. It reuses the frozen
embeddings and the four-layer, 128-wide [prefix transformer](../nano32/network.py)
design. It links words shared by the question and passage and records
local sentence boundaries. The prompt can attend in both directions.
The generated answer can only see the prompt and its own past and
current tokens. The training loss rewards the exact source positions
and end marker, favors the intended mention over its paired alternative
and trains a confidence score. During training, 15% of interior prompt
embedding vectors are randomly masked. The copy labels stay intact.

The new distribution can copy tokens or stop. The decoder combines
votes for repeated tokens. Its weight rises with the confidence score
between 6 and 10 and the strongest token vote between 0.35 and 0.70.
At the first answer position it preserves the parent's alphabetic
choice when that token occurs in the prompt. Later it preserves stops
and unspaced alphabetic continuations present in the prompt. This
can also protect wrong choices. Only the first 256 positions in the
2,048-token window can change. An external solver never chooses
the answer.

## Reproduce the experiment

These commands require the original local inputs. The full recount
checks the hashes of private first responses and grading decisions.
It does not generate replacements. The diagnostic replays development
prompts and measures the reader's source selection. Reproduction
retrains in temporary storage and compares the update order, curve and
weight digest. The original checkpoint is never overwritten.

```sh
"$PY" -B -m model.nano33.prepare
"$PY" -B -m model.nano33.train --smoke
"$PY" -B -m model.nano33.train --reproduce
"$PY" -B -m evals.nano33_report --recount
"$PY" -B -m evals.nano33_diagnostic
"$PY" -B -m unittest discover -q -p 'test_nano33*.py'
```

For the original run, [training](train.py) used the last update after
eight passes, batch size 32, seed 3301 and peak learning rate 0.001.
The [runtime](runtime.py) verified the parent, training files, complete
schedule and weight digest. [Reading](../../evals/nano33_reading.py),
[execution](../../evals/nano33_tasks.py) and
[historical replay](../../evals/nano33_replay.py) record first responses
before scoring. The local experiment directory is `local/nano/experiment33`.
Private inputs, responses and weights stay outside Git.
