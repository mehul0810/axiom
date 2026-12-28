# Nano 3.9 development pilot

**Rejected for adoption.** No installed weights or prior checkpoints changed.
The [plan](PLAN.md) stops training at the first failed development comparison.
We still ran the requested diagnostic replay on existing questions. No new
independent panel was opened.

## P0 changes

The [decoder](__init__.py) lets the causal model take over when its first
token exceeds 55% probability, decodes to a different alphabetic word in
the prompt and the encoder proposes a word. This heuristic can challenge
an abstention. It can match instructions as well as evidence and does
not estimate confidence in a whole answer. It leaves programs alone.

The training gate compares individual complete answers, including the
end marker given correct preceding tokens. A single lost success vetoes
advancement. The [pilot](pilot.json) gained nine and lost eight guard
answers in both paths, going from 303 to 304 of 864. Base article answers
rose from 15 to 18 of 128. With the encoder, they stayed at 50 with one
gain and one loss. Base language and arithmetic fell from 42 to 39 of
282. Development prose loss rose from 5.4251 to 5.4433.

## Training and replay

[Training](train.py) continued the complete 3.8 causal weights for 121
updates on 204,431 next-token targets. The four 512-example groups reuse
the [verified training partitions](../nano38/README.md). Reading prioritizes
article questions. The Python sample comes from the earlier checked
program families. The pilot tests a small continuation on existing data.
It introduces no new sources and uses no peer outputs for training.
The inherited batch schedule uses seed 3801 and MLX uses 3901.

| Correct | Nano 3.8 | Nano 3.9 | Pythia 70M | SmolLM2 135M | Raw Qwen3.5 4B |
|---|---:|---:|---:|---:|---:|
| Seven public subsets /143 | 1 | 1 | 0 | 4 | 91 |
| Repeated reading /80 | 15 | 14 | 0 | 0 | 50 |
| Reasoning within reading /60 | 7 | 7 | 0 | 0 | 30 |
| Fixed Python requests /48 | 17 | 32 | 0 | 0 | 42 |
| Python under both wordings /24 | 6 | 8 | 0 | 0 | 18 |

The [replay](../../evals/nano39.json) uses verified [3.8 controls](../nano38/RESULTS.md).
Of 143 public answers, 46 changed. Both Nano versions passed only one
IFEval question. The pilot lost a literal reading answer with no gains.
On the [Python exercises](../../evals/nano39_code.json), specifications rose
from 6 to 18 and emails from 11 to 14. Re-executing both saved sets with
the same isolated grader confirmed 21 gains and six lost email passes.
These tasks cover integer lists. There were no public coding passes.

Use the project Python environment with PYTHONPATH=src and run
`python -B -m unittest test_nano39` to check the gates and aggregate
evidence. Weights and answers remain local. The training and evaluation
modules write once. After fitting, a baseline digest check and safe
checkpoint retry handling were added. The observed starting digest matched.
The training run was not repeated. A future trial should separate decoder
and training effects and rehearse matched instruction variants.
