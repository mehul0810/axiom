# Axiom 4.5 numerical language experiment

**Reject for promotion.** Keep [4.4](../nano44/README.md) as the reference.
The new decoder returned an integer on 25/32 blind questions, up from
2/32 for its starting decoder. It solved one question and zero complete
pairs. All three UNKNOWN predictions were wrong. Four prompts required
UNKNOWN. Format improved, with little evidence of semantic transfer.

## Matched results

| Correct | 4.4 | 4.5 direct | 4.5 broad route | 4.5 explicit route | Pythia 70M | SmolLM2 135M | Raw Qwen3.5 4B |
|---|---:|---:|---:|---:|---:|---:|---:|
| Seven public subsets /143 | 8 | 1 | 8 | 8 | 0 | 4 | 91 |
| Reading /80 | 16 | 18 | 16 | 16 | 0 | 0 | 50 |
| Integer-list Python /48 | 35 | 20 | 31 | 35 | 0 | 0 | 42 |
| Independent numerical panel /32 | 0 | 1 | 1 | 1 | | | |
| Development /1,274 | 395 | 222 | 363 | 392 | | | |

Peers use the archived [matched comparison](../nano42/README.md).
The study regenerated 4.5 first answers and regraded public, reading and
Python controls. The seven BFCL passes come from the assisted 4.4 path.
Direct inference passed one IFEval question. All variants scored zero on
GSM8K. The new blind panel has no peer measurements.

The [sealed comparison](results.json) used direct neural generation or
the broad numerical route with 4.4 otherwise. Broad routing sent 24 Python
prompts to the numerical decoder and lost four passes. A [separate
control](select.py) requiring explicit numerical output preserved those
passes. It still lost three guard and four task answers, gaining four
other development answers. Direct reading improved by two in aggregate
while losing ten individual passes. See [individual changes](retention.json).
All routes are research comparisons on cached first outputs. No runtime
default changed.

## Method and limitations

The frozen general decoder used by 4.2 comes from 4.1. A new rank-16
attention adapter trained 614,400 parameters without the function-call
adapter or integer matcher. Direct answers use no numerical parser.
The matching bare decoder solved 0/32 blind questions. The integrated
4.4 control also solved zero. These small counts do not demonstrate a
reliable improvement.

One fixed pass used 8,192 pairs from eight synthetic question patterns.
They cover retrieval, signs, direction, arithmetic, units, pairs,
negation and missing information. The builder uses known quantities,
programmatic answers, uniqueness checks and reserved prompt screening.
The narrow vocabulary and template coverage limit generalization.
Rehearsal used pinned earlier training turns. Teacher supervision matches
target probabilities. Conflicting gradients were projected before AdamW.
[Fit](fit.json) records 37,816 answer tokens plus 19,672 rehearsal targets,
354 updates, 82.46 seconds of optimization and 3.14 GiB peak MLX allocation.
The independent author supplied only the panel hash and count before
training. The fit reads no panel content. Separation is procedural.

## Verification

On the original Apple Silicon host use the project Python environment
with PYTHONPATH=src. Run `python -B -m evals.nano45_report` for local
hashes and transition totals and `python -B -m unittest test_nano45`
for scoring and routing regressions. The study ran model.nano45.seal,
model.nano45.fit, evals.nano45 and evals.nano45_retention in order.
The last two use existing isolated graders. First responses, training
records, weights and blind inputs remain local.
