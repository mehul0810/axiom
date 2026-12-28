# Axiom 4.2

Research checkpoint only. The goal was a higher first-response score on
the seven fixed public subsets with no lost 4.1 passes. This experiment
targets Python keyword calls. The public packet has been used repeatedly.

## Intervention

The [4.1 model](../nano41/README.md) stays frozen. Rank-16 updates to
attention input and output projections add 614,400 trainable parameters.
The single-request research runtime loads two copies of the 75M decoder.
A lexical rule selects the adapted decoder for call requests with explicit
integer signatures. It holds that choice through generation. The rule can
misread intent and leaves untyped calls on 4.1. There is no answer repair,
tool invocation, external teacher or retry. The shared replay worker uses
its old 4.0 progress label. The model and runtime hashes in the
[first-response record](../../evals/nano42_first.json) identify this run.

One pass covered 8,192 synthetic requests screened against reserved
material. Each target was parsed and checked for exact integer keyword
bindings without executing calls. These checks verify the mapping from
generated fields, not independent human interpretation of each request.
Only completion tokens and end markers contributed to task loss.
The [fit](fit.json) records 144,280 such targets and 13,391 rehearsal
targets from pinned 4.1 training records. Rehearsal matches the frozen
teacher's probability of the indicated token versus all alternatives.
On 133 of 309 steps the task gradient opposed rehearsal. Project the
conflicting component out and add 0.2 times the rehearsal gradient before
clipping and AdamW. This does not guarantee retention after optimization.
The two protections were tested together, so their separate effects are
unknown.

## Verification

With PYTHONPATH=src in the project's Python environment, use
`python -B -m unittest test_nano42` for CPU tests. On the original Mac,
`python -B -m evals.nano42_report` checks the archived packets and
`python -B -m evals.nano42_probe` recounts the separate manual probe.
The study ran model.nano42.check, model.nano42.train, evals.nano42
with --grade and evals.nano42_probe. Fitting and grading refuse to
overwrite existing records. Weights and generated text remain local.

## Results

| First responses | 4.0 | 4.1 | 4.2 | Pythia 70M | SmolLM2 135M | Raw Qwen3.5 4B |
|---|---:|---:|---:|---:|---:|---:|
| Seven public subsets /143 | 1 | 1 | 5 | 0 | 4 | 91 |
| Reading /80 | 16 | 16 | 16 | 0 | 0 | 50 |
| Reasoning within reading /60 | 8 | 8 | 8 | 0 | 0 | 30 |
| Integer-list Python /48 | 35 | 35 | 35 | 0 | 0 | 42 |
| Both descriptions /24 | 11 | 11 | 11 | 0 | 0 | 18 |

[First answers](../../evals/nano42.json) were compared with regraded
4.1 responses. The [earlier controls](../nano41/README.md) are archived.
All 20 BFCL responses changed. Single calls rose from 1 to 17, correct
function names from 0 to 11 and exact keyword mappings from 0 to 4.
Calls were parsed without execution. The IFEval pass survived and the
other five public subsets remained at zero. No prior pass was lost.
Reading and Python outputs were identical. None of 1,274 development
prompts activated the adapter, so retention there follows from routing.

On 64 generated requests with withheld identifiers and phrasing, 4.1
solved zero and 4.2 solved 14. The denominator includes 11 untyped
requests handled by 4.1. Both models scored zero on the twelve
[hand-written requests](../../evals/nano42_probe.json) written after
freezing the model. They mix unfamiliar phrasing, reordered inputs and
implicit values. This small diagnostic is not a blind external evaluation.

Keep the checkpoint experimental. Before more training, freeze a blind
panel of paired instructions varying wording, value order and implicit
quantities independently. Compare both models without changing routing.
Track function copying and argument binding separately. For background on
completion loss see the [TRL training guide](https://huggingface.co/docs/trl/sft_trainer).
