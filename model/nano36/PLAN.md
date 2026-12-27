# Nano 3.6 study plan

Use the original frozen 3.5 and no other model inside Nano. Retain
its installed predecessor unchanged. Keep weights, natural source
material, raw answers and code submissions local. Do not tune the
model or select a checkpoint after observing comparisons.

First require six identical gradients and losses with the original
3.5 first masked batch and starting parameters. Use dense embedding
gradients in training, ordinary lookups at inference and a shared
encoder for abstention, source words, routing and compositional
Python. Train on screened Axiom prompts, verified human article spans,
contrasting evidence and independently executed program references.
Give missing evidence its own supervised decision. Generate programs
from predicted slots in a bounded grammar. No testing candidates at
inference or fallback to peers.

Use seed 3601 and the last of eight supervised passes, batch size 64.
Compare independent short fits for seeds 3601 and 3602, then require
a complete second fit in a separate process. Match exact weights,
vocabulary, batch order, training losses, inputs and settings. Only
timing and memory are observational. Repeat a bounded inference packet.
Keep all failures visible.

Use independent 40-story pairs with a crossover wording and 40 matched
answerable and missing pairs. Freeze the four controls separately from
Nano 3.6. Compare against 3.5, Pythia 70M, SmolLM2 135M and raw
Qwen3.5 4B. Report exact answers separately from four-choice ranking.
Require improvement on complete abstention pairs and missing facts
without a lower answerable score. Require more reasoning successes,
a positive lower bound on the paired 95% interval for new free answers,
more complete stories and more questions correct in both wordings.
Require a positive lower bound on the ranking benefit of seeing the
passage and no aggregate loss in either wording.

Require a gain on Python tasks solved under both descriptions on the
fixed set and fresh held-out combinations. Preserve previously correct
individual results on the 743 generated tasks including seven public
subsets, 2,176 sequences, earlier exercise checks, 888 reading items
including alternate word boundaries, 80 familiar prompts, 3.5 language
development checks and the withheld coding predicate. Preserve prose
loss on 331 paragraphs. No loss can be canceled out by gains. Failures
keep the experiment out of the installed system.
