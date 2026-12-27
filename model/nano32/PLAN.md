# Nano 3.2 acceptance plan

Train a learned correction to the frozen standalone 3.1 decoder. Use
a bidirectional prompt representation with causal answer prediction,
including a position loss for annotated source spans. Preserve the
original tokenizer, context and generation interface. No task parser,
external teacher, retrieved answers or execution during inference.

Teach multiple phrasings for each operation. Use the same semantics with
different questions and the same question after swapping two facts.
Balance source positions within lesson families. Include original,
checked relationships and screened reading examples. Verify every
distinct target program on ten independent inputs. Rehearse only prior
training prompts, including arithmetic, formatting and coding. Use a
separate loss to suppress the correction on those prompts. Check
held-out content, earlier tests and answer spans before fitting.

Use seed 3201, batch size 32 and eight complete passes with a peak
learning rate of 0.001. Freeze the last update before scoring any
test item. No weight or threshold selection on evaluation responses.
Use the identical 2,048-token context and greedy decoding for both
Nanos. Use unmodified Pythia 70M and SmolLM2 135M and the same raw
Qwen3.5 4B reference as in 3.1. No resampling or answer repair.

The main reading endpoint uses 40 new independently authored pairs.
Hold out two instruction styles and report each separately. Distinguish
fact swaps from changed questions. Measure single exact answers, both
answers in each pair and four-way rankings with and without the passage.
Generate without supplying choices, with a 32-token ceiling. Resample
whole pairs for the 95% interval on exact gains. Measure both unseen
styles on the same 24 withheld Python functions. Cap generation at 96
tokens and run controls and first submissions in isolation. The primary
coding measure counts only functions passing under both styles.

Require more correct reading answers with a strictly positive lower
paired interval, more complete pairs, no net reading decrease within
either style, and gains on both-style Python success without a net
decrease in either coding style. Require no lost prior successes.
Replay 743 historical responses including 143 public items, 2,176
complete sequences, 331 prose paragraphs, all 328 previous reading
questions, both 48-item exercise packets and both coding diagnostics
from 3.1. Preserve prior exact and ranked reading successes under the
original comparison boundaries. Require no increase in prose loss.
Keep existing models installed regardless of this experiment's outcome.
