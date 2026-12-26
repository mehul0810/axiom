# Nano 1.5 experiment

Use Nano 1.3 as the retention baseline. Nano 1.4 failed retention and
remains a separate comparison. Keep the original checkpoints, command
defaults and two-billion-token campaign unchanged. Use no external teacher,
Qwen training data, tools, web corpora or benchmark answers during training.

## Method

Train a separate small model component on validated pairs. Require changes
to facts, instructions or operators to change the answer. Include word
problems, arithmetic expressions, small programs, transitive comparisons,
state changes and linked records. Supervise intermediate actions. Rehearse
earlier tasks and train an explicit decision to leave a response to the
parent. Screen for duplicate prompts, tokenizer round trips, invalid
derivations and contamination. Report counts and the limits of those checks.

Use development forms that differ from the generators, plus the earlier
1,792 familiar development turns. Keep actual evaluation prompts out of
model design, feature selection and tuning. Only use normalized matches
and 12-word sequences to exclude training overlaps. Hold out the entire
independently authored evaluation, including the wording and structure of
its pairs. Independent authorship cannot rule out semantic overlap.

## Decision before training

Protect every correct 1.3 answer by ID on the 1,446 earlier tasks, including
the 400 introduced for 1.4, and check all familiar development turns.
Require zero losses on both before scoring the new packet. If development
fails, fix the experiment using development alone. Freeze a single candidate
before any test scores. If the historical test fails, report the failure
without further tuning. Keep any unperformed evaluation explicitly open.

On 240 new multi-step tasks in 120 matched pairs, require all of the following.

- At least 24 more correct answers than 1.3, with no lost correct answer.
- At least ten more fully correct pairs and a gain in at least two
  categories. Both variants must pass to count a pair.
- Two-sided exact paired sign test below 0.05 on complete pairs.
- Report 1.4 gains and losses separately, including any successes unique
  to that rejected candidate. Report performance on the broad 400 cases
  and the 70-case public sample separately from the new specialist set.

Measure first responses with greedy decoding, context 2,048 and cap 384.
Compare raw Axiom 65M and 156M, Nano 1.0 through 1.4 and raw Qwen3.5-4B
under the same protocol. Use pinned historical controls. Preserve first
responses and compare by ID. No retries to improve grades. Keep the
earlier broad thresholds of 120/400 and 7/70 for any scale-up. Even a
successful experiment stays opt-in.
