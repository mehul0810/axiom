# Nano 3.0 learning and acceptance plan

Use one standalone autoregressive decoder on all tasks. Start from the
independent 65,389,057 parameter language trunk. Share its tied vocabulary.
Add a causal block and a learned attention distribution over earlier prompt
tokens. The model itself predicts the balance between copying and generating
at each step. No task router, executor, symbolic answer or other model at
inference. Use the original byte BPE. For passage training encode a leading
space on the answer to align the word boundary with the source. Preserve
the original ranking convention as a separate control.

Compare a frozen trunk with updating its last two blocks. Use identical
initial added parameters, example order, targets, budgets and seeds. Each
starts with 64 verified paired lessons, repeated for 24 passes. Check
pair discrimination, complete answers and stopping on the same lessons.
Require at least 80% correct choices between the two answers and both
correct on at least half the pairs. Continue both bounded arms through
three matched passes on a mixed curriculum to diagnose transfer, coding
and forgetting regardless of the small learning result. No long training
run, distillation, new tokenizer or quantization.

Keep evaluation labels away from training. Reuse only screened training
splits, plus original independently checked reasoning and executable code
lessons. Use the published 80-question reading development set and prior
development controls only for selection. Prefer passing the learning
threshold, then the sum of development accuracies for reading rankings,
complete generated reading answers, code, arithmetic and retention
controls. Break ties in favor of fewer updated parameters. Freeze the
selected weights before collecting blind results. No reselection.

Use 40 newly authored paired passages (80 questions), 24 held-out code
and 24 held-out reasoning tasks. Compare greedy first responses with the
protected standalone 2.9 on identical prompts. Include pinned Pythia,
SmolLM2 and raw Qwen references. Cap reading at 32 generated tokens,
code and reasoning at 96. Score trimmed exact text for reading and
reasoning, isolated execution for complete Python functions. For reading
also rank four plausible words without showing a list. Record answers
with and without the passage. Resample whole pairs for reading intervals.
Keep previous 120 reading items, 743 historical questions including 143
public subset items, 2,176 sequences and held-out prose separate.

Require the learning threshold, at least ten percentage points of fresh
exact reading gain with a positive lower 95% paired bootstrap bound,
improved complete reading pairs, additional public successes, additional
executable functions and improved multi-step answers. Require zero lost
prior successes, including prior exact and ranked answers, and no increase
in held-out prose loss. Report all failures. Measure local weight storage,
training and inference memory and timing separately. Keep installed models
unchanged. A passing result would still require a separate release decision.
