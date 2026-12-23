# Prospective pilot comparison

Freeze the questions and this rubric before either model runs. All histories are supplied and independent. Each case measures a final response conditioned on its history. No hidden rubric, alternate answer, case ID or other task goes into the model. The author did not inspect either pilot's training data for this assignment. Previous project reviews were available. This is a new diagnostic with no guarantee of historical non-overlap.

## Protocol

Identify both checkpoints before viewing replies. Use the same tokenizer, generation implementation, device, 2,048-token limit, greedy decoding, FP16 inference, seed 171 and 192-token reply cap. No truncation of history, retrieval, tool use, self-correction, prompt edits or retries to improve an answer. Capture first completed replies verbatim as returned by Generate. Invalid hashes, missing cases, mismatched prompts or settings require a new matched run or a clearly incomplete result. Never drop difficult cases or optimize against this packet. Once inspected, reserve these cases for regression testing.

## Manual scoring

Use the pass field for each case. Award one point only for a usable answer meeting all stated conditions. Accept equivalent language or solutions and ignore ordinary code fences unless a stricter format is specified. Repetition, contradictions, truncation or unsupported claims that compromise the requested result fail. A clarifying question alone fails unless explicitly permitted. No partial credit. Record an individual reason. Blind the grader to model identity where possible, and document any exceptions. Settle ambiguous cases by separate review before reporting totals.

Read generated code as untrusted text. Never run it. Check syntax, general behavior, edge conditions and example outputs manually. A fixed response covering just the example inputs fails. No endorsements of production safety follow from these checks.

Report D01–D12 out of 12, C01–C12 out of 12 and the total out of 24. Separately report complete paired controls out of four. Each pair earns one control point only if both cases pass. D01/D02 switch floor, D03/D04 switch ownership, C01/C02 switch indexing direction, and C03/C04 switch nullability. The controls are already counted in the 24 outcomes. Report gains and regressions by ID. Small correlated samples and limited pilot training do not establish model-size effects or broad intelligence. Variable-length single response durations are diagnostic only.
