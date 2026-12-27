# Nano 3.8 pilot

Start from the same 3.1 language weights as 3.7. Hold the 3.7 encoder,
tokenizer and decoder rules fixed. Compare the unchanged language model,
training its last two transformer layers plus output blocks, and training
the whole causal model. Keep both earlier models intact. Do not train on
any benchmark or any peer output.

Train each active arm for one shuffled schedule with seed 3801. Use
at least five million actual next-token targets, including instruction
text and EOS, excluding role markers and padding. Finish whole records.
Target 35% screened prose, 20% reading, 15% checked Python, 10% arithmetic,
10% relations, 5% missing information and 5% prior examples. Give answer
positions extra weight. Report answer targets separately. Reuse only
verified training pools and reject overlaps with evaluation. Select on
development only. Compare exact complete answers to held article questions
and held language and arithmetic questions, plus prose loss and earlier
development successes. First minimize lost guard answers, then maximize
exact answers, then minimize prose loss. Compare the winner to the frozen
control even if neither trained model qualifies. Require repeatable short
fits and independent reproduction of the selected fit.

Lock the candidate before reading its independent results. Compare the
integrated checkpoint with 3.7, Pythia 70M, SmolLM2 135M and raw Qwen3.5
4B on the matched first responses. Compare the causal models separately
on the same new passages. Use paired story bootstrap intervals and a
no-passage control. Keep public scores separate from new exercises.

For adoption require improved base reading and reasoning, lower held
prose loss, at least 8/143 on the public subsets, 28/80 fresh answers,
15/60 reasoning, 16/40 missing answers, 20/48 executed Python prompts
and 5/24 functions under both wordings. Require positive lower bounds
on integrated reading improvement and passage benefit, improved complete
stories and supported/missing pairs, and no lower score for either order.
Require no lost successes on prior measured skills, including individual
reading, coding, generation and sequence checks. No adaptation to test
outcomes. Stop after this pilot if the gates fail. No installation.
