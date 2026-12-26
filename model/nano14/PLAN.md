# Axiom Nano 1.4 experiment

Keep the [1.3 export](../nano13/candidate.json) and all existing defaults intact.
Learn from verified instructions in a separate local checkpoint. No Qwen data,
teachers, web corpora, benchmark training, external inference tools or retries.
Hold the larger language-model campaign until a controlled test succeeds.

## Training

Target 25 million non-padding byte-pair turn tokens. Stop each category at
its first complete example group meeting its allocation. Measure actual token
counts. Supervise intermediate decisions, operand and span positions, and
output types. This is task supervision, not 25 million language-model updates.

| Category | Token share |
|---|---:|
| Arithmetic | 20% |
| Logical reasoning | 20% |
| Program output | 15% |
| JSON and tool calls | 15% |
| Reading | 10% |
| Verified rehearsal | 20% |

Use paired interventions with changed answers, independent rendered evidence
checks, original tokenizer round trips and bounded lengths. Reject duplicates
and filter exact normalized and 12-word matches against the evaluation and
development prompts. Rehearsal may share templates with familiar development.
Reserve the original 1,046 tasks and a separate, independently authored
400-question packet. Use development only for tuning. Monitor progress at
quarter boundaries. Preserve every parent tensor. The complete candidate must
be fixed before inspecting any benchmark results. No selection on test keys.

## Decision

Compare first responses with raw Axiom 65M and 156M, Nano 1.0 through 1.3
and raw Qwen3.5-4B. Each gets the same prompt, 2,048-token context and
384-token cap with greedy decoding. Reuse only pinned results for earlier
packets. Keep earlier tasks, new questions and familiar development separate.

- No losses by ID on the 77 correct Nano 1.3 answers across 1,046 cases.
  Report any new-set losses too. Reject a regression even if totals improve.
- At least 120/400 fresh answers, 50/200 complete pairs, 7/70 public cases.
- Require a net increase in correct answers on at least two of arithmetic,
  reasoning and output prediction, and a positive complete-pair gain against
  1.3 with a two-sided exact paired sign test below 0.05. Both variants must
  pass for a pair to count. Report raw counts and the test result regardless.
- Use the combined criteria for acceptance. Do not change defaults or
  automatically increase the training budget, even if all criteria pass.
