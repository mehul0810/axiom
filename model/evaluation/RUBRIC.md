# Fixed decoder comparison

This prospective packet contains 12 dialogue and 12 coding tasks. Each prompt has a supplied conversation history. Every case starts independently. D01/D02 and C01/C02 are paired controls with changed context and identical final questions. Keep both members and report how many pairs pass on both variants. The 24 outcomes are diagnostic and correlated.

Freeze this rubric and cases.json before generation. Record both file hashes in each result. The questions were newly authored separately from the training pipeline. Prior project review context was available to the author. There has been no guarantee of corpus-wide non-overlap. Do not use the packet for training, response routing, candidate selection or prompt tuning. Once reviewed, treat results as exposed for future development.

Run the same raw decoder with supplied history on both checkpoints. Use one device, FP16 inference, seed 171, temperature 0 and at most 192 generated tokens. No retrieval, external tools, memory database, retries or post-generation edits. Record checkpoint and metadata digests. A missing result or mismatched packet, settings or prompt is an incomplete comparison. Do not shrink the denominator.

Score responses without revealing model identity where possible. Award one point only when all conditions in the case's pass field are satisfied. Accept equivalent correct reasoning, phrasing, formatting or implementation unless the prompt specifies exact output. Reject contradictions, unusable repetition, unsupported claims material to the answer and truncation that leaves the requested result incomplete. Give no partial credit. A clarification alone fails except where the case specifically permits it.

Read code as text. Do not run any generated code. Check syntax and behavior manually against the listed examples and general requirement. Accept conventional code fences. Explanatory text is allowed unless forbidden by the prompt. Record a short reason for each decision before revealing identities. If uncertain, mark the case unresolved and adjudicate before reporting totals. Separate changes in syntax or fluency from passing the requested task.

Report dialogue and coding scores separately out of 12, total out of 24, paired controls out of 2 and changes by case. A single condition or a small score change does not establish general capability.
