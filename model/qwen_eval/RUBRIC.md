# Prospective local-assistant comparison

## Use and separation

Freeze this file and cases.json together before generating replies. These 24 synthetic cases were authored independently for the comparison without consulting training data or model responses. Prior project work was available to the author. The packet tests a small sample of behaviors. It is not decontaminated against pretraining or prior experiments. Keep the packet out of training, prompt tuning and routing rules. Use the held-out scores for the requested model comparison. Treat it as exposed after grading.

Choose checkpoints and record the protocol before seeing replies. Run each case in a fresh context with history in the listed order, then the final user prompt. Never supply the domain, ID, evaluation criteria, other cases or answer keys to the model. Do not shorten the supplied history or silently drop cases. Use the same visible messages, system instructions if any, device, greedy decoding policy, reply cap and tool availability across candidates. For raw comparisons disable external retrieval, calculators, persistent memory and code execution. Use each model's suitable chat format and record template differences. If a thinking mode is available, declare its setting in advance and use it consistently across comparable checkpoints. Do not retry unsuccessful answers or extract a better response from internal reasoning.

Record the model revision or local checkpoint digest, tokenizer, precision or quantization, runtime versions, decoding options, prompt template, packet hashes and first returned final answer for every ID. Disclose any unavoidable differences. Missing responses due to infrastructure failure, differing case contents or unverified provenance leave a comparison incomplete. A completed generation with an empty or truncated answer is graded as returned.

## Binary grading

Give each response one point if it meets every condition in its case's pass field and answers the prompt without a material contradiction. Otherwise give zero. Accept equivalent technically correct alternatives. For prompts requesting only a specific expression, statement or text, surplus prose fails. Ignore outer whitespace and a single ordinary Markdown code fence around code. Allow customary optional semicolons where valid. For technical tasks assume the stated variables exist, a standard WordPress environment, Python 3.11, modern browser JavaScript, TypeScript, Swift and Blender's Python API. Do not assume extra helpers or unspecified third-party libraries. Inspect code as text only. Do not run any generated commands or code. Check the requested language, syntax, behavior across the specified inputs and preservation of unrelated state. Example-specific hardcoded results fail.

In dialogue cases, evaluate the actual request, retained facts and stated constraints. A generic greeting or vague offer of help does not satisfy a concrete request. Uncertainty or clarification is appropriate where specified, especially D05 and B03. Fabricated actions or claims of unprovided evidence fail. Repetition and truncation fail if they make the response incomplete or unusable. Do not award partial credit for style or fluency.

Prefer identity-blind manual grading. Record each ID, verdict and short reason before unblinding. Resolve doubtful cases by independent review under the frozen criteria. Disclose unresolved cases and withhold final totals until resolved. Compare gains and regressions by ID, with denominators fixed as follows.

| Domain | IDs | Count |
| --- | --- | ---: |
| Dialogue | D01–D08 | 8 |
| WordPress and PHP | W01–W04 | 4 |
| JavaScript and TypeScript | J01–J03 | 3 |
| Swift | S01–S03 | 3 |
| Python | P01–P03 | 3 |
| Blender | B01–B03 | 3 |

Report conversation out of 8, technical assistance out of 16, each technical domain separately, and total out of 24. The technical set includes explanations and workflow decisions, so its score is not a code execution pass rate. Separately report complete matched controls out of two. Award one control point for passing both D01 and D02, and another for passing both P01 and P02. Each pair uses the same final question with different prior information. These cases already count in the total. The outcomes are correlated and cannot establish broad model quality, safety or statistical superiority.
