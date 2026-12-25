# Nano 1.0 local training result

**Hold for research.** The model learned some of the generated formats.
It failed every independent and public case. The proposed 10% public milestone
would require at least seven passes on the expanded subset. Keep this
checkpoint out of the default assistant.

## Frozen candidate

The final step was selected before any benchmark inference. A single pass
over the [verified curriculum](corpus.json) used 9,073,593 targets. The
100M-token proposal remains unfulfilled. The corpus has 200,000 unique
normalized training prompts, with repeated task patterns. No Qwen weights,
replies, adapters or teacher labels entered training. The first 25 updates
ran in the shared Python environment and training resumed there. Standalone
inference also ran in a dedicated environment without MLX-LM.

- Axiom Nano 1.0 has 65,389,057 parameters and completed 5,742 updates.
- Export SHA-256 is `5760b146630aa01c2e4ba35714e0accfa8b13d15d69977b26e1954fa9cc2121e`.
- Training used MLX 0.33.0 locally on Apple Silicon. A separate recovery
  test reproduced the next update exactly after corrupting a temporary
  save and falling back to its predecessor.
- The data build executed 13,632 Python, 13,491 JavaScript and 13,520 PHP
  snippets across all splits. A separate local check reconstructed answers
  from decoded questions for all 201,024 records. These checks establish
  label consistency within a narrow set of templates.
- No normalized full evaluation prompt appeared in the generated data.

## Familiar formats

The 64-window development sample's weighted loss fell from 9.9052 to 0.2724.
Eleven of its 125 questions matched training questions after stripping
some wording variants. On all 1,024 development prompts in isolation, Nano
produced 617 exact answers (60.3%) with a 96-token cap. This score measures
familiar patterns only.

## Matched comparisons

[Protocol and commands](../../evals/PUBLIC.md). These are local adapted
subsets with greedy decoding, 2,048 tokens of context and up to 384 generated
tokens per prompt. The public total includes the original pilot.

| Raw model | Original 21 | Added 49 | Public 70 | Independent 48 |
|---|---:|---:|---:|---:|
| Axiom 65M | 0 | 0 | 0 | 0 |
| Axiom 156M | 0 | 0 | 0 | 0 |
| Axiom Nano 1.0 | 0 | 0 | 0 | 0 |
| Qwen3.5-4B 4-bit | 12 | 26 | 38 | 30 |

The three previous models retained every original case grade. All four
models received matching ordered prompts. Nano hit four public output caps
and produced one empty transfer answer. Three transfer replies, including
the empty one, matched standalone decoding byte for byte. Private reports
remain under `local/public/nano-expanded.json` and `local/public/nano-transfer.json`.

A separate CLI reviewer saw a correct ordering answer, an invented JSON
field and an arithmetic error. The generator always adds a label to harder
JSON tasks. This may encourage unwanted fields. The next experiment should
vary schemas and instruction phrasing independently of difficulty, retain
simple cases throughout training and include a reviewed natural-language
foundation. Require gains on fresh prompts before increasing model size.
Preserve these results as the regression baseline.
