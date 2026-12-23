# Matched from-scratch pilot comparison

The two pilot decoders started from random initialization. Neither loaded
previously trained model weights. They use Axiom's existing tokenizer and the
same 12-layer architecture, differing in width. Both retain a 2,048-token
context limit. The foundation phase used 512-token training windows.

Both pilots completed the same 16,384 foundation updates, covering 8,388,608
target tokens, followed by 2,000 supervised updates covering 194,887 assistant
targets. Their foundation input, target and supervised row hashes match.
The prepared data is from the local Axiom corpus and may have been used in
earlier model experiments. The planner excluded three foundation windows touching two foundation
documents flagged by the supervised development overlap check. Semantic and historical overlap
may remain. The 8.4 million-target budget is a short pilot compared with the
earlier 250 million-target Axiom foundation run.

## Fresh conversation and coding tests

The same 24 independently authored questions and rubric were frozen before
training. Each test used a supplied dialogue history, GPU inference, FP16
arithmetic, greedy decoding and the same tokenizer and output limit. Raw
decoders were evaluated without the legacy router, retrieval or grounding head.
An evaluator graded anonymized answers, and another reviewer
independently checked all 48 grades. They did not execute generated code.

| Task | 65M | 156M |
| --- | ---: | ---: |
| Conversation | 0/12 | 0/12 |
| Coding | 0/12 | 0/12 |
| Paired controls, both answers correct | 0/4 | 0/4 |
| Total | 0/24 | 0/24 |

The individual decisions are in [grades.json](grades.json). The frozen set is
now exposed and should be used only for regression. It is a small, difficult
diagnostic and does not establish that the models are equivalent in general.
An exact normalized user-turn check found no matches in the supervised training
split. A tokenizer-sequence scan of the foundation prefix, including three
excluded windows, found no exact user-turn matches. Different tokenization,
near duplicates and other forms of contamination remain possible.

## Validation and resources

These are small development diagnostics. Lower loss is better; lower loss does
not guarantee useful generated responses. The supervised split has historical
exposure to earlier Axiom training. Known overlapping foundation windows were
filtered for this experiment, but the split is not a clean independent test.

| Measurement | 65M | 156M |
| --- | ---: | ---: |
| Parameters | 65,389,057 | 156,526,849 |
| Foundation loss, initial | 9.822 | 9.887 |
| Foundation loss, after foundation training | 4.864 | 5.009 |
| Foundation loss, after supervised training | 5.134 | 5.278 |
| Code loss, final | 2.089 | 2.216 |
| Human dialogue loss, final | 5.311 | 5.473 |
| Everyday dialogue loss, final | 4.345 | 4.462 |
| Peak MLX training allocation | 2,032 MiB | 3,960 MiB |
| Active update time | 1,465 s | 2,986 s |

Update time includes measured steps and excludes validation, checkpointing,
data planning, waiting and other system work. The 65M run paused once and the
156M run twice under the resource governor. They resumed from verified
checkpoints. This experiment used a 32 GB M1 Max, not a 16 GB Mac.

On one sequential Terminal run of the 24 questions, median end-to-end answer
generation took 0.058 s for 65M and 0.132 s for 156M. The process high-water
RSS was approximately 335 MiB and 680 MiB respectively. These results include
differing response lengths, exclude model load from the per-answer timing, and
are not a controlled tokens-per-second or whole-system memory comparison.

The 65M checkpoint SHA-256 is
`32a4a1f86338eb88c3918424b79a892122b3f0b7139e10088d4bc76a48f71ef8`.
The 156M checkpoint SHA-256 is
`d5fceef82033e9397c519ce14359876839f4f6d3a220c4e19bb9f7b80e9343b8`.
Weights, training state and complete response logs remain in the ignored
local directory. Source, dataset preparation and evaluation protocol are in
the repository.

For these short, equal-data pilots, the 156M model did not demonstrate a
conversation or coding advantage and had higher development loss. The run
does not establish whether the larger architecture would benefit from more
training. Neither model is selected to replace Axiom v2.4.
