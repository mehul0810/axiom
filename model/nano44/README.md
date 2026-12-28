# Axiom 4.4 integer binding experiment

Keep 4.2 as the reference checkpoint. The [guarded system](runtime.py)
improves explicit numeric binding and retains every measured 4.2 pass.
It shows no gain on independently authored paired tasks. Neither the
75M language model nor its 4.2 adapter changed. This is an assisted
system comparison. No weights from the rejected 4.3 study enter 4.4.

## Matched first answers

| Correct | 4.2 | 4.3 | 4.4 guarded | Pythia 70M | SmolLM2 135M | Raw Qwen3.5 4B |
|---|---:|---:|---:|---:|---:|---:|
| Public subsets /143 | 5 | 3 | 8 | 0 | 4 | 91 |
| BFCL within public /20 | 4 | 2 | 7 | 0 | 0 | 13 |
| Reading /80 | 16 | 16 | 16 | 0 | 0 | 50 |
| Integer-list Python /48 | 35 | 35 | 35 | 0 | 0 | 42 |
| Generated transfer /64 | 14 | 16 | 43 | | | |
| Earlier manual /12 | 0 | 1 | 7 | | | |
| Previous pairs /24 prompts | 1 | 4 | 1 | | | |
| Fresh pairs /24 prompts | 1 | 6 | 1 | | | |

Peer and non-call results are [archived controls](../nano42/README.md).
Routing checks cover all 123 other public prompts, reading, Python and
1,274 development prompts. The 4.3 prior comparison is local only.
The fresh and earlier pairs used new greedy generations of both parents.
The earlier generations matched the original answers. Each panel contains
18 requests for calls and six negatives. On both panels 4.4 solved one
negative, no calls and no complete pairs. It did not retain the separate
4.3 gains. On the fresh panel 23 requests reached the 4.2 call route but
zero passed the integer extractor. Words, implied signs, extra numbers
and incomplete requests require a richer representation.

## What the experiment isolates

Each of 4,096 synthetic pairs changes one value with all other fields
held constant. Screening rejects reserved overlaps. The builder checks
typed slots, value order and exact Python keyword bindings without
executing calls. Training uses two to four distinct values, including
signed geometry values. No external teacher or blind answers were used.
A ten-coefficient softmax model scores permutations of the extracted
integers using label proximity and order. Six passes of 128-row batches
took 384 updates. The fitted coefficients reproduce exactly on the study
Mac. A deterministic formatter supplies the function and keyword names.

The [sealed experiment](results.json) compared the trained ranker with
simply assigning values in appearance order. The latter scored 15/20
on BFCL versus 7/20 learned, 44/64 versus 53/64 generated and 2/12
versus 8/12 manual. Public results therefore cannot establish that
learning drove the improvement. Review found conditional NO_CALL and
scaled numbers could be misread. The [post-fit guard](guarded.json)
keeps the parent answer in these cases and preserves calls with the
right function and keyword set, even if values are wrong. This reduced
generated and manual scores. The guard is conservative and incomplete.
No deployment or automatic tool execution is intended.

## Recount

In the original Python environment with PYTHONPATH=src, run
`python -B -m unittest test_nano44` and
`python -B -m evals.nano44_verify`. Full recount requires the private
local packets, including experiment43 and experiment44. The order was
model.nano44.seal, model.nano44.train, evals.nano44, evals.nano44_verify.
The first two refuse overwrites. Use Study.answer in an MLX model
session for guarded inference. Private prompts and parent weights stay
local. The ten ranker coefficients are included in fit.json.
