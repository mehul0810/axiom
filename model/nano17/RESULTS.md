# Axiom Nano 1.7 evaluation

**Keep both experiments opt-in.** Inventory reasoning improved. Neither
trial met the predeclared target for broad language comprehension, semantic
reasoning or an independent adaptive-training benefit. Keep 1.6 available
and hold the larger token run. The [public audit](PUBLIC.md) explains
why changing these readers left the public answers unchanged.

## First responses

Each packet contains 160 questions in 80 answer-changing pairs. The first
packet was fresh only for the original trial. After that trial failed, the
recovery experiment used a second independent packet. The first packet is
now historical for the recovery model. Never use its recovery score as an
unseen result or combine the two packets into a post-hoc significance test.

| Model | First /160 | Pairs /80 | Second /160 | Pairs /80 |
|---|---:|---:|---:|---:|
| Raw Axiom 65M | 0 | 0 | 0 | 0 |
| Raw Axiom 156M | 0 | 0 | 0 | 0 |
| Nano 1.0 | 2 | 0 | 1 | 0 |
| Nano 1.1 | 5 | 0 | 4 | 0 |
| Nano 1.2 | 6 | 1 | 12 | 4 |
| Nano 1.3 | 6 | 1 | 13 | 4 |
| Nano 1.4 | 27 | 8 | 30 | 6 |
| Nano 1.5 | 5 | 1 | 15 | 4 |
| Nano 1.6 | 10 | 3 | 19 | 6 |
| Nano 1.7 fixed | 14 | 5 | 19 | 6 |
| Nano 1.7 adaptive | 16 | 6 | 21 | 7 |
| Recovery fixed | 26 historical | 9 | 21 | 6 |
| Recovery adaptive | 28 historical | 10 | 23 | 7 |
| Raw Qwen3.5-4B 4-bit | 84 | 32 | 107 | 47 |

All models used first greedy responses, a 2,048-token context and 384
output tokens. The candidate workers saw only IDs and prompts. The
[initial plan](PLAN.md) and [questions](../../evals/blind17.json) were
frozen at `bc398ad`, then the [initial candidate](candidate.json) and
[controls](../../evals/nano17_pins.json) at `35a8069`.
The [recovery plan](../nano17_bridge/PLAN.md) and [questions](../../evals/fresh17.json)
were frozen at `dea32e9`, the [recovery candidate](../nano17_bridge/candidate.json)
at `12a01b0` and [its controls](../../evals/nano17_bridge_pins.json) at
`3769ce7`. Grades and first answers are bound by [initial](../../evals/nano17_results.json)
and [recovery](../../evals/nano17_bridge_results.json) report hashes.

## Where transfer occurred

Each cell gives correct questions out of 40 and complete pairs out of 20.
A pair requires both answers correct. Counts refer to the candidate's own
fresh test only.

| Category | First 1.6 | First 1.7 adaptive | Second 1.6 | Second recovery adaptive |
|---|---:|---:|---:|---:|
| Linked reading | 5 / 2 | 5 / 2 | 11 / 4 | 12 / 4 |
| State changes | 3 / 0 | 3 / 0 | 2 / 0 | 3 / 0 |
| Word problems | 0 / 0 | 6 / 3 | 1 / 0 | 3 / 1 |
| Semantic reasoning | 2 / 1 | 2 / 1 | 5 / 2 | 5 / 2 |
| Outside word problems /120 | 10 / 3 | 10 / 3 | 18 / 6 | 20 / 6 |

The original 1.7 reader supplied six correct new actions, all word
problems. Its semantic and polar readers supplied no answers on the new
packet. It gained three complete pairs over 1.6, with no losses and
two-sided exact paired sign p = 0.25. Recovery added seven actions over
the original adaptive model on the second packet. Two were correct.
Against 1.6 it gained four answers and one pair, with no losses and
pair p = 1. Both fell short of 24 additional answers, ten additional
pairs, net pair gains in two categories and p < 0.05. Shared constructions
limit what a paired test can establish beyond these samples.

The stronger 1.4 reading scores come with losses. Switching from 1.6
to 1.4 would gain 20 and lose three answers on the first set, and gain
17 and lose six on the second. That violates the retention requirement.

## Verified practice

The [training record](candidate.json) covers 8,320 checked semantic
questions in 4,160 pairs across 13 scene types. Three pairs were
rejected during screening. The reader learned 161 predicate phrases and
48 routes. It passed 13/14 developer checks, including four intended
abstentions. The much weaker independent result shows that this small
check did not measure the required breadth.

In each seed, the event learner started with four contrast pairs, then
trained on 12 fresh pairs per round for three rounds. Each policy got
80 training prompts plus 24 replay prompts and four passes per update
batch. Each scored 228 selection probes. Only the adaptive policy used
those outcomes to select practice. The ledger checked every printed
amount, action direction and final balance. The first seed was exported.
The two runs during export reproduced the weights, counts, decisions and
serialized artifact hashes.

| Development /228 | Uniform | Adaptive | Vocabulary-balanced |
|---|---:|---:|---:|
| 1707 | 168 | 228 | 228 |
| 1711 | 180 | 228 | 228 |
| 1721 | 168 | 228 | 228 |

The development prompts yield 226 distinct structured input sequences,
but only 38 opposing verb pairs. Most of the apparent benefit can be
explained by coverage. The balanced comparison is development-only.
Neither its perfect score nor the improvement over uniform practice
proves a more general ability to self-improve.

Against fixed practice, adaptive gained two answers and one complete
pair on the first packet, and two answers and one complete pair on
the second under recovery. Neither pair comparison was significant
(p = 1 each). On the separate [48 earlier inventory questions](../../evals/nano16_inventory.json),
the full models scored 4/48 for 1.6, 9/48 for fixed 1.7 and 14/48 for
adaptive 1.7. Complete pairs were 1, 1 and 5. All ten adaptive actions
were correct. Four gained pairs over fixed give p = 0.125. This
[diagnostic](../../evals/nano17_inventory.py) was already known before
1.7 and is excluded from unseen results.

## Retention

Original 1.7 adaptive answered 244/1,926 historical questions correctly
against 240 for 1.6. Fixed scored 243. Neither lost an earlier 1.6 pass.
Across versions 1.3 through 1.6, the historical union included 309
successes. Adaptive retained 242 and fixed retained 241. Both retained
11 of 30 union successes on the first 160. On the separate 1,792 familiar
turns adaptive gained 66 and lost none, while fixed made no changes.
Familiar gains do not count as transfer.

The recovery run compared 2,086 historical questions including the first
packet. It preserved all 250 correct 1.6 answers and all successes of the
corresponding initial 1.7 policy. Adaptive got 280 and fixed got 277.
Adaptive recovered 273 of the 339 historical successes across 1.3–1.6.
On the second packet it retained 21 of the 36 successes from that union.
Both policies retained all 1.6 successes on the second packet. The
[1,792 familiar checks](../../evals/nano17_bridge_familiar.json) again
showed 66 gains for adaptive, none for fixed and zero losses against 1.6.

Recovery scored 52/400 on the earlier broad set, up from 48/400.
Prose rose from four to six and reasoning from one to three out of 50.
Copy stayed at 14, function identification 26, typed JSON and tool
arguments zero each, arithmetic two and output prediction one.
Both recovery policies returned the same 70 public answers as 1.6.
These two regression sets are included in the historical totals.
The scale gates of full union retention, 48/160 fresh, 120/400 broad
and 7/70 public all failed.

## Integrity checks and limits

- A different reader independently solved each set using only prompts.
  Both checks agreed with every key. One reader flagged possible
  formatting ambiguity on the second packet's reading pair 25–26.
  State question 06 on that packet shares a 12-word passage with the
  first evaluation. The primary result includes both pairs. Removing
  them leaves the recovery result at one gained pair, zero losses and
  p = 1 over 78 pairs.
- An overlap scan found no exact or 12-word matches in the 1.1 training
  fields checked, and no matches in the 1.2–1.5 training fields checked.
  Repeating the 1.7 training process with the second packet added to
  the exclusions reproduced the same records. The screen also reserves
  earlier test sets, the inventory diagnostic and familiar turns.
  This does not rule out semantic overlap or shared synthetic structures.
- The recovery worker generated fresh answers directly. On historical
  questions it computed every new proposal and reused the corresponding
  pinned 1.7 answer for deferrals. The [audit](../../evals/nano17_bridge.py)
  verifies both controls and proposals, prompt hashes, policy, token
  counts and unchanged fallback text. The workers share computation,
  so their timings are unsuitable for speed comparisons.
- A source-blind CLI check on Darwin 27.0.0 arm64 used eight different
  short tasks with a 48-token cap. It scored 2/8 for 1.6, 3/8 for 1.7
  and 4/8 for recovery. A book transfer and recall improved. All three
  missed a key-to-building link, two quantity questions and an ordering
  problem. The CLI rejected an invalid zero-token cap. These checks
  are separate from the independent packets.

The recovery model is the better of these two experimental options for
short English questions. Its 23/160 fresh score and five incorrect new
decisions out of seven still make it unreliable. The next training
experiment should target the generator and the choice of evidence,
with explicit abstention and retention checks. See the
[public failure breakdown](PUBLIC.md).
