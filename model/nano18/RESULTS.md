# Axiom Nano 1.8 results

**Use 1.8-guarded as an opt-in experiment.** The integrated system improved
on compact public tasks, especially finding a function from its description
and filling in a typed call. All additional public successes came from the
structured readers. The adapted language model alone still failed nearly
every task. Leave the default and the larger pretraining run unchanged.

## Matched first answers

| Model | New public /57 | New Python /16 | Prior public /70 |
|---|---:|---:|---:|
| Raw Axiom 65M | 0 | 0 | 0 |
| Raw Axiom 156M | 0 | 0 | 0 |
| Nano 1.1 language model | 0 | 0 | 0 |
| Nano 1.7-bridge | 1 | 0 | 1 |
| Nano 1.8 language model | 1 | 0 | 0 |
| Nano 1.8 frozen trial | **17** | **2** | **27** |
| Nano 1.8-guarded replay | **17** | **2** | **27** |
| Raw Qwen3.5-4B 4-bit | 40 | 13 | 38 |

The [frozen trial](../../evals/nano18_results.json) used greedy decoding,
2,048 context tokens and a 384-token generation cap. No answer was retried
or repaired. No Qwen examples or outputs entered training. The original
seven-suite packet was already familiar to the project. Its 70 tasks
measure regression. The two new samples were reserved before training,
with separate grading for the additional Python exercises.

| Comparison with 1.7-bridge | Change | Wins / losses | Two-sided exact paired p |
|---|---:|---:|---:|
| Primary public sample | 1.8% to 29.8% (+28.1 points) | 16 / 0 | 0.0000305 |
| Additional Python | 0% to 12.5% (+12.5 points) | 2 / 0 | 0.50 |
| Prior public sample | 1.4% to 38.6% (+37.1 points) | 26 / 0 | 0.0000000298 |

The [plan](PLAN.md) specified the primary and regression criteria before
inference. Both public targets passed. The first trial failed retention.
The Python sample is inconclusive. The exact sign test treats discordant
questions as independent. Shared repositories, prompt templates and
narrow eligibility rules limit generalization. These are local pilots,
not official full-suite or leaderboard estimates. The replay uses the
same public questions and supplies no independent statistical evidence.

## Where the gains came from

| New public sample | 1.7-bridge | 1.8 | Raw Qwen |
|---|---:|---:|---:|
| Compact RepoQA /15 | 0 | 12 | 15 |
| IFEval /16 | 0 | 0 | 16 |
| BFCL /10 | 0 | 4 | 7 |
| GSM8K /16 | 1 | 1 | 2 |
| Additional HumanEval+ /8 | 0 | 1 | 7 |
| Additional MBPP+ /8 | 0 | 1 | 6 |

The [primary sample](../../evals/holdout18.py) uses three snippets from the
same repository per identification request, single supported formatting
instructions, required integer keyword arguments and exact final integers.
The lookup reader answered 14 times and got 12 right. The call reader made
eight correctly shaped calls but four used incorrect values. The two
remaining requests lacked the required function name. All 16 added passes
came from those two readers. The original path kept the one math pass.
The language-only pass was an IFEval formatting check, which provides no
evidence that the underlying content was correct.

The [separate code sample](../../evals/holdout18_code.py) graded 16 unseen
functions over 5,567 base and extra inputs using exact Python types and
values. All 16 pinned reference solutions passed. A missing definition,
an empty answer and a wrong implementation failed for each task. Fourteen
of the integrated answers had the required definition and compatible arity.
Only two passed all their cases. The language-only run had eight parse
failures and eight missing definitions. Interface compliance is a substantial
part of the gap, and passing the interface does not establish correctness.

| Prior public sample, each /10 | 1.7-bridge | 1.8 | Raw Qwen |
|---|---:|---:|---:|
| HumanEval+ | 0 | 4 | 6 |
| MBPP+ | 0 | 5 | 9 |
| Python Polyglot | 0 | 0 | 0 |
| Compact RepoQA | 1 | 10 | 10 |
| IFEval | 0 | 0 | 6 |
| BFCL | 0 | 8 | 6 |
| GSM8K | 0 | 0 | 1 |

Nine additional answers came from the expression reader, nine from the
lookup reader and eight from the call reader. In the frozen trial the
adapted generator answered seven questions directly and earned no passes.
Familiar code performance overstates what transferred to the new Python
sample. The strict graders, exclusions and original limits stayed in place.

## Retention and the compatibility fix

| Version | Correct /2,246 | Gains vs 1.7-bridge | Lost earlier successes |
|---|---:|---:|---:|
| 1.7-bridge | 303 | 0 | 0 |
| 1.8 | 314 | 28 | 17 |
| 1.8-guarded | 331 | 28 | 0 |

All 17 losses were older code-reading questions. The router mistook
requests to return a function name for requests to write a function.
The [separate policy](guard.py) prevents the new single-function generator
from taking over multi-definition prompts. No retraining or public score
optimization followed grading. This was a post-trial correction. The
[original candidate](candidate.json) and its failure remain reproducible.

The [guarded audit](../../evals/nano18_guard_results.json) verified
35 deferrals across 2,246 historical cases. All 143 public prompts ran
again. Exactly one text changed, a Polyglot answer that failed both ways.
The 57 and 16 new answers matched the frozen trial exactly. Historical
deferrals use pinned original outputs. For the other 2,176 older questions
we recomputed all routes, directly decoded diverted answers and checked
them against the frozen parent. All 1,792 familiar development turns took
the unchanged parent route. This shows retention on measured paths only.

An independent [12-pair reading check](../../evals/guard18_cases.py)
changed one detail per pair. Both 1.8 versions and 1.7-bridge scored
13/24, with just 1/12 pairs entirely correct. All 24 used the original
path. Raw Qwen scored 20/24 and 8/12 pairs. Both raw Axiom controls and
the original language model scored zero. Finding relevant names remains
much easier for Nano than tracing behavior across small code changes.

## Training and checks

- The [mixture](prepare.py) contained 2,862 function examples, 2,560
  calls, 1,024 code lookups, 1,024 instruction examples and 768 replay
  turns. That is 8,238 turns, 621,510 tokens and 159,056 answer targets
  per epoch. The screen reserved 4,695 normalized prompts, including
  numeric variants and shared 12-word sequences. This does not rule out
  concept overlap or overlap in earlier pretraining.
- The [first fit](rejected.json) was discarded because reverse lookup
  always targeted the first fact. We randomized the target, added parser
  checks and retrained before public scoring. Each fit ran two epochs
  and 1,030 optimizer steps on the final two blocks and normalization.
  The corrected run selected epoch one at 515 steps. Teacher-forced
  development loss fell from 7.545 to 2.361, then rose to 2.436. Neither
  epoch solved an entire typed call or program on the 48 examples of
  each kind in the language development split.
- CPU reconstruction reproduced the mixture, dev split and reader
  hashes. The readers reached 252/256 calls, 78/96 lookups and 170/318
  programs in development. Development informed feature choices. Each of
  the 159 fixed expressions has at least three authored behavior checks.
- Before public inference the first router lost 66 familiar successes.
  Keeping confident earlier Python generation and limiting instruction
  routing removed those losses. A separate source-blind CLI exercise on
  macOS arm64 initially scored 1/6. After signature handling changed,
  the same six prompts scored 3/6. These are development results.
- The MLX checks compared the installed tensors against both the frozen
  base weights and the selected tail. See [reproduction](README.md)
  for commands, local dependencies and the private evidence boundary.

## Next experiment

Prioritize compositional code tracing and argument binding with value
swaps, distractors and tests for intermediate results. Require novel
program families and correct answers on both sides of counterfactual
pairs. Track unrestricted generator accuracy separately. A larger token
run needs evidence that behavior transfers beyond the fixed expressions.
