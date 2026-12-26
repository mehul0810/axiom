# Axiom Nano 1.9 results

**The integrated model gained two public Python solutions and preserved
every checked earlier success.** The gain is narrow. The new generator
still fails the public tasks on its own. Keep both versions available
for experiments and leave the default unchanged.

## Public comparison

| Public sample | Nano 1.8-guarded | Nano 1.9 | Raw Qwen3.5-4B (4-bit) |
|---|---:|---:|---:|
| Four suites | 17/57 | 17/57 | 40/57 |
| Additional Python | 2/16 | 2/16 | 13/16 |
| Original seven suites | 27/70 | 29/70 | 38/70 |

These are [local sample results](../../evals/nano19_results.json).
All three samples had already been evaluated for Nano 1.8. They measure
regression on known tasks. They do not establish a leaderboard score.
The [plan](PLAN.md) fixed the comparison and acceptance criteria before
candidate inference. Both Nano versions use their integrated decoders.
Qwen is the pinned external reference. Each model received the same task
text, greedy decoding, a 2,048-token window and up to 384 output tokens.
We used the recorded 1.8-guarded and Qwen first answers and validated their
provenance, prompts and grades. No retries or grader feedback entered
generation. The 1.9 [response hashes](../../evals/nano19_first.json)
were committed before [sandbox grading](../../evals/nano19_sandbox.json).

| Original seven suites, 10 questions each | Nano 1.8-guarded | Nano 1.9 | Raw Qwen3.5-4B |
|---|---:|---:|---:|
| HumanEval+ | 4 | 5 | 6 |
| MBPP+ | 5 | 6 | 9 |
| Polyglot | 0 | 0 | 0 |
| Compact RepoQA | 10 | 10 | 10 |
| IFEval | 0 | 0 | 6 |
| BFCL | 8 | 8 | 6 |
| GSM8K | 0 | 0 | 1 |

The 70-question result rose from 38.6% to 41.4%. Both new passes came
from checking candidate expressions against examples in the supplied
prompt. Each passed the benchmark's executable checks. The two-sided
exact paired test gives p = 0.50 for two wins and zero losses. These
data give little evidence for a broad improvement.

| Other public samples | Nano 1.8-guarded | Nano 1.9 | Raw Qwen3.5-4B |
|---|---:|---:|---:|
| Compact RepoQA /15 | 12 | 12 | 15 |
| IFEval /16 | 0 | 0 | 16 |
| BFCL /10 | 4 | 4 | 7 |
| GSM8K /16 | 1 | 1 | 2 |
| Additional HumanEval+ /8 | 1 | 1 | 7 |
| Additional MBPP+ /8 | 1 | 1 | 6 |

Both samples had zero wins and zero losses. The additional Python
[grader](../../evals/holdout18_code.py) checks 5,567 base and extra
inputs across the 16 functions. A submission must pass the full set for
its function. Across the three samples, the integrated decoder used the
1.8-guarded path 124 times, example selection four times and the new
generator 15 times. All 46 earlier public passes were on the unchanged
path. The generator contributed zero new passes.

## Independent transfer and retention

On the [independently authored assessment](../../evals/unseen19.py),
integrated Nano improved from 8 to 10 of 48, with two wins and no
losses. It solved both sides of one of 24 contrast pairs, up from zero
(two-sided paired p = 1.0). This clears the planned minimum for a net
gain but rests on a single additional pair. Both gains came from
ordered arithmetic. Python reading stayed at 8/16 and independent code
writing at 0/16. Only two prompts activated the new readers. Neither
the typed composer nor the generator supplied a new independent Python
pass. The high development scores did not carry over to unfamiliar
instructions.

The integrated model had **zero losses across 4,135 earlier cases**.

- Historical score rose from 331 to 334 of 2,246, including the original
  70 public questions exactly once. The third gain came from the trace
  reader on an older task.
- The additional 57 and 16 public tasks and the 24 earlier reading tasks
  retained every prior success. Reading stayed at 13/24.
- All 1,792 familiar development prompts followed the unchanged path.
  This verifies continuity without claiming all were correct.

All 143 public questions were decoded live for 1.9. On the other 3,992
earlier prompts, the worker captured both answers for all three changed
routes. The other 3,989 used the same verified 1.8-guarded path. A
separate native test replayed every routing decision. These checks
cover the measured cases only.

## Language generator alone

The [initial fit](../../evals/nano19_initial_language.json) fell from
617 to 383 strict familiar matches out of 1,792. We rejected it for
standalone use. The [recovery fit](../../evals/nano19_language.json)
reached 881, with 314 gains and **50 regressions** against the 1.8
generator. This diagnostic checks the top token at every reference
position including the stop token, using teacher forcing. Familiar
implementation matches rose from 8 to 113 of 128. Matching a familiar
sequence does not demonstrate that unfamiliar programs execute correctly.

On the independent set the generator rose from 1 to 7 of 48, gaining
five reading answers and one sequence answer, with zero complete pairs.
On the public samples the 1.9 generator scored zero on all three and
lost the 1.8 generator's single IFEval pass. The integrated retention
result depends on keeping the earlier model available.

## CLI review

An independent reviewer ran the installed CLI on an Apple M1 Max with a
160-token cap. Four of five repeated development requests were usable,
up from one with 1.8-guarded. The reviewer checked the answers as text.
A JSON request still produced unrelated content. A sixth, fresh request
to trim and reverse a string returned a different function that extracted
a prefix. The reader can miss even supported operations under unfamiliar
wording, and the fallback can produce a plausible but unrelated answer.
These observations are separate from the sandbox results above.

## Decision

Keep 1.9 opt-in. Further work should target transfer to different
instructions and unseen operation combinations. Reserve those tasks
before training, check program behavior on boundary inputs and track
the standalone generator's losses separately. Use the same public
comparison and reserve a fresh sample for any claim of generalization.
