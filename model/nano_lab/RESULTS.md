# Nano supervised training measurements

**Keep the faster code available for controlled supervised experiments.
Keep both checkpoints out of the application.** The optimization passed
the [speed and fresh-case rule](PLAN.md), but both models failed every
complete scenario pair and lost all 16 earlier Nano 1.1 successes on the
480-task regression set. Keep the 250M expansion on hold.

## Throughput

One Apple M1 Max with 32 GiB of unified memory ran both arms locally using
Python 3.11.17 and MLX 0.33.0. Both started from the same verified
[Nano 1.1 export](../nano11/RESULTS.md). Each completed one pass of 1,510
updates over 12,073 packed windows with 2,936,769 non-padding targets,
including 537,748 supervised answer and end tokens. The 65,389,057
parameters, tokenizer, precision, context, optimizer and data order were
identical. See the [prespecified comparison](PLAN.md).

| Measurement | Dense | Selective |
|---|---:|---:|
| Synchronized training time | 272.15 s | 244.47 s |
| Non-padding targets per second | 10,791 | 12,013 |
| Supervised targets per second | 1,976 | 2,200 |
| Rows projected over the vocabulary | 3,090,688 | 632,704 |

Selective projection saved 27.68 seconds (10.2%) and increased throughput
by **11.3%**. It won all 15 full blocks of 100 updates. The last ten
updates took 1.47 seconds versus 1.40 for dense. The median ratio of
dense to selective time across all 16 blocks was 1.126. The order alternated
between blocks. Timings include host batch preparation, mask construction,
compilation and synchronized updates. They exclude loading, writing
checkpoints and grading. This is one matched run on one device.

All selected positions matched the original answer mask on every batch.
Of the 632,704 projected rows, 94,956 were zero-weight padding. On the
first real batch the two losses agreed to three decimal places and the
relative gradient difference was below 1%. Floating-point reductions
can differ. The final weights differ, so both exports require evaluation.

## Preparing verified data

The [CPU comparison](measure.py) used a separate sample of 8,192 generated
programming examples. Interpreter checks, deduplication, screening against
the 598 earlier evaluation prompts, round trips and packing produced
8,048 examples and 996,684 targets. The six packed arrays were byte-identical.
Their SHA-256 was `b161f650f80ece12707b5c97bda0883c42164fec26df42210444342f52b328e3`.

| Four tokenizer threads | Run 1 | Run 2 | Run 3 | Median |
|---|---:|---:|---:|---:|
| Scalar | 3.442 s | 3.347 s | 3.348 s | 3.348 s |
| Batched | 2.870 s | 2.860 s | 2.969 s | 2.870 s |

Alternating the order across rounds gave **16.7% higher throughput**
and 14.3% less preparation time. This sample excludes environment setup,
initial loading of the exclusion list and saving the arrays. Preparation
and training cover different workloads. Their speedups do not add.

## Transfer and regression

Every model received the same ordered prompts with greedy decoding, a
2,048-token context and a 384-token answer cap. All seven ran on the new
tasks. Both study models also ran on all 598 regression cases. The five
historical controls use the pinned [Nano 1.1 comparison](../nano11/RESULTS.md)
on those earlier packets. The public sample covers seven selected suites.
These counts describe local tasks, with no leaderboard claim.

| Raw model | New /160 | Full pairs /80 | Public /21 | Added /49 | Total /70 | Earlier /48 | Earlier /480 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Axiom 65M | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Axiom 156M | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Nano 1.0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| Nano 1.1 | 0 | 0 | 0 | 0 | 0 | 1 | 16 |
| Dense | 1 | 0 | 0 | 0 | 0 | 2 | 4 |
| Selective | 2 | 0 | 0 | 0 | 0 | 1 | 2 |
| Qwen3.5-4B 4-bit | 134 | 61 | 12 | 26 | 38 | 30 | 365 |

For each pair, a change to the prompt requires a different answer. Both
answers must be correct. The two study models shared one retrieval success.
Selective added one copy success and lost none against dense. Both missed
the other 158 cases. These low scores make the comparison insensitive to
small quality differences. They cannot establish equivalent model quality.

| New tasks, 40 each | Nano 1.1 | Dense | Selective | Qwen |
|---|---:|---:|---:|---:|
| Copy a value | 0 | 0 | 1 | 35 |
| Identify a Python function | 0 | 1 | 1 | 31 |
| Produce typed JSON | 0 | 0 | 0 | 34 |
| Supply tool arguments | 0 | 0 | 0 | 34 |

Both study models named a function actually present in the prompt on just
6 of 40 retrieval cases. Selective returned the same trimmed answer for
43 of the 80 pairs. Only 5 of 40 JSON replies and 19 of 40 tool replies
parsed with the expected outer type. Nano 1.1 reached 8 and 32 on those
format checks. A well-formed reply can still contain incorrect fields.

On the 48 earlier tasks, both models gained `nano-reason-01`, but only dense
retained `nano-math-01`. On the 480, both lost the parent's five Python,
one PHP, four JavaScript, four math and two reasoning successes. Dense added
one PHP, one reasoning and two instruction answers. Selective retained one
of those instruction wins and added a tool answer. Relative to dense it lost
`blind11-php-55`, `blind11-reason-47` and `blind11-instructions-46`.

Selective reached the response cap on one new case, one public case, one
of the 48 earlier cases and 12 of the 480. Dense reached it on 2, 1, 1
and 18 respectively. Selective gave an empty reply to `HumanEval/34`.
No other response from either study model was empty.

## Do the new models learn the generator's patterns?

After seeing the low independent scores, we ran a **separate exploratory
check** on 64 new prompts from the training generator, 16 per category.
It did not affect checkpoint choice or the prespecified decision.

| Raw model | Copy | Retrieval | JSON | Tool | Total /64 | Full pairs /32 |
|---|---:|---:|---:|---:|---:|---:|
| Axiom 65M | 0 | 0 | 0 | 0 | 0 | 0 |
| Axiom 156M | 0 | 0 | 0 | 0 | 0 | 0 |
| Nano 1.0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Nano 1.1 | 0 | 0 | 0 | 0 | 0 | 0 |
| Dense | 15 | 8 | 16 | 14 | 53 | 25 |
| Selective | 14 | 8 | 16 | 14 | 52 | 23 |
| Qwen3.5-4B 4-bit | 13 | 14 | 13 | 6 | 46 | 20 |

Use `itertools.islice(grounding.records(1902), 32768, 32832)` to reproduce
the slice. The training build rejected no pairs, so these were the next
32 pairs in the sequence. None matched a normalized training prompt.
The same 758-prompt screen passed. The [raw worker](../../evals/public_worker.py)
received IDs of the form `familiar-{category}-{index:02}` starting at zero,
plus the prompts. The ordered prompt digest was
`4bba78535ff4d560f9ddbf5ec68496ba55c05e44f0d666e0b4b3481a3b6d104b`.
The [grader](../../evals/public_transfer.py) compared JSON by typed value
and all other answers by trimmed exact text. Ten tool cases required the
exact Python call, so formatting can affect comparisons. Selective gained
one retrieval answer over dense and lost one retrieval and one copy answer.

Both checkpoints can solve many new examples in familiar formats. The
independent set changes wording, value types, document length and code
complexity together. This experiment cannot attribute the gap to any
one factor or establish that increasing parameter count would fix it.

For the next small trial, restart from the unchanged 1.1 parent. Interleave
verified examples of the earlier skills with the new instructions. Vary
one factor at a time on held-out development data, starting with wording
and identifier style. Reserve separate generators and repositories before
training. Require both complete-pair gains and retention of earlier skills
before increasing the token budget.

## Evidence

- Dense SHA-256 is `fbd15ea8632161e084aa5dcd8ed6b9ae8eb1a2c6fd3db2cafd9cd1c8d01284fe`.
- Selective SHA-256 is `1947a69af5e14933f4a0e2fba9451a6734e40c2bb8e8d406327f4187b1436bc1`.
- The [study manifest](study.json) pins the 32,768 generated examples.
  The [new packet](../../evals/grounding_cases.py) includes 48 real Python
  functions from 23 Axiom files. A separate reviewer solved all 160 tasks
  without the answer key before inference.
- An independent reviewer ran both final exports in the MLX worker on
  four additional prompts without inspecting source or reference answers.
  All eight replies stopped normally. Selective copied both changed codes
  correctly and failed a lookup that dense passed. Both failed the JSON
  extraction. These probes are outside the score tables.
- A second scan of decoded training segments across the parent run and
  both arms' shared data found zero normalized exact or 12-word span
  matches against these 160 prompts. Semantic overlap is still possible.
  The earlier 598 prompts are regression tests. Once used, the new tasks
  also become regression material.
