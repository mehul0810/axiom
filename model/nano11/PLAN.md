# Axiom Nano 1.1 experiment contract

This campaign starts at random initialization with the same 65,389,057
parameters, byte vocabulary, seed and role IDs as Nano 1.0. Keep the tokenizer
fixed for this comparison. Its inconsistent grouping of digits is a known
limitation. No pretrained model, model-generated labels from Qwen, adapters,
chat history or tools are part of Nano. Qwen is an external comparator.

## Data and compute gates

1. Pin the local educational source, generated pools, source code and arrays.
   Exclude normalized matching prompts and matching contiguous 12-word spans
   against 70 public, 48 regression and 480 independently prepared cases.
   Hold out 128 records in each of the eight data categories before packing.
   These lexical filters cannot exclude all semantic overlap. Exact prompt
   uniqueness permits paraphrases and repeated skills.
2. Train approximately 25M targets in 256-token windows. Mean full development
   loss across eight categories and educational prose loss must both improve
   from initialization. Stop on nonfinite updates, critical resource state,
   unverified data, corrupted recovery position or a failed foundation gate.
3. Train the remaining 75M targets with 512, 1,024 and 2,048-token windows,
   keeping easier exercises in the mix. Preserve whole turns at budget
   boundaries. Use the completed 100M checkpoint as the prespecified
   candidate. Never select an update on public, regression or blind scores.
4. Evaluate raw models with identical ordered prompts, greedy decoding, a
   2,048-token context and a 384-token response limit. Keep the original
   21 cases separate from the additions. The former 48 unseen tasks are now
   regressions. The primary transfer measure is a fresh 480-task packet.
   Report every model including the prior 65M, 156M, Nano 1.0 and Qwen.
5. Require at least 7/70 public passes, improvement over Nano 1.0 on the 48,
   and a positive paired gain on the 480 across at least four categories
   before considering further compute. Require the overall fresh-task
   gain to be significant in a two-sided exact paired sign test at 0.05.
   Inspect regressions, invalid outputs and repetitions even on passing runs.
   This is a minimum scale decision. The stretch goals remain 50/70, 40/48
   and 400/480. The small adapted suites do not establish leaderboard scores.

## Conditional roadmap

| Cumulative targets | Focus | Required evidence before proceeding |
|---:|---|---|
| 100M | First full pilot | Apply the gates above |
| 250M | Broader language, algorithm and execution coverage | Positive fresh transfer and no loss of prior skills |
| 500M | Compositional problems and code repair | Gains on withheld generators and repositories |
| 1B | Long-context retrieval and multi-step reasoning | Gains on fresh length and reasoning splits |
| 1.5B | Hard examples and corrective supervision | Fewer errors without short-task regressions |
| 2B | Final instruction tuning | Repeat matched and fresh independent evaluations |

At each step freeze new evaluation cases before collecting more training
data. Stop on failed gates. Require a new reviewed corpus, verified
provenance, checks on independent samples and a measured compute budget
for every extension. No automatic continuation is scheduled. Do not fill
quotas by replaying the pilot. The proposed cumulative token shares are
20% education, 20% implementation, 15% execution, 15% math, 10% logic,
8% instruction formatting, 7% schemas and 5% retrieval. Revisit this
allocation using controlled comparisons before increasing model size.
