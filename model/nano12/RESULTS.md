# Nano 1.2 results

**Experimental.** Nano 1.2 solved 12 additional unseen tasks and retained
all 17 previous Nano 1.1 successes on the earlier sets. Only two of 64 new
scenarios were correct in both variants. The [plan](PLAN.md) required
four additional complete pairs. The application defaults stay unchanged
and the 250M expansion remains on hold.

## Independent comparison

The [new packet](../../evals/blind12.py) covers 128 tasks in 64 adjacent
pairs. Each second prompt changes the required answer. All five controls
ran on the new prompts before grading. The 1.2 snapshot was frozen before
inspecting any scores. Each model received the same ordered prompts in
isolation with greedy decoding, 2,048 context tokens and a 384-token cap.

| Raw model | New /128 | Pairs /64 | Public /70 | Earlier /48 | Earlier /480 | Grounding /160 |
|---|---:|---:|---:|---:|---:|---:|
| Axiom 65M | 0 | 0 | 0 | 0 | 0 | 0 |
| Axiom 156M | 0 | 0 | 0 | 0 | 0 | 0 |
| Nano 1.0 | 0 | 0 | 0 | 0 | 1 | 0 |
| Nano 1.1 | 0 | 0 | 0 | 1 | 16 | 0 |
| Nano 1.2 | 12 | 2 | 1 | 1 | 18 | 15 |
| Qwen3.5-4B 4-bit | 79 | 32 | 38 | 30 | 365 | 134 |

The 758 earlier cases use the pinned five-model comparison results. Nano 1.2
ran all 886 cases. Its only public pass was a RepoQA function lookup in
the 49 additions. It scored 0/21 on the original pilot. Qwen scored 12/21
and 26/49. The other controls scored zero on both public subsets. These
are selected local tasks, not official leaderboard scores.

| New task type, 16 each | Nano 1.1 | Nano 1.2 | Qwen |
|---|---:|---:|---:|
| Copy a field | 0 | 5 | 14 |
| Extract from prose | 0 | 4 | 16 |
| Identify a function | 0 | 3 | 13 |
| Typed JSON | 0 | 0 | 10 |
| Tool arguments | 0 | 0 | 10 |
| Arithmetic | 0 | 0 | 6 |
| Reasoning | 0 | 0 | 3 |
| Code output | 0 | 0 | 7 |

The two complete pairs both involved field copying. Eight other pairs
had just one correct answer. In 38 pairs the candidate gave the same
trimmed reply to both prompts. It changed 32 of the parent's fresh
responses, all in the first three categories. None of the remaining five
categories improved. Four replies reached the output cap on the fresh
packet, three on public tasks, four on the 48, twenty on the 480 and
eight on the 160. No 1.2 reply was empty.

## Retention

All 17 earlier correct answers matched the original text exactly. The
candidate kept the one math success on the 48-task set, and the five Python,
one PHP, four JavaScript, four math and two reasoning successes on the
480-task set. It added two instruction answers there. It also added six
field values and nine function names on the earlier grounding set. This is
evidence of retention on measured tasks. The learned copy decision can
still override the language decoder elsewhere.

An independent reviewer checked the model order, prompt identities, grades
as recorded and case-by-case retention. A separate CLI check on macOS
27.0.1 arm64 used four new prompts. Only the arithmetic answer was correct.
Two short copy instructions and a prose question failed. Those probes are
outside the score tables.

## Training and controls

The [candidate](candidate.json) has 65,590,675 parameters. Its 201,618
new parameters were trained with AdamW on an Apple M1 Max with 32 GiB,
Python 3.11.17 and MLX 0.33.0. The other 65,389,057 parameters came from
the original Nano 1.1 checkpoint. All 80 language tensors matched the
parent exactly after reloading. Qwen contributed no data or weights.

The first development run at `c28c478` scored 27, 23, 20, 14 and 14 out of
64 across five passes. The revision broadened the curriculum, changed
word masking and predicted a joint span. The final 61,440-example run
used 2,880 batches of 64 across three passes. The matched development
sets isolate question phrasing and identifier changes from a base prompt.
Several training changes were made together, so the effect of each is unknown.

| Pass | Base /16 | Wording /16 | Identifier /16 | Both /16 | Total /64 | Copies on earlier development /768 |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 11 | 11 | 10 | 10 | 42 | 0 |
| 2 | 10 | 10 | 11 | 9 | 40 | 2 |
| 3 | 10 | 13 | 12 | 11 | 46 | 4 |

The development log's `false_copy` field counts actions on the earlier
development set. It does not check correctness. All four final copy
decisions were card lookups. Direct comparison against the keys showed
three preserved correct answers and one new success. The final update
alone ran on the independent packet.

The [training build](curriculum.json) screened both sides of each turn
against 950 reserved prompts and the separate 64 development cases.
It skipped 734 direct lookup examples from the earlier logic pool and
19 duplicate groups. All 15,360 positive pairs were independently checked
for exact single swaps. A separate scan of the original 100M training
segments found no normalized prompt or contiguous 12-word matches to the
128 new prompts. This cannot rule out similar content or exposure by other
models. An independent solver matched all 128 keys. Four questions were
clarified before freezing, without changing the answers.

## Next decision

Keep the frozen language decoder and focus on selecting the right value
when a single fact changes. Test short instructions and matched swaps with
unfamiliar names on new development examples. Reserve fresh scenarios for
the next independent run. Treat this packet as regression material from
now on. The results provide no evidence that scaling this curriculum
alone would address the paired failures or broader reasoning gaps.
