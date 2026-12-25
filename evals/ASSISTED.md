# Assisted workflow results

## Axiom 2.9.4 compared with 2.9.3

On a second independent set, Axiom answered **44/100** correctly on first
exposure, up from 41/100 on 2.9.3. All three new passes were ordering
or scheduling questions. The 50/100 target remains open.

| Reasoning set | 2.9.3 | First 2.9.4 comparison | After reviewing misses |
| --- | ---: | ---: | ---: |
| [Established 100](reasoning_cases.py) | 28 | 40 | 64 |
| [Transfer 294](transfer294_cases.py) | 37 | 37 | 46 |
| [Confirmation 294](transfer294_cases.py) | 41 | 44 | 47 |

The established set was already public. Each additional set consists of
100 independently authored questions with 20 each on dates, clocks,
scheduling, ordering and arithmetic. The prompts and keys were frozen
before inference. Only the first comparison for each new set measures
unseen performance. After inspecting the first packet we expanded time
interval and schedule parsing. After inspecting the second we corrected
backward date offsets, known finish times and fractional hours.

On the confirmation set the first candidate scored 8/20 on dates,
11/20 on clocks, 2/20 on scheduling, 6/20 on ordering and 17/20 on
arithmetic. The corresponding baseline was 8, 11, 1, 4 and 17.
The largest remaining gap is extracting dependencies from prose.
The solver can still misread a condition, and the model can ignore a
correct candidate. Grading uses only the visible reply with the existing
exact-match rules.

## Regression suites

| Suite | 2.9.3 first attempt | 2.9.3 final | 2.9.4 first attempt | 2.9.4 final |
| --- | ---: | ---: | ---: | ---: |
| Original | 79/100 | 89/100 | 80/100 | 89/100 |
| Transfer | 14/21 | 14/21 | 14/21 | 14/21 |
| Follow-up | 13/15 | 14/15 | 13/15 | 14/15 |

The earlier reports used 2,048-token prefill. Resource management selected
128 tokens here. Five cases changed relative to the previous reports.
Replaying all five on both versions at 128-token prefill produced identical
answers. Both versions passed `bpy_shared_mesh` and `tool_decline` and
missed `py_version`, `js_ordinal` and `plan_c_05`. There is no evidence
from that replay that the new planner caused those differences.

Runs used local MLX on an M1 Max, Python 3.11.17, the existing Qwen
models, a 4,096-token context and a 384-token response cap. Both new
packets used matched 128-token prefill. Regression suites ran during
development. Subsequent fixes left local plan results unchanged across the
136 public prompts. We reran affected checks, including the confirmation
packet, on the corrected build. No weights were trained or changed.

### Thinking comparison

On the same 24 reasoning cases from the three regression suites,
automatic mode selected thinking eight times. An early run exhausted
the response budget on eight questions. Reserving half the reply for
the visible answer eliminated those errors. The final comparison still
favored the default off setting.

| Mode | Passed | Median inference | Total inference | Generated tokens | Peak MLX |
| --- | ---: | ---: | ---: | ---: | ---: |
| Off | 23/24 | 0.37 s | 13.17 s | 202 | 2.60 GiB |
| Auto | 18/24 | 0.80 s | 48.08 s | 2,659 | 2.60 GiB |

Both runs used Qwen3.5 4B with 128-token prefill. Timings exclude model
load and reflect one local run each. Generated tokens include intermediate
work. See [benchmark instructions](README.md) for the suite flags.

## Axiom 2.9.3 compared with 2.9.2

The biggest improvement came on familiar reasoning problems. On the
first 100 independently written questions, both versions scored **19/100**.
After expanding support for English dates, time intervals, dependencies
and ordering, the same 100 scored **28/100**. That rerun measures development
progress. On a separate 12 questions written after the first review, the
score rose from **1/12 to 3/12**. The two additional passes were a timer
crossing midnight and a four-item ordering problem. All three new dependency
questions still failed.

| Suite | 2.9.2 first attempt | 2.9.2 final | 2.9.3 first attempt | 2.9.3 final |
| --- | ---: | ---: | ---: | ---: |
| [Original](workflow_cases.py) | 71/100 | 81/100 | 79/100 | 89/100 |
| [Transfer](transfer_cases.py) | 13/21 | 13/21 | 14/21 | 14/21 |
| [Followup](followup_cases.py) | 13/15 | 14/15 | 13/15 | 14/15 |

Across these three suites, reasoning improved from 14/24 to 23/24.
The remaining miss was an ordering problem where the local operation
returned the correct letter but the model gave another answer. The
benchmark grades the visible answer. No previously passing case failed
on the matched rerun.

An earlier original-suite run scored 89/100 with 128-token prefill for
initial attempts. It lost `py_version` and `js_ordinal` and gained
`bpy_shared_mesh` and `tool_decline` alongside the reasoning gains.
The table uses the final code with 2,048-token prefill matching the
baseline. The differences alone cannot establish their cause.

Tests ran on an M1 Max with 32 GB, macOS 27.0.1, Python 3.11.17 and
local MLX, with the same models, 384-token cap and grading rules.
No training was involved. Run `./axiom bench --assist --reasoning` for
the [100 new cases](reasoning_cases.py). The final breakdown was 10/34
on dates and schedules, 3/33 on logic and ordering, and 15/33 on rates
and boundaries. The initial comparison used the same questions and keys
with shorter IDs and separate category labels for each group.

<details>
<summary>Separate 12-question check with exact answer keys</summary>

| Question | Expected | 2.9.2 | 2.9.3 |
| --- | --- | --- | --- |
| What date is 18 days after February 17, 2024? Give only the date in Month D, YYYY format with the full English month name. | March 6, 2024 | fail | fail |
| A show opens on January 9, 2027. Rehearsals start 23 days earlier. Return only the rehearsal start date as Month D, YYYY using the full English month name. | December 17, 2026 | pass | pass |
| Starting from August 28, 2025, advance the calendar by 39 days. Write just the resulting date in English as Month D, YYYY with the month spelled out. | October 6, 2025 | fail | fail |
| A timer starts at 22:47 and runs for 158 minutes. What time does it finish? Reply only in 24-hour HH:MM format. | 01:25 | fail | pass |
| The clock reads 04:12. What time was it 5 hours and 37 minutes ago? Give just the 24-hour time as HH:MM. | 22:35 | fail | fail |
| A film begins at 13:56 and lasts 2 hours and 9 minutes. Return only the end time in 24-hour HH:MM format. | 16:05 | fail | fail |
| Tasks A and B have no prerequisites and take 9 and 14 minutes respectively. C takes 8 minutes after A finishes. D takes 6 minutes after both B and C finish. Independent tasks may overlap. What is the minimum time in minutes to finish all tasks? Answer with the number only. | 23 | fail | fail |
| P takes 5 minutes and has no dependency. Once P ends, Q needs 11 minutes and R needs 7 minutes, each depending only on P. S requires R to finish and takes 9 minutes. With unlimited parallel workers, how many minutes until all tasks can be done at the earliest? Return only the integer. | 21 | fail | fail |
| K takes 12 minutes with no prerequisite. L takes 6 minutes with no prerequisite. M needs 5 minutes after L finishes. N needs 4 minutes after K and M are both complete. O takes 3 minutes after N finishes. Run tasks in parallel when possible. Give only the earliest total duration in minutes as a number. | 19 | fail | fail |
| Order A, B, C and D from first to last. C comes after A. B comes before D. A comes after D. Reply only with the four letters in order without spaces. | BDAC | fail | pass |
| Five cards J, K, L, M and N form a row. M is before K, J is after N, L is before M, and K is before N. What is the order from left to right? Write only the five letters together. | LMKNJ | fail | fail |
| Arrange P, Q, R and S in a line so that Q is after S, R is before S and P is after Q. Give just the ordered letters from first to last with no separators. | RSQP | fail | fail |

</details>

## Axiom 2.9.2 compared with 2.9.1

Exact multi-turn replies improved from **15/21 to 18/21** across the
three public suites. The new passes were `chat_priority`, `chat_list`
and `chat_fresh29_route`. No previously passing task failed.

| Suite | 2.9.1 first attempt | 2.9.1 final | 2.9.2 first attempt | 2.9.2 final |
| --- | ---: | ---: | ---: | ---: |
| [Original](workflow_cases.py) | 69/100 | 79/100 | 71/100 | 81/100 |
| [Transfer](transfer_cases.py) | 13/21 | 13/21 | 13/21 | 13/21 |
| [Follow-up](followup_cases.py) | 12/15 | 13/15 | 13/15 | 14/15 |

The earlier eight conversations improved from 6/8 to 8/8. A swap followed
by a move and a partial undo on an order now passed. A separately written
set of eight scored 4/8 on both 2.9.1 and the initial 2.9.2 build. After
reviewing those misses, we added support for named properties, locations,
more edit verbs and neighboring items. The 8/8 rerun is a development
result. All three public transfer chat cases still failed, covering
status revisions, protected text and batch allocation.

On a further six unseen conversations both versions initially scored
4/6. Each passed all three selective undos and one of three ordering
tasks. With support for reversing a row and more ways of describing
relative positions, the rerun passed 6/6. Both new sets are now known
examples. Their first runs showed no gain on unseen prompts.

We ran the [assisted workflow](README.md#compare-the-assisted-workflow)
on a 32 GiB M1 Max with the same 4-bit weights, 4,096-token context,
2,048-token prefill and 384-token generation limit. The 2.9.1 grader
reproduced all 159 public attempt outcomes. All 74 executable controls
passed. After refining replay, we repeated every public chat case and
both eight-conversation sets. The other 115 public tasks have no prior
turns and receive no replay context. Public chat scores stayed the same.
After the final ordering changes we reran the six affected conversations
and confirmed identical replay context on all 152 earlier cases. We also
checked both README examples across a CLI restart and verified the saved
user messages against the original inputs.

## Axiom 2.9.1 compared with 2.9.0

The four coding regressions from 2.9.0 passed again on 24 December 2026.
`py_diff_keys`, `js_css` and `py_transfer_inventory` passed on the first
attempt. `php_tags` needed one repair to keep the string `'0'`.

| Suite | 2.9.0 first attempt | 2.9.0 final | 2.9.1 first attempt | 2.9.1 final |
| --- | ---: | ---: | ---: | ---: |
| [Original](workflow_cases.py) | 67/100 | 76/100 | 69/100 | 79/100 |
| [Transfer](transfer_cases.py) | 12/21 | 12/21 | 13/21 | 13/21 |
| [Follow-up](followup_cases.py) | 11/15 | 12/15 | 12/15 | 13/15 |

Across the three sets, exact multi-turn replies rose from 14/21 to 15/21.
The gain came from decoding an earlier vocabulary with a later formatting
rule. List edits, reordering, protected text, retries and batch allocation
still produced incorrect answers. All three transfer chat cases failed.

An additional eight conversations were written independently and frozen
before inference. Using the same Qwen3.5 4B model, 2.9.0 passed five and
2.9.1 passed six. The new pass recovered a corrected room number with a
leading zero. Both versions missed a sequence of moves and a partial undo.
This small check cannot establish general chat reliability.

We compared the saved 2.9.0 reports with new [assisted runs](README.md#compare-the-assisted-workflow)
on the same 32 GiB M1 Max, using the same weights, case sets, grader and
384-token budget. All 74 executable controls passed. In the first transfer
run, a PHP filtering hint also appeared when empty strings had to be kept.
That run scored 12/21. After narrowing the hint, we reran all 21 transfer
cases. A separate CLI conversation returned an extra line before the
decoded answer. We tightened the formatting guidance, repeated that
conversation and reran all 15 follow-up cases. We checked the final model
selection and prepared messages against the tested versions. Only the PHP
header and decoding prompts changed, both covered by the reruns. These
public cases informed development and measure regression recovery.

## Axiom 2.9.0 compared with 2.8.0

On 24 December 2026, the assisted workflow passed **76 of 100** original
tasks, up from 69 with [2.8.0](https://github.com/mehul0810/axiom/commit/51b9b58ad4e722ddbde8370f6c8ceb18b3b7e2ca).
Both versions used the same local model weights. Each executable task
could receive one repair after a failed check.

| Suite | 2.8.0 first attempt | 2.8.0 final | 2.9.0 first attempt | 2.9.0 final |
| --- | ---: | ---: | ---: | ---: |
| [Original](workflow_cases.py) | 63/100 | 69/100 | 67/100 | 76/100 |
| [Transfer](transfer_cases.py) | 9/21 | 10/21 | 12/21 | 12/21 |
| [Follow-up](followup_cases.py) | 10/15 | 11/15 | 11/15 | 12/15 |

The original suite gained ten passes and lost three. JavaScript rose from
8 to 12 of 16, reasoning from 4 to 7 of 15 and Python from 12 to 13 of 16.
PHP fell from 16 to 15 of 16. Blender, chat and tool decisions stayed at
4/8, 13/15 and 12/14. The three regressions were `py_diff_keys`,
`php_tags` and `js_css`. Nine of 21 repair attempts succeeded.

Transfer reasoning rose from 0/3 to 2/3. Python gained
`py_transfer_backfill` and lost `py_transfer_inventory`. Chat still
passed 0/3. On the separately authored follow-up set, reasoning rose
from 4/6 to 5/6. Both versions passed 6/6 coding tasks and only 1/3
multi-turn chat tasks. The follow-up set was frozen before inference
and is now public. Its small sample limits generalization.

We ran both versions on a 32 GiB M1 Max using Metal, the two 4-bit model
revisions listed below, a 4,096-token context, 2,048-token prefill chunks
and a 384-token limit per attempt. The optional formula step used up to
96 of those tokens. It checks arithmetic but can select the wrong formula.
All 74 executable controls passed. No scored run had skips or runner
errors. The 2.8.0 grader reproduced all 162 candidate attempt outcomes.
Final fixes to language guidance and bundled notes left the selected
models and prepared prompts identical for all 162 attempts. We checked
those inputs again without repeating inference.

These [workflow checks](README.md#compare-the-assisted-workflow) measure
the combined changes. They do not isolate retrieval quality or predict
success on a whole repository. The timings below belong to the earlier
standalone comparison.

## Earlier comparison with standalone models

On 24 December 2026, Axiom passed **69 of 100** public tasks with assistance.
The strongest standalone model passed 55. In a separate set of 21 fresh tasks,
assistance raised the score from 7 to 10. The new cases are now public, so
future runs measure regression on known tasks.

### Original suite

| Task | Qwen3 4B | Qwen3.5 4B | Assisted first attempt | With repairs |
| --- | ---: | ---: | ---: | ---: |
| Python | 10/16 | 9/16 | 11/16 | 12/16 |
| PHP and WordPress | 14/16 | 8/16 | 15/16 | 16/16 |
| JavaScript | 7/16 | 4/16 | 5/16 | 8/16 |
| Blender Python | 0/8 | 0/8 | 3/8 | 4/8 |
| Reasoning | 3/15 | 4/15 | 4/15 | 4/15 |
| Chat | 10/15 | 11/15 | 13/15 | 13/15 |
| Tool decisions | 11/14 | 8/14 | 12/14 | 12/14 |
| **Total** | **55/100** | **44/100** | **63/100** | **69/100** |

Axiom recovered 6 of 22 failed executable cases on a second attempt.
Against Qwen3 4B alone, the final workflow passed 20 previously missed cases
and lost six previously passing cases. The losses were `js_unique`, `js_route`,
`reason_slots`, `chat_list`, `tool_credentials` and `tool_decline`. In the last
two, the model refused in prose and failed the exact format requirement.
No proposed tool was dispatched. PHP used WordPress test doubles.

### Fresh cases

The [second set](transfer_cases.py) was authored separately and frozen
before inference. Each category has three cases. The original and fresh
scores have different denominators and task mixes.

| Task | Qwen3 4B | Qwen3.5 4B | Assisted first attempt | With repairs |
| --- | ---: | ---: | ---: | ---: |
| Python | 2 | 2 | 2 | 2 |
| PHP and WordPress | 2 | 2 | 1 | 2 |
| JavaScript | 2 | 2 | 2 | 2 |
| Blender Python | 1 | 1 | 2 | 2 |
| Reasoning | 0 | 0 | 0 | 0 |
| Chat | 0 | 0 | 0 | 0 |
| Tool decisions | 0 | 0 | 2 | 2 |
| **Total** | **7/21** | **7/21** | **9/21** | **10/21** |

One of five retries succeeded. The three additional passes over Qwen3 4B
came from Blender and tool decisions. All six chat and reasoning prompts
failed the strict checks. Keyword routing also sent a chat request about
adding filenames to the coding model. Three cases per category cannot
establish broad reliability.

### Cost of the extra attempts

| Suite | Run | Median inference per task | Total model load | Wall time | Peak MLX | Peak macOS footprint |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 100 | Qwen3 4B | 0.650 s | 1.07 s | 102.84 s | 2.65 GiB | 3.03 GiB |
| 100 | Qwen3.5 4B | 0.878 s | 1.30 s | 126.65 s | 2.92 GiB | 3.46 GiB |
| 100 | Assisted | 0.863 s | 3.04 s | 164.11 s | 3.23 GiB | 3.83 GiB |
| 21 | Qwen3 4B | 1.001 s | 0.64 s | 35.13 s | 2.63 GiB | 2.97 GiB |
| 21 | Qwen3.5 4B | 1.477 s | 1.27 s | 41.45 s | 2.93 GiB | 3.47 GiB |
| 21 | Assisted | 0.888 s | 3.16 s | 52.76 s | 3.15 GiB | 3.77 GiB |

Assisted inference sums both attempts before taking the median across tasks.
Wall time includes verification, model loads, grading and retries. Assisted
runs loaded three batches, including a separate repair batch. Peak MLX and
the macOS command footprint from `/usr/bin/time -l` overlap. Do not add them.
The machine was a 32 GiB M1 Max running macOS 27.0.1 with Python 3.11.17,
MLX 0.33.0, MLX-LM 0.32.2 and Blender 5.3.0. Timings are single observations
under varying thermal conditions. A physical 16 GB Mac remains untested.

### Method and limits

Follow the [reproduction commands and scoring rules](README.md#compare-the-assisted-workflow).
All 56 original and 12 fresh execution controls passed. Every scored run
finished with zero skips and zero runner errors. Each attempt used Metal,
a 4,096-token context, a 2,048-token prefill chunk and a 384-token reply limit.
Assistance combined routing, prompt guidance, local API retrieval and a
bounded repair. The comparison cannot isolate the contribution of each
change or establish a success rate for full repository edits.

The original standalone runs used the runner at `537c777` and reproduced
the previous 100 replies for each model. Regrading all 148 assisted attempts
with that same prior grader reproduced every recorded outcome.

| Input | Revision or SHA-256 |
| --- | --- |
| Qwen3 4B Instruct 2507 4-bit | `50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b` |
| Qwen3.5 4B 4-bit | `0e7ffd5c629ef7719d4cbc04069232580bfa9d9c` |
| Original 100 cases | `feebdc56605d8bb8b637f71a26713a0bd459acadffbc1812886cc618e227a734` |
| Fresh 21 cases | `0c5f01a0491a50dbad97f9690ac28d02eccca75f901805bd1c29b2650ec1ce8a` |
| Assisted runner | `2f3b0b2292896f47b459fff39c82b75d9972b3ef9bc56efbb998cd1d5a76178a` |
| Guidance and reference modules | `67caf6c119651a62bb4f6c90cfc8d5cbe908868f05aa7999db8039f9b7e9dbf9` |
