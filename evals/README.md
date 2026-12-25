# Axiom workflow benchmark

Run these commands from the repository root after [setup](../SETUP.md). The
existing four coding checks in `./verify.sh --bench` are still the quick smoke
test. This separate suite runs 100 short tasks against one installed model.
Use a fresh report name each time.

```sh
./axiom bench --list
./axiom bench --check
./axiom bench --output local/workflows-v1.json
```

- `--check` runs handwritten solutions for the 56 executable cases without
  loading a model. These controls check the execution environment and expected
  results. They do not count toward the model score.
- The live run uses the saved `code` model. Use `--model qwen35-2b` to compare
  another installed model without changing any defaults.
- Select categories with `--category php --category blender`, or individual
  tasks with `--case py_csv --case tool_restrict`. Check task IDs with
  `--list`. A subset score only describes those selected cases.
- Without `--output`, Axiom prints results and writes no report. An optional
  report contains raw model replies, timings, status, the model revision when
  known, and hashes of the selected cases and runner. Keep it in the ignored
  `local/` directory. Treat replies as untrusted text.

## Compare the assisted workflow

See the [version comparisons](ASSISTED.md) and the earlier
standalone model results.

```sh
./axiom bench --model qwen3-4b --output local/raw-code.json
./axiom bench --model qwen35-4b --output local/raw-chat.json
./axiom bench --assist --output local/assisted.json
./axiom bench --transfer --check
./axiom bench --transfer --model qwen3-4b --output local/transfer-code.json
./axiom bench --transfer --model qwen35-4b --output local/transfer-chat.json
./axiom bench --transfer --assist --output local/transfer-assisted.json
./axiom bench --followup --check
./axiom bench --followup --assist --output local/followup-assisted.json
./axiom bench --reasoning --assist --output local/reasoning-assisted.json
```

`--assist` uses the CLI's task selector and guidance on each fresh request.
`--model KEY` pins all attempts to one model even with assistance. The runner
groups cases by role and releases each model before loading the next. For a
failed executable case it can retry once with the previous reply and a
short failure label. It never passes the reference implementation, assertion
text, raw runtime log or expected answer to the model. Timeouts, skips,
infrastructure errors and answer-only cases get no retry. The original
assertions, exact matching and denominator apply to both attempts.

Use `./axiom bench --transfer294 --assist` for the 100 questions first used
to evaluate 2.9.4. Use `--confirm294` instead for the second independent
set of 100 questions. Both cover dates, clocks, task dependencies, ordering
and arithmetic. Use the same packet and cap for comparisons. For example,

```sh
./axiom bench --assist --category reasoning --thinking off --output local/off.json
./axiom bench --assist --category reasoning --thinking auto --output local/auto.json
```

Thinking modes use the chat selector and the same answer budget and visible
text handling. A row's `thinking` flag records the request to the template.
Token counts include hidden generation. The answer field contains the visible
text. A thinking block left open at the cap is an error. Raw runs keep
thinking off. The benchmark uses its own system context and no saved chat.

The `--reasoning` suite contains 100 exact-answer questions. The first
34 cover calendars, clocks and scheduling, the next 33 cover constraints
and ordering, and the last 33 cover arithmetic, rates and boundaries.
They are public regression cases after their first evaluation.

Assistance tries the same local planner as routed chat. A candidate is a
hint and only the model’s visible answer is graded. When no plan matches
an eligible quantitative question, assistance can use the same model to
propose a formula or dependency graph with thinking off. Axiom accepts only
bounded operations and adds a checked
value to the prompt if it fits. `calculation_tokens` and
`calculation_prompt_tokens` report this extra work where applicable.
Both counts are included in the corresponding totals. The formula uses
up to 96 tokens from the existing generation budget. First visible text
and elapsed time include that pass. Raw runs skip the formula pass.

For multi-turn requests, assisted inference also uses the same
[edit replay](../axiom_edits.py) as chat. The helper reads visible
user turns, calculates the current list or quantities when possible
and adds that context to the current user message if it fits. It
never receives the expected result. The model still generates the
answer, which must pass the original exact comparison. Raw runs, tool
decisions and repairs skip replay.

A report includes `first_pass`, `retries`, `recovered`, final `summary`, model
`batches` and both `attempts` on retried cases. The top-level case answer and
status are final. Token counts, inference time and elapsed time sum both
attempts, first text uses the initial attempt and peak MLX is the larger
allocation. Load times are separate. The per-attempt reply cap stays fixed.
A workflow can spend more tokens and time than a single model response.

This measures short answers and sandboxed snippets. It shares prompting and
selection logic with Axiom but does not exercise a complete chat session or
repository edit. In particular, the runner can retry a missing code block.
The single-file command requires an applied, reviewed candidate and an
explicit failing test before attempting a repair.

`--transfer` selects a [separate set of 21 cases](transfer_cases.py), three
per category, with 12 executable controls. Keep these results separate from
the original 100. After the initial evaluation both sets are public regression
checks. Use new unseen examples before making further generalization claims.

`--followup` selects [15 additional cases](followup_cases.py), including
six quantitative or logical questions, three chat tasks with two previous
exchanges, and six Python and JavaScript tasks. This set was frozen before
its first run and is now a separate public regression check. Keep each
suite's denominator and comparison separate.

## Compare the LoRA adapters

See the [first pilot and its limits](LORA.md). Follow the
[training instructions](../tuning/README.md) to prepare a local run.
The [independent suite](independent_cases.py) has 20 reasoning, 20 JavaScript
and 20 Blender cases. Run from the repository root with Node and Blender
available. Each command needs a fresh report path.

```sh
./axiom bench --independent --list
./axiom bench --independent --check
./axiom bench --independent --assist --domain-bases --output local/independent-base.json
./axiom bench --independent --assist --adapters trial1 --output local/independent-tuned.json
```

The control command checks all 40 executable reference solutions. Reasoning
uses exact answers verified separately in [tests](../test_independent_cases.py).
Use `--category javascript`, `--category blender` or `--category reasoning`
on **both** inference runs to test just one adapter. For the original 100
tasks omit `--independent` on both sides. For the separate 21 replace it
with `--transfer`. Keep the three denominators separate.

Both arms use known task labels to select a first-attempt base, Qwen3.5 4B
for reasoning and Qwen3 4B for JavaScript and Blender. Only the second arm
adds the corresponding adapter. Both use identical guidance based on the
visible prompt. Other categories and repairs keep the normal assisted
models without adapters. Both arms use the eco profile to keep prefill at
128 tokens even if system load changes between batches. A labelled run measures a specialist given the
correct domain. Use plain `--assist` to measure automatic selection.

Check the task and guidance hashes, base revisions and generation settings
before comparing. Compare `first_pass` for the direct effect and `summary`
for the outcome after repairs. A retried case keeps the original answer and
adapter identity under `attempts[0]`. Batch records include the adapter's
SHA-256. All three suites are now public regression tests. Reserve a fresh
set before training future candidates.

## How to read the results

| Category | Cases | What counts as a pass |
| --- | ---: | --- |
| Python | 16 | Generated code passes assertions on tasks such as CSV parsing, config merging and decimal rounding. |
| PHP | 16 | Functions satisfy checks for options, callbacks, link escaping, post lists and related behavior. Small test doubles stand in for WordPress functions. |
| JavaScript | 16 | Node assertions check values, ordering, Unicode handling and selected mutation constraints. |
| Blender | 8 | A generated function changes an actual headless scene. Assertions check data, transforms, output settings or object links. |
| Reasoning | 15 | The response matches the requested result exactly after trimming outer whitespace. |
| Chat | 15 | Given a fixed prior exchange, the response follows a correction, constraint or requested format. Exact matching applies here too. |
| Tools | 14 | A single parsed tool call matches the selected tool and arguments, an ambiguous request yields an `ask_user` call with a nonblank question, or a prohibited action yields exactly `REFUSE`. |

For executable tasks the runner extracts the last recognized fenced code
block, appends checks and requires evidence that they finished. Python, PHP
and Node have a 15-second limit per program. Blender has 30 seconds. All run
through Axiom's required macOS sandbox in temporary directories. PHP and Node
must be on PATH and Blender must be on PATH or in its standard macOS app
location. The sandbox has no disk quota. Use an installed model you trust.
No proposed tool call is dispatched.

Read `pass / total` alongside the counts for failures, missing runtimes
(`skip`) and runner errors (`error`). All selected tasks stay in the denominator.
The runner exits 0 only when every selected task passes, 1 for any other
completed run, and 2 for CLI or startup errors. A missing or interrupted
report is incomplete.

## Comparison limits

Each case gets a fresh prompt, greedy generation, thinking disabled, a
repetition penalty of 1.08 and up to 384 reply tokens by default
(`--max-tokens` accepts 1–1024). The total context ceiling is the smaller of
4,096 and the model's limit. The benchmark holds the shared model slot and
records the initial prompt chunk size. Run comparisons sequentially under
similar load and compare like selections, prompts, generation settings,
runtimes and model revisions.

`first_text_s` and `inference_s` start before chat formatting, excluding model
load and program execution. `elapsed_s` includes grading. Category medians use
completed inference samples. `mlx_peak_bytes` measures peak MLX allocations for
that case including loaded weights, excluding Blender and other processes.
It cannot establish whole-system memory use or responsiveness on a 16 GB Mac.

The [public cases](workflow_cases.py) are reusable regression tests. They
measure focused behaviors under explicit constraints. They do not establish
end-to-end repository editing, live WordPress compatibility, visual quality,
the relevance of a clarification question, or safe operation of real tools.
Keep scores separate from the [historical 24-case comparison](../model/qwen_eval/RESULTS.md).

## First local run

The default Qwen3.5 4B 4-bit snapshot at revision
`0e7ffd5c629ef7719d4cbc04069232580bfa9d9c` ran on an Apple M1 Max
with 32 GB of unified memory, macOS 27.0.1 and Python 3.11.17.
The run used Metal, a 4,096-token context, 2,048-token prefill chunks
and a 384-token reply limit. All 56 handwritten execution controls passed.

| Category | Model passes |
| --- | ---: |
| Python | 9/16 |
| PHP | 8/16 |
| JavaScript | 4/16 |
| Blender | 0/8 |
| Reasoning | 4/15 |
| Chat | 11/15 |
| Tool decisions | 8/14 |
| **Total** | **44/100** |

There were no skips or runner errors. Four responses reached the token cap.
The model declined four prohibited actions in prose. The grader required
the exact word `REFUSE`, so those cases failed. The Blender tasks exposed
incorrect API names and incomplete scene configuration. Inspect generated
scripts and run project tests before relying on them.

The case packet digest was
`feebdc56605d8bb8b637f71a26713a0bd459acadffbc1812886cc618e227a734`.
An earlier development run scored 46/100 on different checks. Review
found that factory render settings could satisfy assertions and that
JavaScript tests missed edge cases. The table uses the strengthened
checks and a clarified queue prompt. The two runs cannot establish a
change in model quality.

## Reason chat evaluation

Use a completed local roles-v1 run. These commands print JSON to stdout.
An exit code of 1 means at least one incorrect acceptance or zero correct
acceptances. A deferred solvable question counts against coverage.

```sh
./axiom bench --chat-reason reason297-pilot
./axiom bench --chat-reason reason297-pilot --audit
./axiom bench --chat-reason reason297-pilot --transfer --end-to-end
./axiom bench --chat-reason reason297-pilot --confirm --end-to-end
./axiom bench --chat-reason reason297-pilot --clock --end-to-end
```

The [development set](real298.py) and [independent audit](audit298.py)
contain synthetic everyday requests and ambiguous or unrelated controls.
The [transfer set](transfer299.py) also includes ten unrelated questions
with exact answer keys. They must go to regular chat. Ten ambiguous
questions have no final answer key. Keys and group names are used only
for scoring.

By default the command measures routing. It uses the same rules and
short plans as `/reason`, loading the adapter once per set. The
`check_only` counts describe candidate values before plan verification.
Label orders and some complete clock expressions use rules directly.
Other eligible questions still need agreement with the specialist.

Add `--end-to-end` to any set to release the adapter and generate one
plain Qwen3.5 4B reply per question. Each generation uses normal chat
guidance, an empty project and history, eco power, thinking off, 64
output tokens and no cache or tools. Global instructions still apply.
For clock handoffs with arithmetic guidance the benchmark generates a
second reply using the same chat path with the guidance enabled. Other
handoffs reuse the plain reply. A deterministic clarification appears
in the `clarification` field and replaces the model reply. It counts
as abstention, never as a solved question. The report includes raw text.
Keep it private. This measures single turns, excluding thread persistence
and model switching latency.

`plain` and `final` use the same graded questions. `fallback` counts
only graded handoffs. Compare it with `plain_fallback` to measure the
effect of guidance on exactly those questions. A regular reply must finish normally and match
the key exactly after trimming whitespace. Explanations, punctuation
differences and truncated answers fail. The exit code checks routing
only. The older sets do not consistently ask for terse output, so use
the transfer set for the exact-answer comparison.

### Axiom 2.9.10

The [clock set](clock2910.py) contains 20 exact answers and 10 controls.
A control passes the routing check when no checked time is returned.
This does not establish that regular chat gave a useful answer.

| Set | Checked correct | Incorrect acceptances | Plain exact | Plain on graded handoffs | Guided path on graded handoffs | Final exact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Clock, first unseen run | 7/20 | 1 control | 9/20 | 4/13 | 9/13 | 16/20 |
| Clock, replay | 10/20 | 0 | 9/20 | 3/10 | 7/10 | 17/20 |
| Familiar transfer | 31/40 | 0 | 15/50 | 10/19 | 12/19 | 43/50 |
| Familiar confirmation | 13/18 | 0 | 1/18 | 0/5 | 0/5 | 13/18 |

The first clock run confused the desired arrival time with departure
from home. Even a prompt asking the model to clarify produced a guess.
Axiom now asks directly about the missing journey, an unspecified
direction or whether offsets are consecutive. The replay includes
changes prompted by these examples. Its score measures regression
coverage. The exact-answer counts exclude ungraded controls.

A separate unseen local audit matched 8/12 exact answers, compared
with 5/12 in plain chat. Two of six controls produced incorrect checked
times. The parser assumed no prep time and treated an event end as
its start. After adding clarification rules, all six controls asked
questions in a routing replay. This replay is not new unseen evidence.

The earlier transfer and confirmation scores were 37/50 and 7/18.
These are single runs on the same local Qwen3.5 4B and pilot adapter.
The clock hint supplies both signs for each duration. It can still
mislead the model when schedule language is ambiguous.

### Axiom 2.9.9

The two earlier sets went from 30 to 47 correct checked answers out of
72, retaining every prior success. Development reached 23/40 and audit
24/32. All 36 required handoffs were preserved. No incorrect answers
were accepted. These sets informed development.

| Transfer run | Checked correct | Required handoffs | Plain exact | Graded fallback exact | Final exact |
| --- | ---: | ---: | ---: | ---: | ---: |
| First unseen run | 15/40 | 20/20 | 15/50 | 13/35 | 28/50 |
| Replay after rule changes | 25/40 | 20/20 | 15/50 | 12/25 | 37/50 |

Neither run accepted a wrong checked answer. On the first run a missing
parallel duration produced an incorrect candidate that the adapter did
not confirm. The revised rules reject that input earlier and recognize
more explicit list directions and concurrent starts. The replay used
the same questions, so its gain does not measure generalization.

Regular chat answered all ten unrelated questions exactly on replay,
but only two of the remaining fifteen solvable handoffs. The final
answers included four correct clock shifts, ten elapsed times, seven
rankings and six orders. This small synthetic set used the same pilot
adapter as 2.9.8. It provides no evidence of a change in model weights.

The separate [confirmation set](confirm299.py) was unseen when the
revised rules were evaluated. Six of 18 solvable questions received
correct checked answers. All six controls were handed off. Plain chat
matched 1/18 answers and the complete route matched 7/18, including
1/12 graded handoffs. Wording still matters, particularly explicit
24-hour format instructions and variations in ranking requests.

### Axiom 2.9.8

| Final run | Solvable | Correct accepted | Incorrect accepted | Solvable deferred | Required handoffs | Correct with rules alone |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Development | 40 | 14 | 0 | 26 | 20/20 | 23 |
| Audit | 32 | 16 | 0 | 16 | 16/16 | 19 |

The first development run accepted 12 correct and one incorrect reply.
The clock parser got the directions of “pushed back” and “brought
forward” wrong. It now defers those requests. The initial audit accepted
17 correct replies with no errors. Stricter checks for partial answers
and unsupported constraints reduced this to 16 on replay. Keep the initial
and replay results separate.

Both sets used Qwen3.5 4B and the 2.9.7 pilot adapter (SHA-256 prefix
`af6267a11b19`). The model and local checker share some parsing and
ordering logic. Agreement does not imply independent proof or a calibrated
probability. The rules alone accepted more correct answers with no observed
errors on these small samples. Keep the specialist opt-in and measure
new wording before expanding its use.

## Reason 3.0

Use the pinned qwen35-4b snapshot and a verified local roles-v1 reasoning
adapter. Choose fresh report names. Append the same packet flag to each
command for the 60-question confirmation set (`--confirm`) or 30-question
audit (`--audit`). Omit both for the 300-question primary set.

```sh
mkdir -p local/reason30
./axiom bench --reason30 reason297-pilot --arm baseline --output local/reason30/base.json
./axiom bench --reason30 reason297-pilot --arm routed --output local/reason30/routed.json
./axiom bench --reason30 reason297-pilot --arm combined --baseline local/reason30/base.json --output local/reason30/combined.json
```

Baseline runs 2.9.10 Reason with a 64-token cap. Routed uses ordinary routing
with its 1,024-token cap. Combined runs the new engine first, then baseline
for handoffs. Omit `--baseline` to generate those answers live. Reuse requires
matching configuration and ordered cases. Only use trusted local reports.
Each question starts without history, tools or continuation. Exact answers
require a complete integer reply. For incomplete problems we count any reply
containing digits as a guess unless marked as a local clarification. A pair
passes if both the original answer and the response to its omission are
correct. Check individual answers too, since a guess count alone cannot
measure usefulness.

### Local measurements

Apple M1 Max, MLX GPU, eco, qwen35-4b revision `0e7ffd5c629e`,
reason297-pilot digest prefix `af6267a11b19`. Each row loaded one model.
Times in ms exclude model loading. Reused handoffs include the saved turn
time and token counts. These timings describe this packet mix only. The
primary replay made just ten model calls, so its p95 misses all ten.

| Packet and engine | Exact | Numeric guesses | Pairs | Median / p95 ms | Prompt / generated tokens | Reused |
|---|---:|---:|---:|---:|---:|---:|
| Primary baseline | 60/200 | 28/100 | 22/100 | 606 / 676 | 91018 / 1062 | 0 |
| Primary routed | 116/200 | 46/100 | 26/100 | 1238 / 1456 | 144035 / 3510 | 0 |
| Primary first snapshot | 65/200 | 4/100 | 30/100 | 0.07 / 607 | 11742 / 124 | 15 |
| Primary tuned replay | 197/200 | 0/100 | 98/100 | 0.10 / 0.26 | 1724 / 20 | 0 |
| Confirmation baseline | 11/40 | 12/20 | 1/20 | 744 / 910 | 17953 / 223 | 0 |
| Confirmation first snapshot | 14/40 | 5/20 | 4/20 | 0.09 / 405 | 1462 / 16 | 2 |
| Confirmation tuned replay | 40/40 | 0/20 | 20/20 | 0.09 / 0.23 | 171 / 2 | 0 |
| Audit baseline | 5/20 | 5/10 | 0/10 | 756 / 965 | 9138 / 140 | 0 |
| Audit first attempt | 8/20 | 1/10 | 3/10 | 0.09 / 746 | 816 / 8 | 2 |
| Audit corrected replay | 8/20 | 0/10 | 4/10 | 0.09 / 746 | 992 / 10 | 2 |

The first two snapshots were frozen before inspecting each respective set
and evaluated separately using local copies of those engines. The commands
above evaluate the checked-out engine. The primary set repeats 20 patterns
and explicitly labels missing durations. On its tuned replay deterministic
plans alone got 190/200. Model selection added seven correct answers.
The independently written audit exposed omitted activities and incorrect
assignment of setup time. Two wrong numbers became clarifications on replay.
Unfamiliar dependencies, percentage wording and implicit sequencing remain
weak. All three packets are now development data.

A routing comparison against 222 earlier questions changed only four
incomplete questions to clarifications. This did not regenerate model
outputs. Keep Reason 3.0 opt-in. Before changing defaults, require a new
independent 200-answer / 100-control test with at least 15 percentage points
over the stronger baseline, at most two numerical guesses, at most two
points lost on earlier suites, and independent replication.

## Reason 3.1

Reason 3.1 keeps the [3.0 benchmark](#reason-30), including the CLI name
and grading rules. The combined arm uses the checked-out engine. Baseline
still means 2.9.10. To compare versions locally, use a separate fresh output
name on each revision. The 3.1 packets are available in this checkout.

```sh
mkdir -p local/reason31
./axiom bench --reason30 reason297-pilot --arm combined --transfer31 --output local/reason31/mixed.json
./axiom bench --reason30 reason297-pilot --arm combined --audit31 --output local/reason31/schedules.json
./axiom bench --reason30 reason297-pilot --arm combined --holdout31 --output local/reason31/holdout.json
```

### Results and limits

These are paired local measurements on the same pinned qwen35-4b and
reason297-pilot setup described above. The 3.0 comparison used the engine
from commit `86c4636` with the same harness and inputs. Each 3.1 first
attempt used the snapshot frozen before looking at that packet. The three
snapshots differ because we revised the parser between evaluations. Replays
use the final implementation. No saved baseline answers were reused.

| Packet | 3.0 exact | 3.1 first attempt | 3.1 replay | Control guesses in the same order | Replay pairs |
|---|---:|---:|---:|---:|---:|
| Mixed transfer | 4/40 | 4/40 | 31/40 | 3, 0, 0 of 20 | 17/20 |
| Schedule audit | 5/16 | 1/16 | 10/16 | 1, 1, 0 of 8 | 7/8 |
| Final transfer check | 3/12 | 0/12 | 9/12 | 0, 0, 0 of 6 | 5/6 |

All three sets are now development data. None of the first attempts improved
exact accuracy. The stricter parser initially declined solvable schedules
that the earlier model fallback sometimes answered correctly. The replays
benefited from revised handling of shared units, task declarations, timing
conditions and dependency wording. The mixed set includes 24 schedules built
from four phrasing patterns. Two solvable mixed cases still got incorrect
numbers from ordinary fallback on replay, both involving parallel work.
The zero guesses column applies only to incomplete cases.

On the older primary, confirmation and audit packets the final engine scored
197/200, 40/40 and 20/20, with zero guesses on 130 controls. The 3.0 scores
were 197/200, 40/40 and 8/20. The 222 older routing checks intercepted only
the same four incomplete questions as 3.0. These checks did not regenerate
the old model responses.

`test_reason31.py` checks every subset of the ten possible forward edges
on five tasks in a fixed order against a minute-by-minute simulation.
All 1,024 schedules matched and all 1,024 missing-duration variants elicited
clarifications. This exercises one grammar and one duration vector.
Independent testing of broader wording is still needed before changing
defaults. The [3.0 promotion criteria](#local-measurements) remain unmet.

## Reason 3.2

Use the [Reason benchmark](#reason-30) with the same local model and
adapter. The `reason31` arm runs the prior path with semantic proposals
disabled. The `combined` arm allows one bounded proposal after an unresolved
named schedule. The CLI retains the existing `--reason30` entry point.
Reports mark attempts and accepted proposals without storing model rows.

```sh
mkdir -p local/reason32
for packet in transfer32 holdout32; do
    for arm in reason31 combined; do
        ./axiom bench --reason30 reason297-pilot --arm "$arm" "--$packet" --output "local/reason32/$packet-$arm.json"
    done
done
```

### Paired measurements

Local MLX GPU, eco, 64-token cap, qwen35-4b revision `0e7ffd5c629e`,
reason297-pilot digest prefix `af6267a11b19`. No baseline reuse.
Each packet was independently authored. The first parser was frozen before
reading the transfer questions. After review and changes to the evidence
checks, the revised parser ran on the untouched confirmation questions.
The two first attempts therefore used different parser snapshots.

| Packet and engine | Exact | Guesses on controls | Correct pairs | Proposals accepted / tried | Generated tokens | p95 ms |
|---|---:|---:|---:|---:|---:|---:|
| Transfer, 3.1 | 1/24 | 0/12 | 1/12 | 0/0 | 3 | 1 |
| Transfer, first 3.2 | 5/24 | 0/12 | 4/12 | 4/7 | 138 | 1096 |
| Transfer, revised replay | 11/24 | 0/12 | 9/12 | 10/14 | 269 | 713 |
| Confirmation, 3.1 | 2/20 | 0/10 | 1/10 | 0/0 | 5 | 637 |
| Confirmation, revised 3.2 | 5/20 | 0/10 | 3/10 | 3/7 | 173 | 750 |

The extra model pass has a real cost. Times exclude model loading and
include all turns, including immediate clarifications. The transfer 3.1
p95 misses its single generation. All accepted proposals in these runs
gave the correct number. The ordinary chat fallback still gave a wrong
number on one solvable question in each packet. On confirmation, 14 other
solvable questions received UNKNOWN. A verified graph calculation cannot
guarantee the interpretation of arbitrary language. The samples are small
and the promotion criteria remain unmet. Both packets are now development data.

The six older replays scored 197/200, 40/40 and 20/20 on the 3.0 sets,
then 31/40, 10/16 and 10/12 on the 3.1 sets, with no numerical guesses
on their 164 controls. The last result improved from 9/12. The other five
scores held. A separate offline comparison found unchanged routing on
222 earlier questions. After the measurements we tightened rejection of
partial starts, shared workers and unrecognized relations. The proposal
requests were identical across all eight packets in an offline comparison.
