# Axiom Nano 2.7 results

**Use the integrated preview for experiments. Keep the installed model
unchanged.** Retrieval and calculation improved on new questions. The
first language results were flat, and a separate reading correction
improved the third sample. Public performance stayed flat. The new
standalone generator lost prior successes and does not qualify for use
as a replacement.

## Public benchmarks

Correct first answers on the same 143 selected examples as 2.6. These
are local samples, not full leaderboard scores. The Nano 2.6 baseline
uses the [guarded preview](../nano26/RECOVERY.md). The initial 2.7 policy,
strict policy and subsequent reading checks made identical public decisions.
Raw Nano columns use the standalone generators. Qwen is the pinned raw
Qwen3.5-4B 4-bit reference with thinking disabled.

| Public sample | Nano 2.6 | Nano 2.7 | Raw Nano 2.6 | Raw Nano 2.7 | Raw Qwen |
|---|---:|---:|---:|---:|---:|
| Compact RepoQA /25 | 22 | 22 | 0 | 0 | 25 |
| IFEval /26 | 0 | 0 | 0 | 0 | 22 |
| BFCL /20 | 12 | 12 | 0 | 0 | 13 |
| GSM8K /26 | 1 | 1 | 0 | 0 | 3 |
| HumanEval+ /18 | 6 | 6 | 0 | 0 | 13 |
| MBPP+ /18 | 7 | 7 | 0 | 0 | 15 |
| Polyglot /10 | 0 | 0 | 0 | 0 | 0 |
| **Total /143** | **48** | **48** | **0** | **0** | **91** |

The new selectors proposed no public changes. They require short supported
questions, while many public tasks call for code, tools, formatting or
reasoning beyond this executor. This experiment gives no evidence of a
public gain. All 276 model-specific code verdicts were accounted for.
Identical test, answer and grader combinations shared 142 distinct checks.

## Original comparison

The [first record](../../evals/nano27_first.json) preceded
[grading](../../evals/nano27_results.json). Both samples were independently
authored and checked. Each pair uses one passage and asks two questions.
Numerical pairs require a copy and a different calculated result.
Language pairs ask for two details, sometimes unstated. Literal answers
receive credit only after trimming outer whitespace.

| Independent questions | Nano 2.6 | Nano 2.7 | 2.7 strict | Raw Nano 2.6 | Raw Nano 2.7 | Raw Qwen |
|---|---:|---:|---:|---:|---:|---:|
| Extraction /60 | 7 | 13 | 7 | 3 | 3 | 48 |
| Calculation /60 | 0 | 1 | 0 | 1 | 0 | 5 |
| Language /80 | 14 | 14 | 14 | 4 | 5 | 65 |
| **First sample /200** | **21** | **28** | **21** | **8** | **8** | **118** |
| Both answers right /100 | 2 | 3 | 2 | 0 | 0 | 30 |
| Extraction /30 | 8 | 10 | 9 | 1 | 2 | 27 |
| Calculation /30 | 0 | 4 | 1 | 0 | 0 | 23 |
| Language /40 | 14 | 14 | 14 | 0 | 0 | 33 |
| **Confirmation /100** | **22** | **28** | **24** | **1** | **2** | **83** |
| Both answers right /50 | 4 | 5 | 4 | 0 | 0 | 33 |

Integrated 2.7 gained seven and six correct answers respectively, with no
lost successes. The first change was +3.5 percentage points (paired 95%
bootstrap interval +1 to +6, two-sided sign test p = 0.0156). Confirmation
was +6 points (+2 to +11, p = 0.0313). The sampling unit is the passage.
Each sample gained just one complete pair, p = 1 for each. These are
unadjusted comparisons on constructed sets. Different question mixes
and the large variation in raw Qwen calculation scores limit any
extrapolation. Neither the public sample nor these tests establish broad
reasoning ability.

## Retention and failure analysis

The primary integrated policy checked 548 proposals over 6,029 historical
decisions, changed 72 and gained 14. It checked 182 proposals over the
600 more recent 2.6 cases, changed six and gained two. No previous success
was lost and no changed verdict was unresolved. The strict comparison
gained three and two respectively without losses. These are paired replays
with reuse of unchanged decisions. The public cases overlap the historical
checks. This measures retention against 2.6 and does not establish that
all skills lost in older versions were recovered.

The standalone fit moved from 5 to 9 exact answers on 224 development
questions, without a single complete pair. The full update reached 27 but
lost six development successes. The selected one-eighth update preserved
all 239 correct out of 640 development checks. On the separate historical
teacher-forced check, both standalone versions agreed with all target
tokens including the stop marker on 1,057 of 2,176 sequences. Six gains
offset six losses. The first 200 free-running responses also exchanged
one gain for one loss. The integrated path keeps the earlier generator.

An independent CLI tester got the requested crate number right in the
default preview. The same preview returned an invalid list fragment on
a four-quantity question and the wrong person after a role swap. The
retained paths can still produce poor answers, especially when they
answer confidently from the wrong clause. Treat outputs as experimental.

## Reading follow-up

The first trial changed **zero** language answers on the first two sets.
The guard protected four successes and blocked twenty correct proposals
there. The [follow-up](LITERAL.md) lets an existing proposal correct
a finished fallback when an explicit copy request receives an empty or
unsupported response. It preserves every numerical decision. Code review
identified a risk with punctuated abstentions, differences in Unicode
or spacing, and counting questions that contain a word like “copy”.
The [conservative check](reading.py) adds those protections. Both rules
use the original trained parameters and the same candidate answers.

The first two sets had already been seen by then. Their **exploratory
replay** scores were 30/200 and 29/100 under the initial correction.
The conservative version scored 30/200 and 28/100. It also gained four
answers on the 6,029 historical decisions and five on the 600 additional
decisions over the first integrated trial. Neither follow-up lost a
success on replay. Combined with the first trial this yields 18 and
seven gains respectively against guarded 2.6 under the conservative rule.

An independent author and a second reviewer prepared 60 new passages with
120 questions. The [frozen responses](../../evals/nano27_transfer_first.json)
were scored by [replaying both guards](../../evals/nano27_literal.json).
The conservative rule was added during collection, before grading these
responses. Both follow-ups scored identically on this set.

| Additional reading set | Nano 2.6 | 2.7 first | 2.7 reading | Raw Nano 2.6 | Raw Nano 2.7 | Raw Qwen |
|---|---:|---:|---:|---:|---:|---:|
| Answers /120 | 24 | 25 | 31 | 11 | 12 | 113 |
| Complete pairs /60 | 1 | 2 | 4 | 0 | 0 | 53 |

Compared with guarded Nano 2.6, the reading preview gained seven answers
with zero losses (+5.83 points, paired 95% interval +2.5 to +10, p =
0.0156). Compared with the first 2.7 preview it gained six answers and
two complete pairs. The complete-pair gain over 2.6 remains uncertain
(p = 0.25). An independent tester of the conservative command got a
direct location right and missed an indirect question linking two actions
to the same person. Resolving those references and choosing the right
arithmetic operation remain priorities.

## Evaluation limits

All comparisons use greedy native prompts, a 2,048-token context and a
384-token response cap. The public controls reuse pinned 2.6 and Qwen
answers. All three independent sets used new reference runs. The primary
and confirmation questions had zero matches against 13,712 normalized
current lesson, answer and development texts. The additional sample also
passed the overlap checks. Exact text, digit patterns and twelve-word
matches cannot rule out semantic similarity or establish what Qwen
encountered during pretraining. The sets are authored in English. They
do not estimate real-world frequencies or establish nonregression on
unmeasured tasks.
