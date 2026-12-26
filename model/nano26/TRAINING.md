# What changed in the 65M generator

All fits started from the same 65,389,057-parameter Axiom model retained
through 2.3. The local machine was an M1 Max with 32 GiB unified memory.
Only Axiom weights and independently prepared inputs entered training.
The [quality decision](QUALITY.md) explains why the larger run stopped.

## Matched reading update

The [run record](matched.json) includes all four fits. Each ran 432 updates
across two epochs in batches of up to 32 examples, with 139,418 supervised positions. Of
these, 107,424 were rehearsal. The 2.5 curriculum used 1,281,024 padded
positions and the new curriculum 1,276,928. The first control reuses the
verified 2.5 full update. The second seed changes the batch order. These
are two orders of the same examples from the same initialization.

| Full update | Exact /128 | Missing facts correct /22 | Both /64 | Reading loss | Earlier gains | Earlier losses |
|---|---:|---:|---:|---:|---:|---:|
| Starting model | 4 | 0 | 0 | 5.669 | 0 | 0 |
| 2.5 lessons, 2501 | 4 | 0 | 1 | 4.242 | 11 | 7 |
| Diverse lessons, 2501 | 13 | 6 | 0 | 3.745 | 8 | 6 |
| 2.5 lessons, 2602 | 5 | 0 | 0 | 4.251 | 12 | 9 |
| Diverse lessons, 2602 | 16 | 8 | 1 | 3.768 | 13 | 11 |

The starting model had 238 successes on 640 earlier development examples.
Each gain and loss compares individual examples with that model. The
diverse curriculum improved individual reading scores over the matched
controls in both runs, including
answers with supplied evidence (7 and 8 versus 4 and 5). Pair accuracy
did not improve consistently. Every full update lost earlier answers.
These are teacher-forced exact target sequences including the end token.
The [development selection](selection.json) also tested smaller updates.
One quarter of the second diverse update ranked highest. It retained
all 238 earlier successes, gained one and reached 5/128 reading answers
with no complete pairs. The full-strength results above describe
experimental fits. Only this selected update went into the raw comparison.

## Causal pilot

The [mixture record](pilot_inputs.json) counts non-BOS prediction positions,
including prompt tokens at half weight. Each arm trained for 258 updates
of 16 windows with 256 predictions per window including padding. The
[run record](pilot.json) reports actual milestones, losses and peak memory.

| Training input | Control | Higher share of narrative |
|---|---:|---:|
| Narrative scenes | 300,262 | 500,136 |
| Checked code | 249,956 | 199,984 |
| Instructions and reading | 249,888 | 149,981 |
| Reasoning | 49,914 | 49,914 |
| Earlier skills | 149,980 | 99,985 |
| **Total** | **1,000,000** | **1,000,000** |

Each arm saw the same 6,144 unique narratives from 48 scenes. The control
repeated 840 paragraphs once and the other arm repeated 5,483 once.
The higher narrative share therefore mostly tests repetition. All other
records appeared once per arm. Program verification uses pinned execution
checks. Canonicalizing function bodies removed 25 pairs containing 38
matches with the 128 development programs. It cannot detect every
equivalent implementation.

| Loss, lower is better | Start | About 100k | About 500k | 1M |
|---|---:|---:|---:|---:|
| Control, held-out prose | 5.118 | 5.212 | 5.449 | 5.575 |
| Higher narrative share, held-out prose | 5.118 | 5.230 | 5.519 | 5.686 |
| Control, code | 1.751 | 1.707 | 1.778 | 1.774 |
| Higher narrative share, code | 1.751 | 1.697 | 1.812 | 1.813 |

Neither arm reproduced a complete reference program. Both finished with
2/128 development reading answers and zero complete pairs. The control
lost 33 previously correct development answers and the other arm lost 25.
There is no case for scaling this mixture.

## Integrated development

Of 4,032 supervised reading examples, 2,920 belonged to complete contrasts
that the shared span features could express. The reader fit only those
contrasts. The [calibration grid](reader_fit.json) selected the new weights
at margin 0.5. There were 38 proposals, 19 accepted changes, 7 explicit
abstentions and 72 extra tokens across the 128 requests. Exact answers rose
from 8 to 21 and complete pairs from 1 to 4, with no lost correct answers.
The same examples selected this threshold, so the [first-use results](RESULTS.md)
are the appropriate test of transfer.
