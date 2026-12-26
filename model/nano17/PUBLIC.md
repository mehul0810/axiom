# Why the public sample is flat

The [audit](../../evals/nano17_public.py) reproduced **70 identical
answers** for Nano 1.3, 1.5, 1.6 and both original 1.7 variants.
Only two answers differed between 1.2 and 1.6. Even 1.1 produced the
same text on 58 of these prompts. All 70 prompts round-tripped without
truncation. The longest Axiom input used 1,553 tokens. Together with
the 384-token cap this leaves 111 tokens in the 2,048-token window.

## What changed in the model

The 1.6 and original 1.7 readers each made zero new decisions here.
Every question went through an earlier path. The generator in the 1.7
package matches all **80 tensors and 65,389,057 parameters** of the
[1.1 pilot](../nano11/RESULTS.md) by name, shape, dtype and bytes.
The additional heads can change a response only on a route they support.
Keeping these heads specialized can improve selected skills while
leaving open-ended generation exactly as it was.

This is direct evidence about the evaluated inputs and weights. It cannot
determine whether increasing parameter count, training tokens or context
length would improve the score. The [earlier language update](../nano16/RESULTS.md)
lost familiar answers and was deliberately excluded.

## First-answer failure analysis

These are **ten cached examples per suite**, with the local grading
protocol. They are too small for official benchmark or leaderboard claims.

| Suite | 1.6 and original 1.7 | Raw Qwen3.5-4B 4-bit | Observed Axiom failures |
|---|---:|---:|---|
| HumanEval+ | 0 | 6 | Ten missing required definitions |
| MBPP+ | 0 | 9 | Ten missing required definitions |
| Polyglot | 0 | 0 | Seven missing definitions, three unparsable at the token limit |
| RepoQA | 1 | 10 | Six other identifiers, three malformed answers |
| IFEval | 0 | 6 | Three quotation, four bullet-count and three frequency failures |
| BFCL | 0 | 6 | All ten omitted the required function name |
| GSM8K | 0 | 1 | Seven wrong integers, three outside the bare-integer format |
| **Total** | **1/70** | **38/70** | **67 stops and three length limits** |

Raw Axiom 65M and 156M each scored 0/70. Nano 1.4 changed ten
answers relative to 1.6 and still scored 1/70. The sole Nano pass
from 1.2 onward was in RepoQA.

The audit verifies the report chain, hashes, model ordering, prompt
lengths and first responses. It repeats the non-code grading and checks
that identical answers have consistent grades. It parses the last Python
fence or the raw answer, and inspects top-level names and signatures.
It preserves the original sandbox grades without running stored code.
A missing definition means at least one required entry point is absent.
A parseable program alone says nothing about passing unit tests.

Scoring is strict. Two Qwen BFCL failures contain a valid call inside a
fence. No Axiom BFCL response includes even the required name. Seven
Qwen Polyglot outputs hit the token limit. These details make the
absolute scores sensitive to the protocol. They do not explain Axiom's
unchanged answers. No prompt, cap or scoring rule was relaxed.

## Recommended next experiment

Train a small, isolated adapter on the generator with exact interface
and execution checks. Start with independently specified functions
whose tests exercise edge cases, typed call generation checked against
schemas, grounded reading with distractors, and instruction contrasts
that change exactly one constraint. Mix in verified old skills. Use
held-out task families, unfamiliar repository layouts and unseen schemas
to select the adapter. Reject it on the first confirmed loss of a protected
success. Track interface success separately from semantic correctness.

Do not train on these 70 prompts, outputs or expected answers. Keep
the public sets for regression and use a separate, larger untouched
sample for a future estimate. The evidence does not support a large
undirected token run.
