# Nano 2.4 experiment

The 2.3 preview accepted no new answers on either the public samples or
the independent test. Expand coverage by training the entire 65,389,057
parameter generator on diverse short reading tasks. Jointly train a span
head on prompt states to locate the beginning and end of the answer.
Continue from the exact language weights used in 2.3. Retain the prior
preview unchanged. Do not install or release the candidate.

Use only locally authored, checked lessons. Keep contrast pairs together.
Exclude protected prompts, earlier and new development sets and first
tests via normalized, number-pattern and 12-word overlap checks. Include
verified non-reading rehearsal. No model-generated answers, Qwen weights
or benchmark solutions enter training. Separate development by situation
and wording. Report actual counts, failures, learning rate and updates.

Before fitting, freeze independently authored tests and first answers
from integrated Nano 2.3, its raw generator and raw Qwen3.5-4B (4-bit).
Use the established 2,048-token context, greedy first answer, 384 output
tokens and native formats. Keep 40 broad tasks (instructions and Python)
separate from 40 short reading questions. Both are held out, with 20
contrasts per packet. A complete pair requires both answers correct.
Send prompts and IDs only to inference workers. Do not tune on these
tests or choose a checkpoint based on them. Freeze candidate answers
before grading new submissions with the existing isolated graders.

Compare the raw generator directly on both new packets and on earlier
raw retention. Report integrated public results across all 143 original
samples and verify every earlier 2.3 decision, including the additional
blind reviews. Reuse only verified inherited answers and scores. An
unchanged path does not imply an answer was correct. Keep raw and
integrated results distinct. Count lost successes individually.

Require more raw reading answers and complete pairs than the old base,
more integrated reading answers and pairs than 2.3, no decline in broad
answers or pairs, and zero lost earlier successes before recommending
independent confirmation. Report public changes separately. Keep a raw
checkpoint that loses prior skills experimental even if integration
protects those skills. No automatic promotion.
