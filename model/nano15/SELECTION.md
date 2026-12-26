# Development choice

After the initial two-pass run on the curriculum at `7b3749d`, both
readers deferred on all 40 story questions in development. No new
word selections helped the linked-reading set. With the benchmark
answers still sealed, compare one alternative training mix.

Keep the same architecture, initialization, 264,000 prompts, number of
optimizer steps and confidence thresholds. Replace 32,000 of the 48,000
inventory stories and 16,000 of the 24,000 reading prompts with new
verified contexts. Keep the other categories and the rehearsal quotas.
Measure any difference in source token counts. Train again from the
unchanged Nano 1.3 base, independently of the first trial.

Use the [development checks](../../evals/nano15_retention.py) only.
Prefer the new mix if it loses no correct 1.3 response on either the
1,792 familiar turns or 200 development examples, and if it improves
the number of new correct development answers minus twice the number
of incorrect new actions. This favors reliable changes over answer
volume. Keep the first run in a tie. The 200 development examples vary
ten basic patterns, so their scores cannot establish generalization.

The first run added 84 correct answers and made no incorrect changes
on the 200 examples. It preserved all familiar responses. Save its
[identity and development scores](initial.json), then choose one model
for the independent evaluation. No test answers, public results or
historical scores enter this choice. All [acceptance criteria](PLAN.md)
still apply.
