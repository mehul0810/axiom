# Development decision before independent grading

The [language trial](language_trial.json) changed the last block. It
gained zero exact development answers and lost 222 familiar language
agreements, so keep the original weights. The [initial](initial.json)
hardest-error-only sampler selected 256 failed pairs in each round.
On the last development pass its reader deferred on all 160 questions.
The uniform reader completed 40 correctly. In particular, the hard-only
sampler concentrated on new structures and missed simpler transitions.

Run a second matched three-round comparison before opening any test grades.
Keep the same development split, acceptance criteria and confidence floor.
Vary the placement and number of transfers within generated training
stories. Reserve half of practice for uniform coverage and rank the rest
by step errors and uncertainty. Match the selected pairs by input quantity
count so the supervision and update budgets are identical. Require all
sampled exercises to pass the same independent checks in both arms.
Use the second experiment if its best development score exceeds the
original 40, keeping the fixed arm on a tie within a trial. Measure both
alternatives on independent questions only after the choice is frozen.
