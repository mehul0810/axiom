# Separate reader confirmation

The first integrated run is frozen. An exploratory recount found the
unwrapped reader located 20 of 40 answers and completed six pairs.
The integrated run answered eight and completed no pairs. Replacing
every previous answer would also lose existing successes.

Expose the frozen reader as an explicit extraction tool for users
who supply a passage and ask for a fact. Leave integrated routing,
standalone generation, weights, features and thresholds unchanged.
Keep all original results and the original success criteria.

Reserve a second independent set of 20 new passages with two distinct
literal questions per passage. Screen it against previous prompts,
development and training before inference. Compare the unchanged
primary 2.4 preview, integrated 2.5, direct reader and raw Qwen3.5-4B
on the same 40 prompts under the same limits. Count abstentions as
incorrect. Require more correct answers and more complete pairs
than both integrated models for a positive reader check. List losses
against both models. This is evidence about extraction only and
cannot qualify a base model or trigger a routing change.
