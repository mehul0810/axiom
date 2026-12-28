# Axiom 4.1 controlled continuation

Start from the experimental 4.0 75M model. The native encoder is frozen.
Target 25 million non-padding next tokens, ending on a whole record.
Keep learning examples separate from all development and test answers.
Use the screened training mix, including previous skills throughout.

Check development after approximately 250K targets, then at 5M, 10M,
15M, 20M and completion. Reset AdamW at stage boundaries. For each update,
try the full step from the last retained weights. If any previously
correct base or integrated development answer is lost, backtrack to
1/4, 1/16, 1/64, 1/256 and 1/1024 of that change. Compare article, task
and guard identities against the starting checkpoint throughout.
Reject a stage that has no safe step and stop if the initial check fails.
Keep the last accepted weights for later stages. No development labels
enter gradients. Report rejected updates and all effective fractions.

Freeze the result before replaying public, reading and paired coding
prompts. Require individual retention and better public performance
before considering further independent validation. No installation.
