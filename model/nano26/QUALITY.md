# Pre-fit quality decision

The proposed 10M-target arm needs 5M prose targets. After article and
development separation, title, language and numeric 12-word checks and
extra time-sensitive and noise filters, the old encyclopedia pool had
33,518 paragraphs and 2,530,749 unique positions. A seeded sample of
15 still contained a missing distance, broken grammar, repeated facts
and claims without context. Reject **the whole pool** for training. These
tests screen formatting and overlap. They do not establish factual accuracy.

Keep the two-seed 139,418-target supervised test unchanged. Instead of
filling the larger quota, test the first 1M positions per mixture as a
small, separate causal feasibility experiment. The only continuous prose
will be intact original reviewed scenes. Partition entire four-row units
between standalone narrative and question answering. Cap narrative
exposure at two and report template reuse. Use 100k, 500k and 1M diagnostics.
An improvement on these narrow materials cannot qualify the 10M or
100M expansion. Reassess educational data independently before scaling.

Use identical development checks for all candidates. Compare the two
diverse fits and the rich small pilot, plus the previous 2.5 interpolation
grid on each relative to the retained starting weights. Choose only by the
[predeclared ranking](PLAN.md), breaking ties by lower update scale and then
name. Report the two controls and the small pilot control separately. A
selected candidate with any lost prior successes stays experimental.
