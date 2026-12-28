# Nano 3.9 development pilot

Test a source-word disagreement rule and a short full-model update on
512 examples each from the verified 3.8 reading, checked Python,
reasoning and prior practice groups. Use one pass at 0.000005.
Compare complete answers including EOS given the correct prefix.
Reject any lost 3.8 base guard, integrated guard or integrated article
success. Stop on rejection and keep 3.8 as the unchanged comparison
control. Only a survivor may proceed to independent comparisons.
