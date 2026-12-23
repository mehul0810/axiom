# Local smoke verification

On the 32 GiB M1 Max, each process used the native governor and MLX Metal.
The interrupted runs used a deliberate step 5 stop and the same run's optimizer
checkpoint to reach step 12. Both schedules used the same 4096 foundation targets
and 472 supervised targets. No full pilot measurements are included.

| Parameters | Direct peak MiB | Resumed peak MiB | Final foundation nats, both | Differing model entries | Differing Adam entries |
| --- | ---: | ---: | ---: | ---: | ---: |
| 65,389,057 | 2032 | 2023 | 8.3211016655 | 1 | 30 |
| 156,526,849 | 3874 | 3874 | 8.1154682636 | 4 | 65 |

**Exact parity failed.** Only embedding weights and their moment estimates
differed, by at most 2.33e-10. Validation and final training loss were identical
for each comparison. Two fresh uninterrupted 65m runs also differed by one
embedding weight and 24 Adam entries at the same maximum discrepancy. This
is consistent with small numerical variation on the GPU. It does not prove
long-run convergence equivalence.

The independent paired check, using the first training pair and no optimization,
gave loss 10.60214 and gradient norm 81.864 for 65m, loss 10.31523 and norm 100.826
for 156m. Both had 80 gradient tensors. The first 156m attempt stopped at the
resource gate. Retrying with the same safeguards succeeded.

Metadata and model exports are retained under ignored local/smoke65direct,
smoke65repeat, smoke65split, smoke156direct and smoke156split. Temporary smoke
optimizer weights were removed after tensor comparison to reclaim disk space.
Reproduce in new directories to compare optimizer tensors again. The training
program and sample planner used these SHA-256 digests.

```
854d9ebf330e19e8127ed11e26196a9a7e9861d1d6355367aef2fb3875cb60c9  pilot.py
0d0e69cebf0c6023a269e61fe70ba14e7faaa7c023a954373f72281ccdb509d5  plan.py
```
