# Reusing Nano training artifacts

Use [the research review](STRATEGY.md) for the decision and experiment design.
Keep the latest two versions of the derived cache together. The current pair
is **2.8 and 2.9**. Earlier files required by an active consumer are dependencies.
An experiment directory's age alone never establishes that a file is unused.

## Reproduce the audits

From the repository root, use the existing local Python environment.

```sh
export PYTHONPATH=src
PY=local/qwen-env/bin/python
"$PY" -B -m evals.nano25_shortcuts --reader
"$PY" -B -m model.nano_lab.budget
"$PY" -B -m model.nano_lab.storage
"$PY" -B -m unittest -q test_nano25_shortcuts test_nano_budget test_nano_cache test_nano_storage
```

The shortcut diagnostic regenerates training examples from tracked sources.
Omit `--reader` for a standard-library lookup only. With the flag it fits
six temporary CPU readers, including two draw controls and four whole-template
folds. No installed weights change. The budget report needs the original
local training inputs and both sets of fitted weights. It checks the existing
fit records, counts answer tokens separately from end markers, and uses
the same seeded ordering as the frozen 2.4 and 2.5 training loops.

Storage inspection is read-only by default. It walks the bounded
`local/nano` tree, rejects links and special files, detects changes and
groups weights by SHA-256. File lengths count every path. Distinct lengths
count each weight digest once. Neither measures reclaimable space. For
example, [APFS clones](https://developer.apple.com/library/archive/documentation/FileManagement/Conceptual/APFS_Guide/FAQ/FAQ.html)
can share disk blocks while retaining separate writable files. Confirm
private allocation and measure volume free space separately. Preserve the
original paths required by the loader and never replace them with links.

### Current cache

The [2.9 freeze](../nano29/freeze.py) indexes the original 2.8 generator
and the answer and prose residual layers by reference. The [2.8 freeze](../nano28/freeze.py)
retains the 2.7 parent needed by its midpoint comparison. The
[2.6 pilot](../nano26/pilot.py) arrays still supply historical
training checks. Both live versions register the arrays as dependencies,
sharing their existing content. Only single-block
keys with a verified full SHA-256 and an explicit producer version qualify.
Carry live dependencies forward before retiring their last reference.
Use `"$PY" -B -m model.nano29 --check` for a read-only preview check.
The earlier [storage audit](STRATEGY.md) and its commands above concern
the 2.4 and 2.5 research files. The two-version policy applies to disposable
cache entries. It does not authorize deleting original files or evidence.

### Reuse in Nano 2.6

```sh
"$PY" -B -m model.nano26.runtime
"$PY" -B -m model.nano26 --check
```

The first command indexes checkpoint references and is only for an
environment that still retains the 2.6 cache version. Running it against
the current cache would attempt a stale write. The second command checks
the preview without writing. Earlier
`model.nano_lab.storage --index` is specific to 2.4 and 2.5. Its attempt
to reintroduce 2.4 is rejected after 2.6 enters the cache.
The index covers the training parents,
fit and selection files. It does not enumerate every runtime, recount,
training-data or CLI dependency. A missing reference is never permission
to remove a file.

* Import [schedule and profile](budget.py) for new training loops. Give
  `schedule` one length per example and explicit `seed`, `batch` and
  `epochs`. It yields the zero-based epoch and row numbers for one update.
  Pass `profile` triples of group, prompt and expected answer. Keep actual
  target counts and peak memory in the run record.
* Call [require_space](storage.py) with **peak additional bytes** before a
  fit. Include temporary shards, optimizer state, new weights and validation
  copies. The default adds the existing 3 GiB floor. Check again before
  writing large outputs. Do not assume the free space will remain available.
* Use `NanoCache(BASE.parent)` with `BASE` from `model.nano.data`. The
  private SQLite database lives under `local/nano-derived-v1`. Use
  `locate(cache, version, trusted_sha)` to reuse a verified weight. The
  caller supplies the digest from the model's trusted record and still runs
  the original loader's validation. Use `reference` with the fresh inventory
  and relative paths to index a new fit. For new training code, let the
  selected arm refer to its existing digest whenever the bytes are identical.
  Do not write another full model for a renamed selection.
* Cache only reproducible, derived bytes with names that include the source,
  tokenizer and preprocessing fingerprints. [NanoCache](cache.py) shares one
  blob per digest, supports 1,024 immutable keys per version and up to 8 MiB
  per entry. Cache hits are digest checked. A cache miss requires rebuilding
  from checked inputs. Keep original data, weights, verdicts, and unique
  training state outside the cache.
* Adding a newer version to the cache retires the oldest of two versions
  in the same transaction. Blobs still referenced by either remaining version
  survive. Ordering is numeric, so 2.10 follows 2.9. A late job cannot
  reintroduce an expired version. The private cache uses local file locking.
  It stops on unexpected files, links, integrity errors and conflicting
  writes. Preserve an affected directory for inspection before rebuilding.

## Retire an older trial safely

The two-version limit is automatic for this cache and its references.
Existing frozen trainers do not call these helpers. Original checkpoint
retirement remains a separate, reviewed operation. Do not add a third
persistent trial bundle without first checking the dependencies of the
outgoing one. Carry forward a still-required component once by digest.
Keep source, configuration, small manifests, licenses, verification hashes
and aggregate results in Git. Keep raw prompts, private responses, optimizer
states and weights out of Git. No background deletion runs.

For this pair, protect all installed exports including the 1.0 CLI default,
the 2.1 generator and its inherited routes, the 2.2b mappings and both
weights, the guarded 2.3 router and both 2.4 and 2.5 experiments.
Preserve the original 2.2 and grounding comparison weights used by saved
evaluation checks. Keep raw retention arrays and all evaluation evidence.
The [runtime](../nano25/runtime.py) and [scoring](../../evals/nano25_recount.py)
have different dependencies.

1. Stop if a writer is active. Record file identities, lengths and hashes.
   Test a single reversible move and restoration. Stage only verified
   inactive paths privately on the same filesystem.
2. Recheck every installed version, the 2.3 to 2.5 previews, the
   [2.4 recounts](../nano24/README.md), the [2.5 recounts](../nano25/README.md)
   and local regression tests. Compare against the original evidence.
   Restore anything with an active consumer. Never collect replacement
   answers as part of a recount.
3. Check the remaining files against the original inventory and retire
   only the specifically authorized set. Keep the private retirement
   manifest. Losing optimizer states prevents exact resumption. Losing a
   fitted epoch may prevent rebuilding an old export even if inference and
   saved-answer recounts still work. Neither action changes the default.

### Historical caches

The 1.4 and 1.5 training feature caches can be regenerated locally from
their retained input rows. Both were rebuilt and every file matched its
original digest in this review. The two historical diagnostic modules
`evals.nano14_numeric` and `evals.nano15_diagnostics` may need these
arrays. For an absent cache only, run the matching build command. The
builder refuses to replace an existing cache.

```sh
"$PY" -B -m model.nano14.batches
"$PY" -B -m model.nano15.batches
```

Compare each generated index digest with the tracked
[1.4](../nano14/batches.sha256) or [1.5](../nano15/batches.sha256) pin.
Allow about 3.45 GiB for both plus working space. The check applies to
these two caches only.
