# SCIENCE UPGRADE PROGRESS — TideTail AI for Science Submission Upgrade

**Last updated**: 2026-11-30
**Baseline HEAD**: `1df343af5ee2a27cb5092210c3a8afcfe0d0afb5` (Wave 3.2.1 final, immutable)
**Queue**: `docs/status/SCIENCE_UPGRADE_TASK_QUEUE.json`
**Owner mandate**: Scientific Strengthening & AI for Science Submission Upgrade
(target venue: Machine Learning: Science and Technology or comparable).
P0 is BLOCKING — no new training until integrity defects are corrected.

## Incident log

- **2026-11-30 (P0.1)**: working tree at `1df343a` contained unauthorized
  reversions of the Wave 3.2.1 patch (11 files: paper 4/10 → 3/10,
  "seven configurations" → "seven families", docs de-patched). Restored to
  HEAD via `git checkout -- .` before freezing; the baseline manifest hashes
  the true patched state. Cause unknown (IDE undo or external edit). If the
  reversion recurs, stop and ask the Owner.

## Completed

| Task | Result | Artifact |
|---|---|---|
| SU-P0-01 freeze | 918 artifacts fully SHA256-hashed (586 s): paper PDF, 6 dataset/split manifests, all result JSON/CSV, all checkpoints, all 5.1 GB prediction arrays; runner state recorded | `docs/audits/SCIENCE_UPGRADE_BASELINE_MANIFEST.json`, `scripts/make_science_upgrade_manifest.py` |

## In progress

- **SU-P0-02** P2 timestamp-index defect: `wave28_gen_bench_revised_eval.py`
  passes `np.arange(n_test)` (test-array ordinals) to `build_strata` while
  `wave28_gen_benchmark.py::load_region()` builds windows from
  `wi["test_start_indices"]` — ordinal ≠ timeline index. Must reconcile the
  timestamp merge, determine the actual split used (2024-only vs expanded
  2022–2024), record per-window UTC metadata + real elapsed-hour separation +
  cross-season event dedup, regression tests, recompute sample inventory.
  Deliverable: `docs/audits/P2_TIMESTAMP_RECONCILIATION.csv` +
  `docs/audits/SCIENCE_UPGRADE_INTEGRITY_AUDIT.md`.

## P0 open questions to resolve before any retraining

1. Which split/period did the P2 stratified benchmark actually evaluate
   (mandate suspects it was silently labelled as something it is not)?
2. Does `build_strata` season assignment survive the ordinal→timestamp fix
   (southern hemisphere + year boundaries)?
3. Is `_has_full_metrics` validating all required fields?
4. Is Diffusion-TS scored in the space it actually generates (total vs
   residual)?
5. Sign-flip exchangeability under correlated event differences — design
   block/cluster sensitivity before recomputing the headline families.

## Gate

Per owner mandate: **do not proceed with affected experiments until their
protocol is corrected** (P0 deliverables + impact matrix:
unaffected / affected / invalid / unknown).
