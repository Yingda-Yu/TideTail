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
| SU-P0-02 P2 timestamp reconciliation | Defect CONFIRMED and fixed. `build_strata` was fed `np.arange(n_test)` (test-array ordinals) so every 2024 test window was assigned a 2015 timestamp (constant +78,904 h offset; Thames drifts to +1,632 h across 9 index gaps). Season labels wrong for 138/171 selected Thames windows (81%) and 1–3 per other region; 1 same-storm extreme pair (SE-Aus, ordinals 3621/3671, <168 h apart) entered all_extreme via per-season declustering; documented 72 h background separation was never enforced (160/season positional linspace). Split verified: P2 used the ORIGINAL 2024-only window_index_v1 protocol, NOT the expanded 2022–2024 protocol. Original replica reproduces committed `wave30_generator_fidelity.json` strata_sizes exactly (5/5). Loader fixed (actual indices + timestamps + separation in real hours + cross-season extreme declustering + enforced background separation); 12 regression tests; full suite 350 passed | `docs/audits/P2_TIMESTAMP_RECONCILIATION.csv`, `docs/audits/P2_TIMESTAMP_RECONCILIATION_SUMMARY.json`, `scripts/audit_p2_timestamp_reconciliation.py` |

## In progress

- **SU-P0-03** fidelity metric implementation audit (`eval_stratum` +
  `tidetail.quality.evaluate`): 10 listed issues incl. peak-duration
  flattening (already visible in `eval_stratum`'s `_dur`, which flattens
  windows before counting excursions), ensemble-mean vs trajectory
  metrics, `_has_full_metrics` (currently checks only
  `FULL_METRIC_KEYS[0]` — confirmed by inspection), Diffusion-TS target
  semantics, INCONCLUSIVE/REJECTED/NOT_EVALUATED semantics.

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
