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

| SU-P0-04 event/endpoint audit | Split embargo + unit grouping verified (claims match code). Thresholds CONFIRMED retrospective per-year q95 (test years included, not train-derived). CONFIRMED: event windows' 72h targets contain the cluster peak for only 6–29% of windows (Thames 6%) — `extreme_unit_mae` is an event-span error endpoint, not peak forecasting; median 64–100 overlapping windows per unit. Historical primary endpoint retained; EP-1 pre-event / EP-2 peak-oriented / EP-3 all-window / EP-4 lead-time / EP-5 exceedance-FAR definitions frozen for P1.2. `event_level_mae` zero-unit NaN guard added; 6 regression tests | `docs/audits/EVENT_ENDPOINT_AUDIT.md`, `data/results/event_endpoint_audit.json` |
| SU-P0-03 fidelity metric audit | Peak-duration flattening FIXED (per-window/per-draw excursions; ensemble mean kept as labelled field); `_has_full_metrics` validated ALL keys (was key[0] only); `draws_pooled` recorded; KS p distribution-level only; 5 regression tests | `docs/audits/SCIENCE_UPGRADE_INTEGRITY_AUDIT.md` (P0.3), `tests/test_p03_quality_semantics.py` |
| SU-P0-05 statistical robustness | Sign-flip exchangeability defect CONFIRMED (marginal symmetry ≠ joint symmetry under same-storm correlation; `paired_event_stats` docstring corrected). Cluster-robust recomputation (POT clusters merged at 168 h / 336 h; MC B=1e6 chunked, seed 20261130): headline counts ROBUST at 168 h — 12/20, 4/10 (SE-Aus tail exact 0.0007), 3/20, 0/24, 10/12; at 336 h sensitivity grouping several claims weaken (8/20, 6/10, 0/20, 6/12; thames most fragile). No further double-correction (7 families surveyed). MC SE verified (~1e-4 at p≈1e-4, B=1e4). Mechanism-light: heterogeneity real (cluster-robust p≈5e-4) but committed chi2 p overstated ~10–12 orders; severity robust exactly where reported. 7 regression tests | `docs/audits/STATISTICAL_ROBUSTNESS_AUDIT.md`, `data/results/p05_statistical_robustness.json`, `scripts/audit_p05_statistical_robustness.py`, `tests/test_p05_statistical_robustness.py` |

## In progress

- **SU-P0-06** manuscript wording pass: per-unit sign-flip p-values
  labelled conditional on the cluster-robust audit; confirmatory claims
  scoped to the 168 h rule with 336 h sensitivity; EP-0 event-span
  wording; retrospective-threshold wording; 168 h two-rules distinction.

## P0 open questions — RESOLVED (P0.2–P0.5)

1. P2 evaluated the ORIGINAL 2024-only window_index_v1 protocol (P0.2).
2. Season labels were wrong for 138/171 Thames windows pre-fix (P0.2).
3. `_has_full_metrics` validated only key[0] — fixed (P0.3).
4. Diffusion-TS scored in residual space; conditioning-asymmetry
   limitation documented (P0.3).
5. Sign-flip exchangeability audited; cluster-robust sensitivity
   executed; headline counts robust at 168 h (P0.5).

## Gate

Per owner mandate: **do not proceed with affected experiments until their
protocol is corrected** (P0 deliverables + impact matrix:
unaffected / affected / invalid / unknown).
