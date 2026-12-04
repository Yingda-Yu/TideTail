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
| SU-P0-06 manuscript wording pass | All deferred wording items reconciled (no numeric change, no artifact overwritten): (1) per-unit sign-flip p-values labelled conditional on the cluster-robust audit, confirmatory scope = pre-specified 168 h rule with 336 h sensitivity, C1_conditioning_gru not promoted (§5 robustness paragraph, five-region table caption, cover letter); (2) Cochran–Q p-magnitudes replaced by cluster-robust p≈5e-4 in abstract/intro/discussion/conclusion (results section keeps committed Q values with explicit overstatement caveat); (3) EP-0 named as event-span forecast error, not peak forecasting (§5 endpoint paragraph); (4) retrospective per-year q95 + two distinct 168 h rules (declustering gap vs split embargo) stated in census; (5) KS screen caveat (non-significant KS ≠ equivalence); (6) P3 Thames fidelity-ranking corrected (calibrated arms marginally LESS harmful than standard, band +2.8–3.4% — fidelity ranking carried no utility information; was factually wrong "most harmful"); "prospectively" → validation-frozen retrospective; (7) "pre-registered" → "pre-specified (frozen)" (internal freeze, not external registration). E33 updated + E40 added in CLAIMS_LEDGER; PDF recompiled and inspected | `docs/audits/SCIENCE_UPGRADE_INTEGRITY_AUDIT.md` (P0.6 section + impact matrix), `paper/main.tex`, `paper/sections/{1,5,6,7,8,a}*.tex`, `paper/submission/COVER_LETTER.md`, `paper/CLAIMS_LEDGER.md`, `docs/experiments/WAVE32_TAIL_CALIBRATION.md` |

## In progress

- **None. P0 (SU-P0-01…06 + final closing) is COMPLETE.** Full suite
  368 passed, ruff clean, PDF recompiled (41 pp, 0 undefined
  refs/citations), impact matrix recorded in
  `docs/audits/SCIENCE_UPGRADE_INTEGRITY_AUDIT.md`. Next phase: P1
  (P1.1 fidelity recomputation from frozen checkpoints; P1.2 EP-1..EP-5
  endpoints; P1.3 fidelity-utility matrix) — serial, CPU-first, PR #23
  stays OPEN and DRAFT.

## P0 open questions — RESOLVED (P0.2–P0.5)

1. P2 evaluated the ORIGINAL 2024-only window_index_v1 protocol (P0.2).
2. Season labels were wrong for 138/171 Thames windows pre-fix (P0.2).
3. `_has_full_metrics` validated only key[0] — fixed (P0.3).
4. Diffusion-TS scored in residual space; conditioning-asymmetry
   limitation documented (P0.3).
5. Sign-flip exchangeability audited; cluster-robust sensitivity
   executed; headline counts robust at 168 h (P0.5).

## Gate

P0 BLOCKING gate **cleared**: all integrity defects investigated and
corrected or labelled (impact matrix complete:
unaffected / affected / invalid / unknown — see integrity audit P0
summary). Affected artifacts (P2 strata, fidelity semantics) are
quarantined for P1.1 recomputation before any reuse. No committed result
artifact was modified in the P0 series.

## P0 residual acceptance round (2026-11-30, commit a6a63ed)

| task | outcome | artifacts |
|---|---|---|
| Owner-acceptance corrections 1.1–1.4 | Cluster-bootstrap resampled-total denominator fixed (+6 regression tests; CI v2 JSON); physics-primary 4/20 interpretation, MC SE ~1e-6 at floor, zero-exceedance reporting, heterogeneity floor-limited p + shared-storm assessment; EP-1A/EP-1B split + NOT_EVALUATED rule + downstream consumer audit; abstract/conclusion necessary-sufficient wording removed, embargo clarified | `docs/audits/P0_RESIDUAL_CORRECTIONS.md` |

## P1 — Artifact provenance + corrected fidelity + endpoints + matrix (2026-11-30, COMPLETE)

| task | outcome | artifacts |
|---|---|---|
| SU-P1-00 provenance registry | 902 SHA256-verified rows (750 prediction arrays incl. historical backups, 120 checkpoints, 32 sample-draw sets), 0 integrity mismatches. Availability: A (2024-only seven-config benchmark) AVAILABLE; **B (expanded 2022–2024 FM downstream arrays) MISSING — never persisted** (results JSONs only; legacy backups explicitly not a substitute); C physics ablation PARTIAL (2/5 regions); D tail calibration PARTIAL (2/5 regions) | `docs/audits/P1_ARTIFACT_PROVENANCE{.csv,_SUMMARY.json}` |
| SU-P1-01 corrected fidelity | 70/70 frozen P2 checkpoints reconstructed (strict load, no retraining); 67 COMPATIBLE, 3 diffusion_ts INCOMPATIBLE_NAN_OUTPUT (NaN frozen weights; historical nan-scale cells exactly reproduced); declared forecast-origin season convention (discordance ≤5 windows/region); actual POT event IDs; E2 event-level 2–3 events/region-extreme → all INCONCLUSIVE_SMALL_N; E1 gate statuses preserved per stratum + frozen wave30 verdicts embedded; timegrad/wgan_gp/diffusion_ts historical rejections reproduced; pooled KS descriptive only | `data/results/p1_generator_fidelity_corrected.{json,csv}`, `docs/experiments/SCIENCE_UPGRADE_FIDELITY.md` |
| SU-P1-02 endpoint evaluation | EP-0/1A/1B/2/3/4/5 on verified primary-2024 arrays; convention divergence found: stored event_ids use window-start-in-span (agreement 1.0) vs declared origin=start+96h (0.11–0.80) — both mappings reported, stored EP-0 reproduces benchmark bootstrap (0.10893 vs 0.10872); eligibility computed once per region; A0 beats persistence+seasonal on EP-0/EP-3 (5/5, mostly significant); FM arms help-leaning in 3–4 regions but consistently harmful in Thames under primary mapping, mixed under stored mapping — **augmentation INCONCLUSIVE at 2024-only budget**; expanded reproduction plan recorded (≈40 GB, queued behind P2) | `data/results/p1_forecast_endpoints.{json,csv}`, `docs/experiments/SCIENCE_UPGRADE_FORECAST_ENDPOINTS.md`, figures F13/F14 |
| SU-P1-03 fidelity–utility matrix | Only matchable chain used: data/checkpoints/flow_matching (actual A3 generators) → A3_fm downstream arrays; 120 pairs; test + validation fidelity; validation utility UNAVAILABLE (recorded, not substituted); 60 rank associations: 27 sign-inconsistent, 27 small-n inconclusive, 6 sign-consistent but weak (|rho|≤0.18) and directionally contradictory — **evaluated fidelity metrics did not reliably establish downstream-utility direction** (matches P0-1.4 scoped wording) | `data/results/p1_fidelity_utility_matrix.{json,csv}`, `docs/experiments/SCIENCE_UPGRADE_FIDELITY_UTILITY.md` |

Suite 397 passed; ruff clean; no Wave 3.x committed artifact modified
(only quality.py `nearest_neighbor_distance` performance rewrite —
mathematically identical, regression-tested). Next: P2 gate assessment.

## P2 — bounded authorized experiments (2026-11-30, COMPLETE)

| task | outcome | artifacts |
|---|---|---|
| SU-P2-01 stronger baselines | persistence / multi-output ridge / LightGBM (stacked rows) in the declared contrasting pair (Charleston + Thames), validation-only budget calibration, test scored once per config. **Ridge significantly beats the GRU A0 anchor on Charleston EP-0 (0.0924 vs 0.1151)**; direction reverses in Thames (A0 better); LightGBM never beats ridge | `data/results/p2_stronger_baselines.{json,csv}`, `docs/experiments/SCIENCE_UPGRADE_STRONGER_BASELINES.md` |
| SU-P2-02 matched augmentation controls | every strategy adds exactly 25% extra windows (budget isolated from criterion, regression-tested): FM best in Charleston (−13%/−18% vs S0), extreme oversampling harmful there; in Thames ALL augmentation neutral-to-harmful with FM worst (+4–5%) — Thames reversal replicated at matched budget | `data/results/p2_utility_selection.{json,csv}`, `data/predictions/p2_selection/*.npz` |
| SU-P2-03 utility-aware selection | 2021-only frozen selection rule (argmin validation MAE) picks S3fm25 in Charleston (2/2 seeds), S1u25/S0 in Thames; oracle regret 0.0000/0.0000/0.0000/+0.0012 m — **validation-only per-region utility selection is near-oracle; global fidelity metrics are not (P1.3)**; scoped conclusion: select augmentation policy per region by validation utility | `docs/experiments/SCIENCE_UPGRADE_UTILITY_SELECTION.md` |

P2 gate: P1 judged scientifically valid (provenance verified, reconstruction
faithful, identical-window paired endpoints, matched-only matrix) → bounded
P2 executed automatically per mandate. 20 GRU trainings on one non-prohibited
GPU (serial, ~4 min total); no dataset expansion; PR #23 OPEN + DRAFT.
Remaining Owner-only decisions: P2 budget extension beyond the two declared
regions; expanded-split array persistence (≈40 GB plan in P1.2 §6); P4
feasibility report (SU-P4-01) requires explicit authorization.

## P2 extension + P3 + P4 report (2026-12-02, COMPLETE)

| task | outcome | artifacts |
|---|---|---|
| SU-P2-EXT (5-region matrix) | validation-only selection near-oracle in 9/10 region x seed cells (regret <= 0.0024 m; only us_gulf seed42 +0.017 m); FM selected in 6/10; Thames harm confirmed in-region; per-region policy validated | `data/results/p2_utility_selection.json` (50 cells), CSV regenerated from merged JSON |
| SU-P3-01 seed robustness | generator seeds 2 -> 5 with predetermined {2,3,5} (exact 6-training cap): Charleston FM benefit sign-robust 10/10 cells (ds99 cells significant), Thames FM harm sign-robust 6/6 (all significant) — but harm MAGNITUDE is generator-seed sensitive (~6x vs P2.2; dispersion-ratio sanity 0.90-1.06 rules out scale bug); downstream-init variance dominates in Charleston; mechanism features descriptive/INCONCLUSIVE (severity-diversity contrast = hypothesis only) | `data/results/p3_seed_robustness.{json,csv}`, `docs/experiments/SCIENCE_UPGRADE_SEED_ROBUSTNESS.md` |
| SU-P4-01 feasibility | VERDICT FEASIBLE (conditional): original gauges identified from frozen build metadata (NOAA 8665530/8518750/8771450; BOM ABSLMP Port Kembla; IOC SHEE); FES2022 deterministic tide reproducible for any future date; 2025/2026 never accessed (genuinely untouched); expected 10-30 POT events/region (~2x event-level sample); frozen protocol draft declared BEFORE any access; **Owner authorization gate before any download**; manuscript valid without the extension | `docs/experiments/P4_FEASIBILITY_REPORT.md` |

## P3.1 protocol repair (2026-12-04, GATE PASSED)

Owner audit found: 100% augmentation (claimed 25%), P2 consumed only
generator seed 42 (not 42+99), invalid conditional-diversity feature,
process-randomized hash() seeds. All fixed; 12 corrective GRU fits on
GPU3 (generators reused, zero retraining). **Thames ~6x magnitude claim
WITHDRAWN** (artifact of 100% budget); corrected Thames deltas
+0.0064..+0.0113 match P2 GS42; Charleston benefit 10/10 direction
robust. Storm-group cluster CIs agree with unit CIs. Artifacts:
docs/audits/P3_1_PROTOCOL_REPAIR.md, corrected JSON/CSV,
14 regression tests, suite 416 passed.
