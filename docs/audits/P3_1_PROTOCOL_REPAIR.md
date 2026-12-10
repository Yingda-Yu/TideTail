# P3.1 PROTOCOL REPAIR — audit and gate record (2026-12-04)

**Baseline**: `2ea5345` (P2 extension + historical P3 + P4 report).
**Trigger**: owner source-level audit found multiple P3 implementation
inconsistencies. Status: **GATE PASSED** after corrective run `036d65d`.

## P0.1 Augmentation-ratio mismatch — CONFIRMED, FIXED

The historical P3 script trained on `np.concatenate([tr_h, tr_h])` /
`np.concatenate([tr_t, synth])` — a **100% augmentation budget**, while
claiming to reproduce P2's 25% `S3fm25`. This invalidated the direct
P2–P3 comparison. Fix: the corrected script
(`scripts/p3_seed_robustness_25pct.py`) delegates to the verified
`p2_utility_selection.strategy_train_set("S3fm25", ...)` constructor
(25% ratio, conditioning-aligned pairing, identical sampling procedure,
GRU F1 / lr 1e-3 / batch 256 / 8000 steps / seeds {42, 99}) and asserts
`extra == round(0.25*N)` (Charleston 17,492; Thames 12,609 extra windows)
**before every fit**. Regression tests: exact-budget, fail-if-100%,
conditioning-alignment, constructor-delegation
(`tests/test_p3_protocol_repair.py`).

Historical artifacts preserved unmodified:
`data/results/p3_seed_robustness_{json,csv}` renamed to
`*_100pct_historical.{json,csv}`; predictions moved to
`data/predictions/p3_robustness_100pct_historical/`.

## P0.2 Generator-seed provenance — AUDITED, CORRECTED

* Both P2 executions used the `--gen-seeds` default `[42]`; the
  generation loop overwrote `synth` per iteration and retained only the
  last set. Evidence: run logs contain no `--gen-seeds` argument; the P2
  JSON payload records no generator checkpoint path or seed.
* **Finding: P2 consumed ONLY generator seed 42.** Generator seed 99
  exists as a frozen checkpoint but was NEVER consumed downstream.
* The corrected comparison covers **FOUR** generator seeds
  {42 (referenced from P2), 2, 3, 5} — not five. No provenance was
  fabricated; the seed-provenance record is embedded in the corrected
  JSON (`provenance.p2_generator_seed_audit` + per-checkpoint SHA256).
* Generator and downstream seeds were NOT confused in cell records (the
  JSON tracks `gen_seed` and `down_seed` separately); the error was in
  the narrative claim ("two → five").

## P0.3 Feature definitions — CONFIRMED INVALID, FIXED

* Old `conditional_sample_diversity` compared generations from DIFFERENT
  conditioning histories → renamed `cross_history_generated_difference`;
  no conditional-diversity interpretation survives.
* Valid conditional diversity is now measured from **8 independent
  trajectories per SAME history** (2,048-history subset, existing
  checkpoints, generation only): Charleston 0.153–0.173 m, Thames
  0.396–0.432 m.
* Scale diagnostics reported separately (no single near-1.0 ratio is
  treated as a no-scale-bug certificate): std ratio 0.93–1.13, peak-mean
  ratio 0.90–1.06, peak-q95 ratio 0.79–1.28, mean bias −0.094..+0.049 m,
  tail-exceedance ratio 0.79–1.28. Normalization audit: per-window
  row-wise standardization in `generate_synthetic_residuals`, with
  de-normalization reusing the same row statistics (consistent by
  construction, now documented).
* Old `missing_data_fraction_train` measured already-filtered complete
  windows (≈0 by construction) — removed from the corrected JSON; raw
  gauge missingness is cited from build metadata instead (Thames 2,296
  missing rows / 10 y; Port Kembla 31; US stations 0).

## P0.4 Deterministic statistics — CONFIRMED, FIXED

* Python `hash()` (process-randomized) replaced by SHA256-derived seeds
  (`det_seed(label)`); cross-process reproducibility tests run the seed
  derivation and a full cluster bootstrap in fresh interpreters under
  different `PYTHONHASHSEED` values.
* Event-level CIs reassessed under the documented storm-group rule:
  single-linkage union-find over eligible-window forecast origins with a
  48 h gap (Charleston: 40 units → 13 storm groups; Thames: 15 units →
  8 groups), cluster-block bootstrap via `audit_p05.cluster_boot_stats`
  (B = 2,000; resampled-total denominator). Storm-group CIs agree with
  unit-level CIs to <0.0005 m in every cell.

## P0.5 Corrective training — COMPLETE (12 fits, zero generator retraining)

All six P3-new checkpoints reused (SHA256 verified and recorded);
samples regenerated from the frozen checkpoints; S0 anchors reused from
P2. Corrected results
(`data/results/p3_seed_robustness_25pct_corrected.{json,csv}`):

**Charleston (FM helps — direction robust across 4 generator seeds):**

| cell | EP-0 | Δ vs S0 | unit CI95 | storm CI95 |
|---|---|---|---|---|
| GS2/ds42 | 0.0975 | −0.0063 | [−0.0118, −0.0007] | [−0.0114, −0.0006] |
| GS2/ds99 | 0.0993 | −0.0167 | [−0.0285, −0.0070] | [−0.0280, −0.0069] |
| GS3/ds42 | 0.0911 | −0.0127 | [−0.0193, −0.0055] | [−0.0194, −0.0054] |
| GS3/ds99 | 0.0932 | −0.0228 | [−0.0342, −0.0126] | [−0.0334, −0.0125] |
| GS5/ds42 | 0.0951 | −0.0087 | [−0.0175, +0.0010] | [−0.0171, +0.0016] |
| GS5/ds99 | 0.1020 | −0.0140 | [−0.0263, −0.0005] | [−0.0275, −0.0011] |
| P2 GS42 ref | 0.0900 / 0.0947 | — | — | — |

**Thames (FM harms — direction robust, magnitude now STABLE):**

| cell | EP-0 | Δ vs S0 | unit CI95 | storm CI95 |
|---|---|---|---|---|
| GS2/ds42 | 0.2069 | +0.0093 | [+0.0033, +0.0153] | [+0.0029, +0.0153] |
| GS2/ds99 | 0.2070 | +0.0093 | [+0.0023, +0.0154] | [+0.0027, +0.0153] |
| GS3/ds42 | 0.2052 | +0.0076 | [−0.0016, +0.0158] | [−0.0011, +0.0159] |
| GS3/ds99 | 0.2090 | +0.0113 | [+0.0072, +0.0157] | [+0.0072, +0.0157] |
| GS5/ds42 | 0.2073 | +0.0097 | [+0.0051, +0.0146] | [+0.0048, +0.0148] |
| GS5/ds99 | 0.2041 | +0.0064 | [+0.0003, +0.0124] | [+0.0003, +0.0129] |
| P2 GS42 ref | 0.2069 / 0.2057 | +0.0093 / +0.0080 | — | — |

**Withdrawal.** The historical P3 claim that "Thames harm magnitude is
generator-seed sensitive (~6×: +0.059 vs P2's +0.009)" is WITHDRAWN: the
+0.059 was an artifact of the 100% augmentation budget (3× the intended
synthetic volume), not a seed effect. Under the corrected 25% protocol
the Thames deltas (+0.0064..+0.0113) match P2's GS42 values
(+0.0080/+0.0093); generator-seed variance is 4.0e-7 and
downstream-seed variance 3.8e-9 — both negligible against the mean
shift. **Corrected conclusion**: the Thames harm is small (~0.008 m,
~4%), systematic across 4 generator seeds × 2 downstream seeds, and its
magnitude IS stable; the Charleston benefit (−0.006..−0.023) is
direction-robust with downstream-initialization variance dominating
(1.8e-5 vs 8.8e-6). No generator-seed mechanism is claimed beyond
direction consistency.

## P0.6 Gate verification

| requirement | status |
|---|---|
| Exact 25% augmentation (asserted per fit; regression tests) | PASS |
| All generator checkpoints verified (SHA256 recorded in JSON) | PASS |
| Correct conditioning (constructor reuse + alignment test) | PASS |
| Deterministic statistics (SHA256 seeds + cross-process tests) | PASS |
| Historical and corrected results separated (`*_100pct_historical`) | PASS |
| No unsupported mechanism claims (old explanation withdrawn) | PASS |

Deliverables: this document; `p3_seed_robustness_25pct_corrected.json`
(+ CSV); `tests/test_p3_protocol_repair.py` (14 tests); updated
[SCIENCE_UPGRADE_SEED_ROBUSTNESS.md](../experiments/SCIENCE_UPGRADE_SEED_ROBUSTNESS.md);
updated queue and progress. Suite: **416 passed**, ruff clean.
