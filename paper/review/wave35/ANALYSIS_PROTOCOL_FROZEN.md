# ANALYSIS_PROTOCOL_FROZEN.md — Wave 3.5 retrospective re-analyses

Frozen before executing `scripts/wave35_targeted_reanalysis.py` (2026-12-10).
These rules are fixed **before** any new statistic is computed in this wave.
The underlying test predictions were already observed in earlier waves, so
every output below is **retrospective / exploratory**, never confirmatory and
never a prospective double-blind validation. No rule may be changed after
seeing outputs; any deviation must be documented in the report.

## Inputs (read-only)

- `data/results/p1_fidelity_utility_matrix.json` (120 matched pairs, 2024)
- `data/results/p2_utility_selection.json` (50 strategy–cell evaluations)
- `data/results/wave30_expanded_five_region.json` (20 primary contrasts, 2022–24)
- `data/results/wave30_mechanism_light.json` (severity dependence)
- `data/results/p05_statistical_robustness.json` (cluster flips, overlap)
- `data/results/p5_4_target_datum_audit.json` (target dispersion; retired-split basis)
- `data/results/p1_generator_fidelity_corrected.json` (E1/E2 status + inference)

No raw data, no new predictions, no training, no checkpoint selection.

## A. Dose–response (P2)

1. Candidate set: **all** pairs in the matrix — 5 regions × 2 architectures
   × 3 ratios {0.10, 0.25, 0.50} × 2 generator seeds {42, 99} × 2 downstream
   seeds {42, 99} = 120 pairs. No region, architecture, seed, endpoint or
   ratio may be dropped.
2. Endpoint: EP-0 event-span unit MAE. Report `delta_m` and `relative_pct`
   exactly as stored; negative = augmentation better than paired real-only.
   Other EP endpoints are reported in the JSON for completeness but the
   dose summary is EP-0 only (declared primary endpoint of the paper).
3. Aggregation: equal weight over the four run cells (2 gen × 2 downstream
   seeds) within region × architecture × ratio; report mean, median, min,
   max and the number of individual runs with delta_m < 0. Regions are then
   equally weighted for any pooled descriptive number (never unit-pooled
   inference).
4. Monotonicity: classify each region × architecture series from the three
   dose means as `INCREASING_HARM` (both successive differences > 0),
   `DECREASING_BENEFIT` (both < 0), or `NON_MONOTONE`. Report the two
   successive differences and the 0.5−0.1 contrast in percentage points and
   millimetres. No significance claim: three dose levels, four correlated
   runs, no independent dose randomisation.
5. Region-level dose pattern requires both architectures to have the same
   classification. Architecture interaction = (0.5−0.1 contrast, TCN) −
   (0.5−0.1 contrast, GRU), descriptive only.
6. Fidelity explanation: count distinct fidelity input vectors per region
   (five `all_extreme` metrics × generator seed) and verify whether fidelity
   varies with augmentation ratio/architecture/downstream seed for a fixed
   region × generator seed. If it does not, fidelity cannot explain the
   within-checkpoint dose slope; this is a design fact, not a causal test.
7. Simpler explanations: at the single ratio 0.25 (p2, GRU only) report
   FM-minus-best-non-generative-control per region × downstream seed and the
   fraction of the FM gain reproduced by the best control. No cross-ratio
   control comparison is possible; that limitation is stated, not imputed.

## B. Selection audit (P3)

1. Candidate set fixed by the artifact: S0, S1u25, S1e25, S2n25, S3fm25.
   Cells: 5 regions × 2 downstream seeds = 10.
2. Regret(c) = EP0(selected by 2021 val all-window MAE) − min over the five
   strategies of test EP0, in mm. Oracle is the test-set argmin and is
   explicitly non-deployable.
3. References computed on the same cells: (a) uniform-random selection
   expected regret = mean test EP0 over strategies − min; (b) always-S0;
   (c) always-FM (S3fm25); (d) best ex-post fixed strategy (diagnostic
   only). Report means over the 10 cells and per-cell values.
4. Random-selection distribution: 200,000 Monte Carlo draws with fixed
   seed 20261210, choosing one of five strategies uniformly per cell.
   Report mean, SD, 5/50/95% quantiles of mean regret and of the count of
   cells with regret ≤ 2.5 mm; P(mean regret ≤ validation rule's) and
   P(N_cells≤2.5mm ≥ 9). These are conditional on the observed test EP0
   values and ignore their sampling uncertainty; they are not significance
   tests.
5. Failure-rate uncertainty: Clopper–Pearson 95% interval for 1 failure in
   10 cells. Gulf context: S0 EP0 downstream-seed spread and val margins.
6. No new selection criterion is evaluated. Validation EP-0 predictions are
   not present in the frozen artifact; the all-window criterion is the only
   pre-test rule audited. No rule may be tuned with test results.

## C. Statistical corrections (P4)

1. Recompute Holm adjustment across all 20 severity cells (4 arms × 5
   regions) from `perm_p_peak` (the p-source used by the stored
   `p_holm`), using the standard step-down cumulative-max rule; assert
   equality to stored values. Report significant counts per region group.
2. Approximate minimum detectable effect at Bonferroni α = 0.0025 and 80%
   power for each region from the observed unit-bootstrap CI width:
   SE ≈ (hi−lo)/(2×1.96), MDE ≈ (z_{1−α/2}+z_{0.8})×SE. This is a
   normal approximation to sign-flip effects, not a power calculation for
   the exact test; label accordingly.
3. Rank-association resolution: per-region n = 24 pairs, approximate
   SE(ρ)=1/√(n−3); report detectable |ρ| at 80% power, two-sided α=0.05
   and at Bonferroni α=0.05/60. Also report distinct fidelity inputs per
   region to expose pseudo-replication.
4. Cluster granularity: extract n_groups at 168 h and 336 h, survivor counts
   at 336 h, and the exact-test resolution floor 1/2^n_groups for Thames.
5. Cross-region overlap: report the full 10-pair calendar-adjacency table;
   no storm-identity interpretation.

## D. Variance ordering (P5 rival hypothesis)

Compute Spearman correlation between each region's `demeaned_train_std_m`
(from the retired 80% datum audit; explicitly not the frozen 2015–2020
split) and the four arm-level mean delta percentages at 0.25 (wave30,
2022–24). n = 5 regions; report per-arm ρ and the ordering table. This is a
descriptive rival-hypothesis check, not evidence that variance causes the
sign pattern.

## E. Integrity

The script writes only under `paper/review/wave35/`. It asserts the expected
artifact sizes/keys where practical and exits non-zero on mismatch. The
baseline SHA-256 list of pre-existing `data/results/*.json` is stored
alongside; a final diff proves no frozen artifact changed.
