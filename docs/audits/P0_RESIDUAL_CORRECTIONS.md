# P0 RESIDUAL CORRECTIONS — Owner acceptance round (2026-11-30)

Baseline for this round: `6ff356e` (P0.1–P0.6 complete). Scope: the four
targeted corrections mandated at P0 acceptance (1.1–1.4). The P0 audit was
NOT restarted; no model training was rerun; sign-flip p-values are
untouched and remain traceable.

## 1.1 Cluster-bootstrap denominator — CONFIRMED DEFECT, FIXED

Both `cluster_bootstrap_ci()` and the heterogeneity `cluster_block_boot()`
in `scripts/audit_p05_statistical_robustness.py` divided resampled
weighted sums by the ORIGINAL total event count. For a unit-weighted mean
under resampling of unequal-sized clusters this is wrong: a replicate
drawing only a large group returned `n_large*c/total_original` instead of
the group mean.

Fix: both now use `cluster_boot_stats(delta, groups, b, rng)`, which
divides by the RESAMPLED total `sizes[idx].sum(axis=1)` and validates
input (ValueError on empty groups / non-finite deltas).

Regression tests (6 new; `tests/test_p05_statistical_robustness.py`,
13 total):

* constant per-unit effect, unequal sizes → every replicate equals the
  constant; CI endpoints equal the constant;
* resampled-denominator property on an extreme 1-vs-50 size asymmetry:
  all replicates in the convex hull of group means, hull endpoints
  reached, interior replicates exactly at the weighted mean;
* equal-sized clusters reduce to the plain mean of resampled group means
  (previous behaviour retained in this special case);
* exact agreement with explicit resampling of complete event groups
  (concatenating all events of the drawn groups);
* empty and non-finite inputs rejected with ValueError;
* MC zero-hit report: resolution + one-sided 95% upper bound.

Regenerated (script `--part ci` + `--part mechanism`; no MC rerun):

* 172 `ci95_cluster_boot` intervals in
  `data/results/p05_statistical_robustness.json` (versioned v2:
  `p05_statistical_robustness_v2_ci_denominator`);
* regional heterogeneity block (B_boot = 20,000; null B_null = 100,000).

Sign-flip p-values and headline counts are bit-identical to v1.

## 1.2 Statistical interpretation — CORRECTED

1. **Physics-primary counts.** Reported as they actually are: unit flip
   3/20, cluster 168 h **4/20**, cluster 336 h **0/20**. The 168 h count
   is no longer described as "numerically unchanged": the additional
   survivor (`C1_conditioning_gru`, exact p = 0.00244 vs α = 0.0025) is
   sensitive to clustering granularity (collapses at 336 h) and is NOT
   promoted as a robust scientific finding. Updated in
   STATISTICAL_ROBUSTNESS_AUDIT.md §5/§7, integrity audit P0.5/P0.6,
   paper §5 robustness paragraph, CLAIMS_LEDGER E40 (+ new E41).
2. **MC SE magnitude.** At p ≈ 1e-6 and B = 1e6 the plug-in SE is
   ~1e-6 (the earlier "~3e-5 at the floor" statement was wrong; SE =
   sqrt(p(1-p)/(B+1)) never exceeds ~sqrt(p/(B+1)) at the floor).
3. **Zero-exceedance simulations.** Every MC p now records `hits`,
   `resolution` = 1/(B+1) and, for zero hits, an exact one-sided 95%
   upper bound `1 - 0.05^(1/B)` (`mc_report()`; family entries enriched
   from stored hits/b without recomputation).
4. **Regional heterogeneity.** Corrected denominator (1.1); B_null raised
   2,000 → 100,000. Result: homogeneity rejected for all four arms with
   **0 exceedances in 100,000 draws** — reported as a FLOOR-LIMITED p
   (resolution 1e-5; one-sided 95% upper bound ~3e-5), explicitly
   distinguished from a precisely estimated p-value. The claim that the
   committed chi-square p-values "overstated the true p by ~10–12 orders
   of magnitude" is WITHDRAWN: the i.i.d.-event magnitudes are
   anti-conservative under storm clustering and are simply not quotable
   as magnitudes. The independence assumption between regional
   resampling distributions is stated explicitly, and event provenance
   is assessed: POT exceedance windows of distinct regions overlap or
   fall within 48 h for large fractions of clusters (US coastal triad:
   Charleston–NY 94, NY–Gulf 73, Charleston–Gulf 60 cluster pairs;
   full table in the audit JSON `cross_region_storm_overlap`) — shared
   synoptic storms strain the across-region independence assumption, so
   the rejection is robust to within-region clustering while an extra
   across-region dependence is not modelled.
5. **Retrospective status.** All 2022–2024 evaluation is retrospective
   and exploratory at every granularity, including the 168 h clustering
   rule; the paper no longer uses "confirmatory scope" language for the
   168 h rule (§5 now: "the pre-specified granularity, not untouched
   confirmatory inference").

## 1.3 Endpoint definitions — CORRECTED

(`docs/audits/EVENT_ENDPOINT_AUDIT.md` §4/§4b; EP-0 retained unchanged.)

* EP-1 split: **EP-1A** origin strictly before event onset, additionally
  requiring the 72 h horizon to intersect the exceedance span (otherwise
  the window pre-dates the event); fixed pre-onset lead-time evaluation
  defined as separate EP-1A-LT bins (6/12/24/48/72 h), not mixed in.
  **EP-1B** origin before the event peak, with declared lead-time bins
  relative to the peak.
* Eligible windows, lead-time bins and event coverage (per-unit window
  counts, fraction of units with ≥1 eligible window, exclusions) are
  defined and must be reported BEFORE evaluation (P1.2).
* EP-2/EP-3/EP-4/EP-5 retained. EP-5 exceedance is now explicitly
  POSITIVE storm-surge residual exceedance (direction-aware), distinct
  from absolute-|residual| magnitude diagnostics.
* **Zero-eligible-units rule**: `event_level_mae` (w28) returns
  `status: NOT_EVALUATED` with `extreme_unit_mae: None` — never MAE =
  0.0. Regression-tested (`tests/test_p04_event_endpoints.py`).
* **Downstream consumer audit**: all consumers (wave28_expanded_eval,
  wave32_tail_calibration, wave28_gen_benchmark, wave29_physics_resume)
  do direct arithmetic on `extreme_unit_mae`, so a null MAE fails loudly
  (TypeError) instead of becoming an artificial zero; `.get()` fallbacks
  do not trigger on None; `paired_event_stats` on empty per-unit arrays
  returns `valid: False` and cannot enter a significance test. The
  historical `wave27_physics_fm` copy produces NaN + warning (visible,
  not zero) and is retained unchanged for artifact reproducibility.

## 1.4 Residual unsupported wording — REMOVED

* Abstract: "whose global distributional fidelity is neither necessary
  nor sufficient for extreme-event utility" → "The evaluated fidelity
  metrics did not reliably establish whether augmentation would improve
  downstream forecasting."
* Conclusion: same phrase removed with the same scoped replacement.
* Discussion §"Why some regions benefit": "Generation quality is neither
  necessary nor sufficient for forecasting utility" → scoped empirical
  statement over the evaluated metrics.
* Results §6.11 (P3 Thames): "fidelity ordering carried no utility
  information" softened to "validation-fidelity ranking did not predict
  the downstream ordering in this bounded arm set" (margins within seed
  noise; no general claim).
* Census paragraph: the split embargo is clarified as a disjointness
  constraint on window full supports — it does NOT require an additional
  168 h raw-time gap between events/windows inside a partition.

## Verification

* Tests: 368 + 6 new (p05) + 1 new/updated (p04) = 375 passed (see
  commit message for the exact count); ruff clean.
* PDF recompiled; wording spot-checked in rendered pages.
* No committed Wave-3.x result artifact modified; only the P0.5 audit
  JSON was regenerated (versioned v2 alongside the frozen baseline).

## Verdict

P0 residuals cleared. P1 activated per mandate (P1.0 provenance →
P1.1 corrected fidelity → P1.2 endpoints → P1.3 fidelity–utility).
