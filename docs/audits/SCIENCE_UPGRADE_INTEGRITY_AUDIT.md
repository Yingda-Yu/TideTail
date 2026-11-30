# SCIENCE UPGRADE — INTEGRITY AUDIT (P0)

**Baseline**: `1df343af5ee2a27cb5092210c3a8afcfe0d0afb5` (Wave 3.2.1 final)
**Mandate**: Scientific Strengthening & AI for Science Submission Upgrade — P0 mandatory integrity audit.
**Status legend** for the impact matrix: `unaffected` / `affected` (results change under corrected protocol but historical artifact remains valid as labelled) / `invalid` (claim must be withdrawn or recomputed before reuse) / `unknown` (pending recomputation).

---

## P0.2 — P2 timestamp-index defect (COMPLETE)

**Finding (confirmed defect).** `wave28_gen_bench_revised_eval.py` built its
season strata with `build_strata(region, np.arange(n_test), test_t)`, i.e.
it looked up timestamps at each test window's **ordinal position in the
test array** instead of its **actual start row** in the merged region
timeline (`wi["test_start_indices"]`).

Verified facts (all five regions, `docs/audits/P2_TIMESTAMP_RECONCILIATION_SUMMARY.json`):

| Region | ordinal→actual offset | season-misassigned (selected windows) | notes |
|---|---|---|---|
| south_atlantic_charleston | +78,904 h (const) | 3/174 | |
| ny_bight | +78,904 h (const) | 1/174 | |
| us_gulf_coast | +78,904 h (const) | 2/174 | |
| southeast_australia | +78,904 h (const) | 1/171 | 1 same-storm extreme pair (ordinals 3621/3671, <168 h apart in actual time) both entered `all_extreme` via per-season declustering |
| thames_north_sea | +78,904 → +80,536 h (drifting) | **138/171 (81%)** | 9 gaps in test indices (missing data), 89 train gaps; drift reaches ~68 days by year end |

* The constant offset is 78,904 h = 9 years + 16 h (2015-01-01 →
  2024-01-01 16:00 UTC): month labels survive except within ~16 h of each
  month boundary (~2% of windows) — which is why the four contiguous
  regions show only 1–3 misassignments while Thames (gapped indices) is
  essentially randomised.
* **Separation semantics**: the constant offset cancels in *differences*,
  so elapsed-hour declustering was accidentally correct for contiguous
  regions; for Thames, ordinal-hour separation understates actual
  separation (gaps add time), so no false rejection occurred — but the
  recorded separations were wrong.
* **Background separation was never enforced**: `BACKGROUND_SEP_H = 72`
  was defined and advertised in the artifact metadata but `build_strata`
  used positional `linspace` spread only. 160 background/season were
  selected; with an enforced ≥72 h rule the achievable count is 53–65
  total per region. 4–21 original background windows lie within 168 h of
  an original extreme window in actual time.
* **Cross-season extreme deduplication was per-season only**; the
  SE-Aus same-storm pair is the concrete consequence. Corrected code
  declusters extremes across all seasons jointly.
* **Split verification**: `window_index_v1` test indices cover
  2024-01-01 → 2024-12-27 (72 h targets). The P2 stratified fidelity
  benchmark therefore used the **original 2024-only test protocol**, NOT
  the expanded 2022–2024 protocol. No silent relabelling found.
* **Replica fidelity**: a verbatim replica of the pre-P0.2 selection
  reproduces the committed `wave30_generator_fidelity.json` strata_sizes
  exactly for all five regions — the reconciliation is faithful.

**Fixes applied** (commit `0c80216`):

* `load_region` now returns `*_start_indices` and `timestamps_utc`;
  `build_strata` receives actual rows; `load_test_timestamps` validates
  index range.
* Extremes: q95 pool declustered **across all seasons** with actual
  elapsed hours.
* Background: time-binned selection with **enforced ≥72 h two-sided
  separation** over actual elapsed hours (count honestly reported).
* Regression tests (12): nonzero offsets, irregular indices, missing-data
  gaps, southern-hemisphere labels, year boundaries, same-storm windows,
  season-crossing events, call-site guard. Full suite 350→355 passed.

**Impact**: `wave28_gen_benchmark_revised.json` /
`wave30_generator_fidelity{,.csv}` strata = **affected** (Thames severely;
other regions' extreme strata essentially unchanged, background
composition changes under the enforced separation). Historical artifacts
remain on disk unmodified; P1.1 recomputes fidelity under the corrected
protocol before any reuse. Manuscript F8/F11 and fidelity claims = **affected** until P1.1.

---

## P0.3 — Fidelity metric implementation audit (COMPLETE)

Reviewed `eval_stratum` (wave28_gen_bench_revised_eval.py) and
`tidetail.quality.evaluate`. Verdicts on the ten mandated issues:

1. **Peak-duration flattening — CONFIRMED DEFECT, FIXED.** `_dur` counted
   contiguous excursions over `(windows × horizon)` flattened, merging
   excursions across window boundaries; the gen side used only the
   ensemble-mean trace. Now: excursions computed independently within
   each window (real) and per draw trajectory (gen); the ensemble-mean
   trace duration is kept as a separately labelled field
   (`peak_duration_ensemble_mean_ratio`). Regression-tested with a
   boundary-straddling excursion scenario (per-window 4 vs merged 8).
2. **Ensemble-mean vs individual trajectories — CONFIRMED AMBIGUITY,
   RESOLVED.** `mean_bias` and the old peak duration used ensemble means;
   `bench.evaluate` metrics pool all draws. Every stratum dict now
   records `draws_pooled: true` and the duration fields separate
   per-trajectory from ensemble-mean semantics.
3. **Draws are not independent events — CONFIRMED, DOCUMENTED.**
   Wasserstein/KS/duplicate metrics pool `draws × windows` rows as if
   independent. This is acceptable only as a *marginal distribution*
   comparison; **KS p-values are not valid independence-based inference
   under this pooling and a non-significant KS must never be read as
   evidence of equivalence.** Recorded in every stratum dict and in the
   manuscript wording (P0.6).
4. **Test-quantile vs train-threshold strata — DISTINGUISHED.** Strata
   assignment uses retrospective TEST-peak quantiles (q95/q90) — valid
   for retrospective stratification only; the excursion threshold in
   `eval_stratum` is likewise a test quantile. Train-derived operational
   thresholds are a separate concept (used by downstream event metrics,
   P0.4) and must not be conflated.
5. **q95/q99 denominators — audited, small-n instability documented.**
   `tail_exceedance_ratio` uses the real-sample quantile as threshold;
   zero-denominator → NaN (safe). For thin strata (e.g. `all_extreme`
   n=4–5) the ratio is extremely unstable; per-stratum `n_windows` is
   reported and NOT_EVALUATED guards n<2, but small-n ratios must be
   interpreted descriptively only.
6. **Peak timing alignment / pairing — audited.** `peak_timing_mae` is
   the absolute difference of mean peak positions across populations
   (not pairwise MAE; docstring corrected in `quality.py`). Real windows
   and generated draws are not paired; with pooled draws the gen side
   has 3× the samples. Distribution-level metric only.
7. **Exact/near-duplicate metrics — audited.** With pooled draws,
   duplicates measure generator stochasticity as much as memorisation;
   interpretation must be conditional on `draws_pooled`. The
   cosine-threshold near-duplicate definition is unchanged.
8. **`_has_full_metrics` — CONFIRMED DEFECT, FIXED.** It checked only
   `FULL_METRIC_KEYS[0]` (mean_bias); strata missing any other required
   field were treated as complete. Now validates every key; regression
   tested.
9. **Diffusion-TS target semantics — VERIFIED CONSISTENT.** Trained on
   total water, reconstructed to residual by subtracting the true
   astronomical tide for the evaluated window; all families are scored
   in residual space (`eval_stratum` receives residual gen vs
   `test_res_t`). Documented limitation stands: Diffusion-TS receives
   total-water conditioning and tide information the residual-space
   families do not.
10. **Status semantics — audited.** REJECTED = engineering-gate failure
    (scale ratio, exact duplicates) — not scientific invalidity;
    INCONCLUSIVE = one or more warnings — not "no difference";
    NOT_EVALUATED = <2 windows. No equivalence inference is licensed by
    any status (see item 3; regression test pins this).

**Impact**: committed fidelity artifacts = **affected** (peak-duration
and gate semantics change; strata already affected via P0.2). P1.1
recomputes before reuse.

## P0.4 — Event definition / endpoint audit (COMPLETE)

Full report: `docs/audits/EVENT_ENDPOINT_AUDIT.md`
(+ `data/results/event_endpoint_audit.json`,
`scripts/audit_event_endpoints.py`, 6 regression tests in
`tests/test_p04_event_endpoints.py`).

Key confirmations: 168 h full-support embargo in `build_expanded_splits`
matches claims; pot_units origin-in-cluster year-unique labelling drops
no cross-year units; `event_level_mae` groups per unit.

Confirmed limitations: q95 thresholds are retrospective per-calendar-year
(incl. test years), not train-derived; the 168 h declustering gap is a
raw-exceedance rule, distinct from the split embargo; 72 h event-window
targets contain the cluster peak in only 6–29% of units — EP-0 is an
EVENT-SPAN error, not peak forecasting. EP-0 retained as the historical
primary endpoint; EP-1 (pre-event), EP-2 (peak-oriented), EP-3
(all-window), EP-4 (lead-time), EP-5 (exceedance FAR, train-derived
threshold) are defined and frozen for P1.2. `event_level_mae` zero-unit
NaN guard added.

**Impact**: committed extreme-event claims = **affected (wording)**;
endpoints and errors are correctly computed, but manuscript language
must name the endpoint honestly (P0.6/SU-P0-06).

## P0.5 — Statistical robustness audit (COMPLETE)

Full report: `docs/audits/STATISTICAL_ROBUSTNESS_AUDIT.md`
(+ `data/results/p05_statistical_robustness.json`,
`scripts/audit_p05_statistical_robustness.py`, 7 regression tests in
`tests/test_p05_statistical_robustness.py`; seed 20261130; MC B = 1e6).

1. **Sign-flip exchangeability — CONFIRMED DEFECT (wording), FIXED.**
   `paired_event_stats` claimed subset sign flips are valid without
   independence; marginal symmetry is insufficient under same-storm
   correlation. Docstring corrected; per-unit p-values are retained but
   read conditional on the cluster-robust audit. Regression test
   demonstrates the per-unit flip test is liberal under a correlated
   true null while cluster-level flips are valid.
2. **Cluster-robust recomputation — counts at the pre-specified 168 h
   rule**: five-region 12/20, arch interaction 4/10 (incl. SE-Aus
   tail_aware, exact cluster p = 0.0007), physics secondary 0/24, tail
   calibration 10/12 (exploratory). Physics primary moves 3/20
   (per-unit) → **4/20** (168 h cluster; the extra `C1_conditioning_gru`
   survivor is granularity-sensitive — it collapses at 336 h — and is
   NOT promoted). Under the 336 h synoptic-persistence sensitivity
   grouping several claims weaken (8/20, 6/10, 0/20, 6/12) —
   thames_north_sea effects are the most fragile; all 2022–2024
   inference is retrospective and exploratory at every granularity
   (P0.6/SU-P0-06; corrected by P0-residual 1.2 — the 168 h count was
   NOT "numerically unchanged" for family C).
3. **Multiple-correction rules — no further double correction.** All
   seven surveyed families use correct rules (Wave 3.2.1 v3 rule
   retained in arch interaction; Holm in mechanism-light; raw p < alpha/n
   elsewhere).
4. **MC standard errors — VERIFIED.** mc_se = sqrt(p(1-p)/(B+1)); at
   p ~ 1e-4, B = 1e4 the SE is ~1e-4 (Wave 3.2.1 wording fix confirmed;
   regression-tested at the floor); at p ~ 1e-6, B = 1e6 the plug-in SE
   is ~1e-6 (corrected by P0-residual 1.2; the earlier "~3e-5 at the
   floor" statement was wrong). No zero p-values possible; zero-hit MC
   results record hits, resolution and an exact 95% upper bound.
5. **Mechanism-light — i.i.d.-event inference flagged; robustness run.**
   Regional heterogeneity is real: the cluster-block homogeneity null
   (resampled-total denominator, corrected by P0-residual 1.1) produced
   0 exceedances in 100,000 draws — a floor-limited p (resolution 1e-5,
   one-sided 95% upper bound ~3e-5), NOT a precisely estimated value.
   The committed chi-square magnitudes treat i.i.d. bootstrap SEs as
   known and are anti-conservative; no known-magnitude overstatement is
   claimed. Across-region independence of the null is assumed and is
   strained by shared-storm overlap among US coastal regions
   (cross_region_storm_overlap assessment in the audit JSON).
   Severity dependence is robust exactly where previously reported
   (Charleston / SE-Aus / Thames); ny_bight and us_gulf_coast nulls are
   confirmed.

**Impact**: committed headline counts = **unaffected for families A/B/C-
secondary/D at the 168 h rule**; family C primary = **affected**
(168 h count 4/20 with C1 granularity-sensitive, not promoted);
committed mechanism-light p-values = **affected** (anti-conservative
magnitudes, replaced by a floor-limited cluster-block statement);
manuscript wording = **affected** (SU-P0-06 + P0-residual 1.2).

## P0.6 — Manuscript wording reconciliation (COMPLETE)

Scope: every wording item deferred to SU-P0-06 by P0.2–P0.5, applied to
`paper/sections/*.tex`, `paper/main.tex`, `paper/submission/COVER_LETTER.md`,
`paper/CLAIMS_LEDGER.md`, `paper/sections/a-audit.tex`,
`docs/experiments/WAVE32_TAIL_CALIBRATION.md`. No numbers changed; no
committed result artifact overwritten.

1. **Sign-flip p-values labelled conditional (P0.5 S1).** §5
   (`subsec:families`) gains an *Inference robustness under storm
   clustering* paragraph: per-unit sign-flip null assumes joint
   exchangeability, violated by same-storm clustering; cluster-level
   re-analysis (168 h storm groups) reproduces A/B/C-secondary/D counts
   and moves physics-primary 3/20 → 4/20 (C1 granularity-sensitive, not
   promoted); all 2022–2024 inference retrospective/exploratory at every
   granularity (the pre-specified 168 h rule is the primary granularity,
   not untouched confirmatory inference), with 336 h as sensitivity
   (8/20; thames most fragile); the
   five-region table caption and cover letter carry the same conditional
   reading.
2. **Mechanism-light precision downgraded (P0.5 S2/S3; restated by
   P0-residual 1.2).** Nominal
   Cochran–Q p-magnitudes (1.4e-10…1.1e-15) replaced everywhere they were
   quoted as evidence (abstract, intro, discussion, conclusion) by a
   floor-limited cluster-block statement (0 exceedances in 1e5 null
   draws); the results section keeps the
   committed Q values but states explicitly that i.i.d.-event magnitudes
   are not reliable under storm clustering (no known-magnitude
   overstatement claim). Severity claim unchanged (robust exactly
   in the three reported regions).
3. **EP-0 endpoint named honestly (P0.4).** §5 gains a *Primary
   augmentation endpoint* paragraph: extreme-event MAE is event-conditioned
   forecast error over the exceedance span (per-unit averaging), the 72 h
   target contains the cluster peak in only 6–29% of event windows, so it
   is an event-span error, not peak forecasting; peak-magnitude/timing
   metrics are reported separately.
4. **Threshold provenance and the two 168 h rules (P0.4).** Census
   paragraph states the q95 cohort threshold is retrospective
   per-calendar-year (incl. test years), distinct from train-only tail
   metrics/oversampling thresholds; declustering gap and split embargo
   named as two distinct 168-hour rules.
5. **KS screen caveat (P0.3 item 3).** Gate description now states the
   KS comparison pools draws as if independent, so a non-significant KS
   is never evidence of equivalence and no gate status licenses an
   equivalence claim.
6. **P3 Thames fidelity-ranking wording corrected (P0.6 list item).**
   The calibrated arms were marginally LESS harmful than standard FM
   (+3.05/+3.13% vs +3.24/+3.25%, band +2.8–3.4%); the paper and
   WAVE32_TAIL_CALIBRATION.md now say fidelity ranking carried no utility
   information (previously "remained the most harmful", factually wrong),
   and "confirmed prospectively" became "confirmed under a
   validation-frozen retrospective design".
7. **Frozen vs pre-registered (P0.6 list item).** "pre-registered" →
   "pre-specified (frozen)" for the calendar protocol and the tail-
   calibration question; the programme was internally frozen, not
   externally registered.

**Impact**: manuscript wording = **affected → reconciled**; committed
result artifacts = **unaffected** (no numeric change); headline claims =
**unaffected** at the 168 h rule (P0.5). P0.6 completes the P0 wording
pass; no remaining known manuscript inconsistencies.

## P0 impact matrix (summary)

| Item | Status |
|---|---|
| P2 stratified fidelity strata (Thames background/season composition) | affected — P1.1 recomputes before reuse |
| Fidelity metric semantics (peak duration, `_has_full_metrics`, KS) | affected — P1.1 recomputes before reuse |
| EP-0 event endpoint values | unaffected (numbers correct); wording affected → reconciled |
| Headline counts 12/20, 4/10, 4/20 (C1 not promoted), 0/24, 10/12 | unaffected for A/B/C-sec/D at 168 h rule; C primary affected (granularity) |
| Mechanism-light p-magnitudes | affected → floor-limited cluster-block statement (P0-residual 1.1/1.2) |
| EP-1…EP-5 additional endpoints | unknown — not yet computed (P1.2); EP-1 split into EP-1A/EP-1B, NOT_EVALUATED rule (P0-residual 1.3) |
| Manuscript wording | affected → reconciled (P0.6) |
