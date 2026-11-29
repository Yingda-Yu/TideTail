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
