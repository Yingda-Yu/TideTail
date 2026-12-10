# R1 — Statistical Methodology Review (Wave 3.4)

**Reviewer:** R1 (statistical methodology)
**Manuscript:** Five-region evaluation of generative data augmentation for 96h→72h non-tidal coastal water-level residual forecasting
**Branch:** `trae/global-data-generative-research-20261031`, HEAD `d1948f1`
**Date:** 2026-12-09
**Scope:** Statistical validity of the inference chain: event-unit definition and independence, cross-region dependence, multiplicity control, CIs and effect sizes, power, INCONCLUSIVE/equivalence semantics, validation/test isolation, matched-pair design, seed-robustness scope, oracle-regret interpretation.

---

## 1. Scope and method

I read the manuscript (`paper/main.tex`, `paper/sections/3-protocol.tex`, `4-method.tex`, `5-fidelity.tex`, `6-regional-effects.tex`, `7-matched-controls.tex`, `8-selection-seed.tex`, `9-discussion.tex`, `paper/supplementary.tex`), the inference code (`scripts/wave28_physics_fm.py`, `scripts/wave30_five_region_aggregate.py`, `scripts/audit_p05_statistical_robustness.py`, `scripts/wave30_mechanism_light.py`, `scripts/make_multiyear_cohort.py`, `scripts/wave28_expanded_eval.py`, `scripts/p2_utility_selection.py`, `scripts/p1_fidelity_utility_matrix.py`, `scripts/p1_storm_group_sensitivity.py`, `scripts/verify_manuscript_numbers.py`), and the result artifacts (`data/results/wave30_expanded_five_region.json`, `p05_statistical_robustness.json`, `wave30_architecture_interaction.json`, `wave30_mechanism_light.json`, `wave27_event_set_audit.json`, `p3_storm_group_sensitivity.json`, `p3_seed_robustness_25pct_corrected.json`, `p2_utility_selection.json`, `p1_fidelity_utility_matrix.json`, `power_audit_all_splits.json`, `p5_4_target_datum_audit.json`). I re-ran `scripts/verify_manuscript_numbers.py` (116 checks, ALL PASS, exit 0) and independently recomputed Holm adjustments and survivor counts from the raw JSONs. All numbers quoted below were read from the artifacts, not from the manuscript.

---

## 2. Per-item findings

### Item 1 — Independence definition of the 180 regional event units

**Implementation.** Event units are POT clusters: per-calendar-year q95 threshold on that year's own residuals with a 168 h declustering gap (`scripts/make_multiyear_cohort.py`, lines ~105–141, cited as "Coles (2001) POT ... with 168h gap declustering"). Windows are assigned to units by forecast-origin-inside-exceedance-span; per-unit MAE is averaged over windows first (`scripts/wave28_physics_fm.py:501–531`), which absorbs within-unit autocorrelation by construction. The 2022–24 test sets contain 40/51/37/20/32 units per region = 180 (`wave30_expanded_five_region.json` `regions.*.A0.*.n_extreme_units`), matching `paper/sections/3-protocol.tex:162–182` (Table `tab:census`) and the raw census (2022–24 union 190, window-eligible 180; `wave27_event_set_audit.json` `periods.2022-2024`).

**Assessment.** Within-unit correlation is handled correctly (unit-level aggregation). Between-unit independence within a region rests on the 168 h gap convention. It is asserted with a literature anchor (Coles 2001) and labelled "a retrospective evaluation definition, not a train-derived operational threshold" (`3-protocol.tex:122–125`), but it is **not statistically justified from the data** (no residual-ACF decay analysis, no storm-duration statistics). Critically, the manuscript's own sensitivity audit shows that at the pre-specified 168 h storm-grouping granularity almost nothing is actually merged: in `p05_statistical_robustness.json` `A_five_region`, `cluster_flip_gap168h.n_groups == n_units` for Charleston (40/40), NY Bight (51/51), Gulf (37/37), SE Australia (20/20), and only Thames merges 2 units (32→30). Real merging appears only at the post-hoc 336 h granularity (groups 20/19/16/17/7; NY Bight max group size 17). So the exchangeability of the 180-unit delta vectors under same-storm clustering is only tested at a granularity chosen after the fact, and at that granularity the exact sign-flip test in Thames (7 groups) has resolution 1/128 ≈ 0.0078, which **cannot reach the Bonferroni threshold 0.0025 at all** (see Item 3). The manuscript discloses this in `supplementary.tex:674–682` ("at the coarser 336 h sensitivity grouping the Thames effects weaken (8/20)") and in `8-selection-seed.tex:90–106`, and flags "per-unit p-values are conditional on the storm-group clustering audit" (`6-regional-effects.tex:186–191`). Honest, but the structural impossibility of cluster-level significance in Thames deserves statement in the main text.

**Verdict: acceptable with disclosure; the 168 h convention is conventional, not validated (Issue #1, #12).**

### Item 2 — Cross-region storm correlation and the pooled 20-contrast family

**Implementation.** The 20 contrasts are within-region paired tests; regions enter as strata. `p05_statistical_robustness.json` (field `signflip_issue`) explicitly states: "Bonferroni family-wise correction itself does not require independence and is unaffected" — this is correct; Bonferroni controls FWER under arbitrary dependence. The remaining cross-region exposure is (a) the heterogeneity Q-test bootstrap null, which assumes independent regional resampling (`audit_p05_statistical_robustness.py:571–573`, `independence_assumption` field), and (b) interpretation of the five regions as semi-independent replicates.

**Provenance metric.** The shared-storm assessment (`audit_p05_statistical_robustness.py:583–607`) counts pairs of POT clusters from two regions whose spans are within 48 h of each other — a **calendar-adjacency** proxy, not storm-identity matching. The counts are `charleston|ny=94, charleston|gulf=60, ny|gulf=73`, but also `charleston|thames=111, ny|thames=148, gulf|thames=95, charleston|sea_australia=51` — i.e., the largest "overlaps" are with Thames, which no meteorologist would read as shared storm systems. The manuscript sentence "Event provenance shows substantial cross-region storm overlap among the US coastal regions" (`6-regional-effects.tex:180–181`) is therefore **not supported by the cited metric as computed**; the metric shows universal time-adjacency, and the US-coastal framing is a selective reading. The artifact's own note is more careful ("Q p-values are then anti-conservative").

**Verdict: FWER control is valid; the heterogeneity null's independence assumption is acknowledged but the overlap evidence is misdescribed (Issue #3).**

### Item 3 — Multiplicity: Bonferroni over 20 contrasts

**Implementation.** `scripts/wave30_five_region_aggregate.py:47–52,184–189`: family = 5 regions × 2 variants × 2 architectures = 20, `BONF_ALPHA = 0.05/20 = 0.0025`; `bonferroni_p = min(1, p×20)`, survivor = `signflip_p < 0.0025`. The manuscript states α = 0.0025 (`6-regional-effects.tex:17–18`, Table 3 footnote, `4-method.tex:126–127`) — consistent. (Note: α/n = 0.005 appears only for the 10 architecture-interaction contrasts, `wave30_architecture_interaction.json` `bonferroni_alpha: 0.005`; also correct.)

**Family definition.** Correct and pre-specified per the script docstring (WAVE30_TASK_QUEUE). The four contrasts within a region share the same A0 per-unit arrays and the same units, so they are positively dependent; Bonferroni remains valid. Holm would be uniformly more powerful at the same FWER; BH would answer a different (FDR) question. No correction is applied across the five declared families — they are kept separate and declared (`4-method.tex:125–131`), which I accept as defensible, though the total programme-wide testing effort is large and only family-level control is claimed.

**Directional claims.** From the artifact: 12 survivors; of these, 6 have `mean_delta_pct < 0` (improve: Gulf TCN ×2 at −1.29%/−1.11%, SE Australia ×4 at −1.36% to −3.02%) and 6 have `mean_delta_pct > 0` (harm: Charleston TCN ×2 at +1.55%/+1.56%, Thames ×4 at +3.44% to +4.31%). The "6 improve / 6 harm" claim is **directionally sound** and matches the manuscript exactly.

**Cluster-level fragility.** At the 336 h cluster flip (`p05`), only 8/20 survive (Charleston TCN ×2 at p ≈ 7e-5, Gulf TCN ×2 at 1.2e-4–3.4e-4, SE Australia ×4 at 4.1e-4–1.1e-3); the four Thames cells move to p = 0.0156–0.0469 (exact, 7 groups). The SI discloses "8/20"; the abstract and §6 lead with 12/20 without an in-situ pointer that the only clustering that actually merges units erases Thames' individual significance (sign preserved; the separate seed-robustness study supports the harm direction).

**Sign-flip mechanics.** Correct implementation: unit-level flips, exact enumeration for n ≤ 16, Monte Carlo otherwise with the add-one estimator ((b+1)/(B+1), floor 1e-4 at B=10⁴ — `wave28_physics_fm.py:534–599`). The docstring honestly documents the joint-symmetry requirement and the earlier incorrect claim. Reported "p = 0.0001" values are resolution-limited (the 10⁶-draw re-audit in `p05` gives p down to <1e-5); quoting the 10⁴ floor in the main table is conservative but worth a footnote.

**Verdict: family correctly defined and pre-specified; direction claims verified; significance emphasis is fragile under the only informative clustering (Issues #1, #8).**

### Item 4 — CIs and effect sizes (unit vs cluster)

**Generation.** `ci95` in `wave30_expanded_five_region.json` is in metres and comes from `paired_event_stats()` (`wave28_physics_fm.py:590–592`): a **plain unit-level percentile bootstrap** (resample units i.i.d., 10⁴ draws, percentile 2.5/97.5) of the seed-averaged paired per-unit delta. It is *not* a cluster bootstrap. Cluster-block CIs (resampling whole storm groups with a resampled-total denominator, `audit_p05_statistical_robustness.py:256–293`) exist only in `p05` (field `ci95_cluster_boot`) and in `p3_storm_group_sensitivity.json` / `p3_seed_robustness_25pct_corrected.json`.

**Consistency across panels.** Fig 4a (forest) plots the unit-level CIs from `wave30` (verified in `scripts/make_wave33_figures.py:336–342`); caption says "95% CIs" without naming the type — acceptable but imprecise. Fig 4b plots `ci95_cluster_168h` / `ci95_cluster_336h` from `p3_storm_group_sensitivity.json`; at 168 h the groups equal the units, so the "168 h cluster CI" is numerically the unit bootstrap — §8:90–106 and the SI Fig S9 caption disclose the degeneracy, but the Fig 4b caption ("storm-group cluster-block CIs") does not. Fig 7c's thick "storm-group cluster-block CIs" (`ep0_ci95_storm_group_boot`) are computed at the **48 h** gap (`p3_seed_robustness_25pct_corrected.json` `storm_group_rule.gap_hours: 48.0`), which merges **no** units — the artifact `p3_storm_group_sensitivity.json` reconciliation field says this in so many words ("the 48 h 'storm-group' CI is a re-run of the per-unit bootstrap and is NOT independent clustering evidence; manuscript wording corrected accordingly"), §8 discloses it, but the Fig 7 caption in `6-regional-effects.tex:154–160` still presents the thick lines as storm-group CIs without the caveat. `4-method.tex:120–124` ("storm-group cluster-block CIs wherever same-storm clustering is plausible") overstates what the primary analysis contains. Percentile bootstrap CIs at n = 20 (SE Australia) have known undercoverage; BCa or cluster-aware intervals would be preferable.

**Effect-size consistency.** `mean_delta_pct` and the metre-scale CI are mutually consistent (spot-check: Charleston std/TCN mean_delta_m = 0.0018063 m / A0 0.1167 m = 1.548 % = `mean_delta_pct` ✓).

**Verdict: unit-level CIs correctly generated and labelled in Methods; figure-level labelling of "cluster" CIs is inconsistent with the artifacts at both 48 h and 168 h (Issues #1, #7, #12).**

### Item 5 — Sample size and power for extreme events

**Counts.** 180 test units total; the 2024-only cohorts used by the matched/seed studies are 53 units (13/15/11/6/8, `7-matched-controls.tex:84–86`, verified against `p2_utility_selection.json` n_units) and 59 window-eligible 2024 units in the SI census (`supplementary.tex:654–656`; 2024 union 60 minus one horizon-truncated unit — verified: sum of `wave27_event_set_audit.json periods.2024` unions = 60).

**Power.** The manuscript contains **no power analysis** (grep for "power" across all `.tex`: zero hits). The only power artifact, `power_audit_all_splits.json` (`expanded_3yr_test`), is computed at **α = 0.05** with σ ∈ {10 %, 15 %, 20 %} per-unit-delta assumptions and a heuristic verdict "POWERED (≥12)"; it is never cited. At the actually-used Bonferroni threshold 0.0025 (≈2.81σ two-sided), the tabulated powers overstate what is achievable; more importantly the audit's σ grid (10–20 %) is far above the observed per-unit delta dispersion implied by the CIs (e.g., Charleston std/TCN: bootstrap SE ≈ 0.32 mm on 40 units ⇒ per-unit SD ≈ 2.0 mm ≈ 1.7 % of A0), so neither the pessimistic tabulation nor the "POWERED" verdicts inform the corrected-level power of the reported 1–3 % effects. For sign-flip tests power comes from sign consistency rather than effect magnitude, which is precisely the assumption storm clustering attacks (Item 1).

**INCONCLUSIVE handling.** This is done well: fidelity event-level strata are `INCONCLUSIVE_SMALL_N` by rule (n_events < 10, `5-fidelity.tex:36–40`); "not evaluated" strata are hatched in Fig 3 with an explicit NOT_EVALUATED status and null MAE that "fails loudly" (`wave28_physics_fm.py:505–525`); selection regrets are labelled descriptive without CIs (`8-selection-seed.tex:28–30`); the 27/60 inconclusive verdicts of the fidelity–utility map are reported as such (`7-matched-controls.tex:35–40`). What is missing is a minimum-detectable-effect statement for the 20 primary contrasts and for the 60 rank associations (per-region Spearman on 24 pairs has SE(ρ) ≈ 0.22 ⇒ nominal detection limit |ρ| ≈ 0.43; none of the six "sign-consistent" associations has |ρ| > 0.18, so the panel cannot have found anything — the negative conclusion is partly absence-of-evidence at known low power, which the discussion concedes: "This is not proof that fidelity and utility are independent", `9-discussion.tex:58–59`).

**Verdict: honest INCONCLUSIVE taxonomy; formal power at the corrected α is absent (Issue #4).**

### Item 6 — INCONCLUSIVE vs equivalence

Grep for "equivalence"/"indistinguishab" across all `.tex`: 4 hits, **all negations** — `5-fidelity.tex:42` ("never evidence of equivalence"), `9-discussion.tex:51` ("non-rejection is not evidence of distributional equivalence"), `1-introduction.tex:68`, `supplementary.tex:292`. The fidelity section repeatedly separates numerical compatibility (67/70) from distributional acceptance ("no extreme pool of any residual-native family attains ACCEPTED"). No non-rejection is interpreted as equivalence anywhere.

**Verdict: pass.**

### Item 7 — Validation/test isolation

**Split.** Frozen calendar split 2015–2020 train / 2021 val / 2022–24 test with event-group disjointness and a 168 h full-support embargo at both boundaries (`3-protocol.tex:101–118`); window counts and embargo internals documented in SI S8 (52,441/8,593/26,137; Thames 35,832/7,693/19,863 — matches `wave30` `window_counts`).

**Selection vs reporting.** Selection minimises 2021 validation all-window MAE, written before test inspection (`p2_utility_selection.json` `selection_rule`; `p2_utility_selection.py:164–167,253–259`). The divergence between the selection criterion (all-window) and the headline endpoint (EP-0 event-span) is declared, with the oracle regret quantifying its cost (`8-selection-seed.tex:14–19`, SI:622–643). Verified selection outcomes against the artifact: Thames ds42 → S1u25 (val 0.17845), Thames ds99 → S0, SEA ds42 → S1e25, SEA ds99 → S0, all others S3fm25 (FM in 6/10) — matches §8.

**Leakage.** In the matched chain, synthetic targets are generated by conditioning the frozen FM generator **on training histories only** (`p2_utility_selection.py:126–138`, `generate_synth_chunked(region, tr_h, ...)`), augmentation appends to the training set only (`strategy_train_set`, lines 85–123), normalization is per-window row-wise (no fitted scaler crossing splits, `wave28_physics_fm.py:477–483`). The Gulf ds42 failure (val 0.0927 best of five; test 0.1515 vs S0 0.1345; regret +0.0170 m) is consistent with clean selection: validation genuinely preferred a strategy that failed on test. The residual leakage exposure is the disclosed one: the 2022–24 period "partially informed earlier exploratory waves (split design, threshold conventions)" (`3-protocol.tex:115–118`, `retest_disclosure` field in `wave30`), i.e., a retrospective, not confirmatory, test — repeated in abstract and discussion.

**Verdict: pass; no leakage found in the audited chain; retrospective status properly disclosed.**

### Item 8 — Matched-control validity (120 pairs, 60 rank associations)

**Matching.** "Matched" means provenance-chain matching (generator seed × augmentation ratio × architecture × downstream seed → the downstream predictions that checkpoint actually produced), not covariate matching. That is a sensible design for the chain-attribution question, verified in `p1_fidelity_utility_matrix.json` (`regions.*.pairs`, 24 per region, 120 total; `matched_chain` field).

**Statistical concerns.** (a) Fidelity scores are properties of the generator checkpoint and are **repeated across pairs** that differ only in ratio/architecture/downstream seed; within a region the 24 pairs carry far fewer than 24 distinct fidelity values, so the Spearman rank associations over-count information (pseudo-replication). (b) The cross-region verdicts (27 SIGN_INCONSISTENT / 27 INCONCLUSIVE_SMALL_N / 6 SIGN_CONSISTENT, verified exactly) are sign counts over five per-region ρ's of n = 24 each — SE(ρ) ≈ 0.22 per region, and the "INCONCLUSIVE_SMALL_N" bucket is actually driven by degenerate fidelity values (e.g., `q95_exceedance_ratio = 0.0` for all pairs in a stratum ⇒ ρ undefined), not only by small n. (c) The pairing shares 13 (Charleston) to 6 (SEA) underlying test units per region, with overlapping windows. The manuscript pre-empts misuse with an explicit interpretation contract (`interpretation_contract` field: "no significance claim is made"; "a sign-consistent association does NOT establish...") and `7-matched-controls.tex:27–29` ("descriptive map, not an inferential family"). Given that, the design supports only the weak negative claim it makes — but the headline "the evaluated metrics do not provide a consistent ranking" (abstract) is a low-power absence-of-evidence result and should be framed as such (Issue #5).

**Verdict: pairing scheme valid for chain attribution; inferential content limited by construction; pseudo-replication and power limits should be stated (Issue #5).**

### Item 9 — Seed-robustness scope

Verified against `p3_seed_robustness_25pct_corrected.json` and `p3_storm_group_sensitivity.json`: 4 generator seeds {42,2,3,5} × 2 downstream seeds, Charleston 13 eligible 2024 units (storm groups 13/13/9 at 48/168/336 h) and Thames 8 units (8/8/5); direction-consistent 8/8 cells in both regions (`direction_consistency.all_same_sign: true`); new-cell deltas −0.0063…−0.0228 m (Charleston) and +0.0064…+0.0113 m (Thames) — all matching §8. CI-exclusion counts verified: Charleston 5/6 unit-CI excluding zero (GS5/ds42 crosses: CI [−0.0170, +0.0012]), 4/6 at 336 h; Thames 5/6 (GS3/ds42 crosses), 5/6 at 336 h. Scope is properly bounded three times: §8 "Scope" paragraph (one generator family, standard FM, two regions, 25 % budget, 2024 test year; SEA benefit and tail-aware arm untested across seeds), the abstract ("Corrected seed-robustness evidence is limited to Charleston and Thames/North Sea"), and `9-discussion.tex:93–100`. The variance decomposition (Charleston Var_down = 1.84e-5 vs Var_gen = 8.78e-6; Thames Var_gen = 4.04e-7 vs Var_down = 3.76e-9) matches the artifact but is estimated from 3 generator-seed means and 2 downstream-seed means (1–2 df) — ratios are extremely unstable (Issue #9). The earlier 100 %-budget result is explicitly withdrawn (§8:68–77, SI S6) — exemplary.

**Verdict: no over-generalization; minor df caveat (Issue #9).**

### Item 10 — Oracle comparison interpretation

**Definition.** Regret = EP-0(test, validation-selected) − min over the five strategies of EP-0(test, ·) (`p2_utility_selection.json` `oracle_regret`). Verified: 6 cells regret exactly 0; SEA ds99 = 0.0024254 m; Thames ds99 = 0.0012481 m; SEA ds42 = 0.0000970 m; Gulf ds42 = 0.0169651 m. So "9/10 within 2.4 mm" is a **rounding overstatement** (0.0024254 m = 2.43 mm > 2.4 mm; the verify script's own check uses `r <= 0.0025` with the label "9/10 regrets <= 0.0024 m (rounded)" — the check does not test the manuscript's stated bound; Issue #6). The "~17 mm" Gulf failure is exact (+0.01697 m).

**Fairness.** The test-set oracle is a min over 5 noisy EP-0 estimates on 6–15 units — in-sample optimistic by winner's-curse, so regret is inflated in expectation even for a random selection rule. Conversely, in most cells the five strategies are nearly tied (SEA ds42: 0.0566 vs 0.0567), so near-zero regret can occur without any selection skill. No null benchmark (e.g., expected regret under random selection among 5 strategies) is provided. The manuscript hedges correctly ("descriptive diagnostics without uncertainty intervals — at 6–15 units per cell a single event moves a regret materially", §8:28–30; "used only as a retrospective regret diagnostic", §9:89–91), yet also claims the selection result is "a stronger, more transferable statement than any fidelity ranking" (§8:61–63) — a comparative strength claim without a formal benchmark (Issue #10).

**Verdict: diagnostics honest and clearly labelled; "9/10" rounding and the strength claim need correction/softening (Issues #6, #10).**

### `scripts/verify_manuscript_numbers.py` (families A/B/C/D/E + FM-gate/SB/E-sens/Datum/Census/M)

Re-run: **116 checks, all pass**. Assessment of whether the pinned checks test what the paper claims:

- **A** (primary family): tests exactly the headline claims — 20 valid, 12 survivors, survivor architecture split (8 TCN + 4 GRU), per-region unit counts, survivor directions, regional survivor counts. Good.
- **B / FM-gate**: gate statuses (extreme 7 INCONCLUSIVE / 3 REJECTED, moderate never REJECTED, background 9/1), checkpoint compatibility 67/3 with the exact NaN cells, "never ACCEPTED" at event level. Good — these pin the §5 claims.
- **C** (matched matrix): counts 60/27/27/6 and 24-per-region pairs. Pins §7 but cannot pin the *content* of the rank associations.
- **D** (matched budget + selection): recomputes Table 4 cell-by-cell against `p2_utility_selection.json` (10×5 cells), budget extras recorded, FM-selected 6/10, regrets, Gulf failure identity, best/worst categorical claims, selection diversification. Strong. Weakness: the regret check `sum(r <= 0.0025 for r in regrets) == 9` uses a looser bound than the manuscript's "within 0.0024 m" (Issue #6).
- **E / E-sens** (seed robustness): deltas within stated ranges, 6 new cells, 5/6 unit-CI exclusions, 8/8 sign consistency, group counts 13/13/9 and 8/8/5, 48 h merges nothing, 8/8 same sign at 336 h. Good.
- **M** (manuscript text): grep-style checks that corrected wording is present and withdrawn claims are absent. Good practice.
- **Not covered by any family:** the severity Spearman Holm counts (see Issue #2 — the one place where my recomputation disagrees with the manuscript), the heterogeneity "zero exceedances" claim, the cross-region overlap narrative, and any cluster-granularity statement about the 20-contrast family.

---

## 3. Spot-check table (manuscript vs artifact)

| # | Manuscript claim (location) | Artifact value | Status |
|---|---|---|---|
| 1 | Charleston std/TCN +1.55 %, p = 0.0001, survivor (§6 Table 3) | `wave30`: mean_delta_pct 1.548, signflip_p 9.999e-5, survives true | ✓ |
| 2 | SE Australia std/TCN −3.02 %, p ≤ 0.0005 (§6) | −3.023, p 4.00e-4, CI [−3.56, −1.22] mm | ✓ |
| 3 | Thames std/GRU +4.31 %, p = 0.0001 (§6) | +4.305, p 9.999e-5, CI [7.05, 13.70] mm | ✓ |
| 4 | Gulf std/TCN −1.29 % (§6) | −1.286, CI [−2.87, −1.03] mm | ✓ |
| 5 | NY TCN −0.71 % at p = 0.0095 below threshold (§6) | −0.706, p 0.009499, bonf 0.190 | ✓ |
| 6 | A0 EP-0 MAE 0.117/0.139/0.150/0.074/0.239 m (Table 3) | 0.1171/0.1389/0.1497/0.0741/0.2389 | ✓ |
| 7 | 12 of 20 survive, 6 improve / 6 harm (abstract, §6) | summary.n_survive_bonferroni 12; 6 negative, 6 positive among survivors | ✓ |
| 8 | Test units 51/37/40/20/32 = 180 (Table census) | wave30 n_units per region; sum 180 | ✓ |
| 9 | Census union 679 = 634 + 73 − 28; 2024 union 60 (§3, SI) | wave27 periods: 2015–24 sum 679; 2024 sum 60 | ✓ |
| 10 | Interaction Gulf std −2.09 mm p_bonf 0.001; Thames −2.41 mm p 0.18; 8/10 negative (§6) | −2.09/−2.41 mm, p 1e-4/0.1794; negative 8/10 | ✓ |
| 11 | Selection: FM 6/10; Thames ds42→S1u25, SEA ds42→S1e25 (§8, Table 4) | p2 selection fields identical | ✓ |
| 12 | Gulf ds42 regret +0.0170 m, val 0.0927, test 0.1515 vs 0.1345 (§8) | 0.0169651; 0.09269; 0.15147 vs 0.13450 | ✓ |
| 13 | 9/10 regrets ≤ 2.4 mm (abstract, §8, SI) | max non-failure regret 0.0024254 m = 2.43 mm | **✗ (rounding overstatement)** |
| 14 | Seed robustness: Charleston −0.0063…−0.0228 m 8/8; 5/6 unit CIs excl. 0; 4/6 at 336 h (§8) | deltas −0.00634…−0.02276; 5/6 (GS5/ds42 crosses); 4/6 | ✓ |
| 15 | Thames seeds +0.0064…+0.0113 m 8/8; 5/6 excl. 0 (GS3/ds42 crosses); 5/6 at 336 h (§8) | +0.00640…+0.01132; 5/6; 5/6 | ✓ |
| 16 | Var decomposition 1.8e-5 vs 8.8e-6 (CHS); 4.0e-7 vs 3.8e-9 (Thames) (§8) | 1.841e-5 / 8.781e-6; 4.044e-7 / 3.757e-9 | ✓ |
| 17 | Fidelity: 67/70 compatible; FM extreme 7 INCONCLUSIVE / 3 REJECTED (§5) | verifier B/FM-gate all pass; NaN cells exactly diffusion_ts ny42/gulf42/sea99 | ✓ |
| 18 | Matrix: 120 pairs (24/region); 27/27/6 verdicts (§7) | exact match in `p1_fidelity_utility_matrix.json` | ✓ |
| 19 | Severity: SEA ρ +0.60…+0.74 "Holm-significant for three arms"; Thames+Charleston ρ −0.34…−0.68 "Holm-significant for five region–arm cells" (§6) | `wave30_mechanism_light.json` stored Holm: SEA 0.0072/0.0600/0.0102/0.0902 → **2** significant; THA+CHS → **6**. Recomputed Holm from the same file's analytic p: SEA **3**, THA+CHS **6**. Neither supports "five" | **✗ (count mismatch, Issue #2)** |
| 20 | Seasonal: no moderation survives Holm, adjusted p > 0.15, 2–15 events/season (§6) | min Holm 0.181 over 20 cells; n range 2–15 | ✓ |
| 21 | Heterogeneity: zero exceedances in 10⁵ draws, all four arms (§6) | p_bootstrap_cluster 9.9999e-6, b 100000, all four arms, at_simulation_floor true | ✓ (but see Issue #1) |
| 22 | Datum audit offsets 0.108/0.151/0.967/3.105/0.200 m (Table 2) | 0.1081/0.1513/0.9667/3.1050/0.1999 | ✓ |
| 23 | Ridge vs GRU: +0.0227 CI [+0.008, +0.038] CHS; −0.0259 CI [−0.039, −0.011] Thames (Table 5) | verifier SB family passes | ✓ |

23 spot-checks; 21 exact matches, 1 rounding overstatement (#13), 1 count mismatch (#19).

---

## 4. Verdict

**Overall statistical validity: sound in structure, with material caveats — no critical flaw.** The inference chain is unusually well-engineered for this field: pre-specified families with a correct Bonferroni α (0.0025, verified in code, not merely asserted), a null-based sign-flip test kept separate from the bootstrap CI, add-one Monte Carlo p-values, explicit NOT_EVALUATED/INCONCLUSIVE semantics, no equivalence language anywhere, declared retrospective status, verified selection/test isolation, and a withdrawn erroneous result preserved in the record. The central 6/6 directional split, the regional structure, the interaction contrasts, the matched-budget table, the selection outcomes and the seed-robustness signs all reproduce exactly from the artifacts.

The residual risk is concentrated in three places: (i) same-storm clustering is modelled only at a granularity (168 h) that leaves 178/180 units unclustered, while the one granularity that actually merges units (336 h) reduces survivors to 8/20 and makes Thames' individual Bonferroni significance structurally unattainable — disclosed in the SI but not carried into the abstract/§6 emphasis, and the heterogeneity rejection inherits the same degeneracy; (ii) two Holm-significance counts in the severity paragraph do not match either candidate artifact; (iii) the cross-region "storm overlap" narrative is not supported by the calendar-adjacency metric it rests on, and no power analysis at the corrected α exists anywhere in the manuscript.

**Recommendation: minor-revision level from a statistical standpoint.** Fix the two numeric-count/rounding discrepancies, re-label the degenerate "cluster" CIs in Fig 4b/7c captions, add a minimum-detectable-effect statement for the 20 contrasts and the 60 associations, and temper the cross-region overlap sentence.

---

## 5. Numbered issues

**CRITICAL** — none identified.

**MAJOR**

1. **Cluster robustness at the pre-specified granularity is nearly vacuous; the headline significance count is granularity-fragile.** At the 168 h grouping, `n_groups == n_units` in 4 of 5 regions and 32→30 in Thames (`p05_statistical_robustness.json A_five_region.cluster_flip_gap168h`), so the 12/20 headline and Fig 4a CIs rest on per-unit inference. At 336 h (the only grouping with real merging; NY Bight max group size 17), 8/20 survive and Thames' four harmful contrasts move to p = 0.0156–0.0469, where the exact test's resolution (1/128 ≈ 0.0078 with 7 groups) makes the corrected threshold 0.0025 unreachable in principle. Disclosed in `supplementary.tex:674–682` and §8, but the abstract and §6:14–29 present 12/20 without this qualification. Cites: `6-regional-effects.tex:17–18,162–179`; `wave30_expanded_five_region.json`; `p05_statistical_robustness.json`.
2. **Severity Holm counts do not match the artifacts.** §6:122–132 claims SEA "Holm-significant for three arms" and Thames+Charleston "five region–arm cells". `wave30_mechanism_light.json severity_dependence.*.p_holm` gives SEA = 2 (0.0072, 0.0102; std/TCN 0.0600 and tail/TCN 0.0902 fail) and THA+CHS = 6 (4 Thames + Charleston GRU pair). Recomputing Holm from the same file's `spearman_p_peak` gives SEA = 3 but THA+CHS = 6 again. The stored Holm appears to be computed from `perm_p_peak` (resolution floor 2e-4 at B=5000), not from the analytic p stored in the same records — this p-source mixing is undocumented. Either way "five" is not reproducible.
3. **Cross-region storm-overlap narrative not supported by the provenance metric.** The overlap counts (`p05.mechanism_light_sensitivity.cross_region_storm_overlap`) are 48 h calendar-adjacency between any two regions' POT spans, with Thames pairs the *largest* (NY|Thames 148, CHS|Thames 111 > all US-US pairs), contradicting "substantial cross-region storm overlap among the US coastal regions" (`6-regional-effects.tex:180–181`). The metric bounds time-adjacency, not shared synoptic systems; either re-derive the claim with storm-identity matching (e.g., HURDAT track adjacency for the US regions) or reword.
4. **No power analysis at the corrected significance level.** Zero occurrences of "power" in the manuscript; the only artifact (`power_audit_all_splits.json`) is computed at α = 0.05 with σ ∈ {10, 15, 20 %} and a heuristic "POWERED (≥12)" verdict, and is never cited. Minimum detectable effects at Bonferroni α = 0.0025 for the 20 contrasts (n = 20–51) and for the 60 rank associations (per-region n = 24, SE(ρ) ≈ 0.22) are never stated; the fidelity–utility negative conclusion is partly an absence-of-evidence result at known low power.
5. **Matched-matrix pseudo-replication.** Fidelity values repeat across pairs within a region (same generator checkpoint, different ratio/architecture/downstream seed), so the 24-pair Spearman overstates effective information; pair-level CIs in Fig 5b inherit this. The interpretation contract mitigates inferential misuse, but the "n = 24 per region" framing (§7:15–29, Fig 5 caption) should state the number of *distinct* fidelity inputs per region.

**MINOR**

6. **"Within 2.4 mm" is a rounding overstatement.** Max non-failure regret = 0.0024254 m (SEA ds99) > 0.0024 m (`p2_utility_selection.json oracle_regret southeast_australia.99`). The verify script's check uses `r <= 0.0025` while its label says "9/10 regrets <= 0.0024 m (rounded)" — the pinned check does not test the manuscript's bound. Fix the text to "2.5 mm" or "≤ 0.0025 m", or report 2.43 mm.
7. **Fig 7c "storm-group cluster-block CIs" are computed at the 48 h gap, which merges no units** (`p3_seed_robustness_25pct_corrected.json storm_group_rule.gap_hours: 48.0`; `p3_storm_group_sensitivity.json` reconciliation: "NOT independent clustering evidence"). §8:90–95 discloses this; the Fig 7 caption (`6-regional-effects.tex:154–160`) and `4-method.tex:120–124` do not. The thick lines are numerically the unit bootstrap.
8. **Monte-Carlo p-value floor.** Primary p-values are censored at 1/(10⁴+1) ≈ 1e-4 (`wave28_physics_fm.py:582–588`); all "p = 0.0001" entries in Table 3 are resolution-limited. The 10⁶-draw re-audit exists only in `p05`; add a footnote (or report the 10⁶ values for survivors).
9. **Variance decomposition on 1–2 degrees of freedom.** Var_gen from 3 generator-seed means, Var_down from 2 downstream-seed means (`p3...direction_consistency`); the quoted ratios (≈2.1× and ≈107×) carry no uncertainty and the 107× ratio especially should not be quoted to two significant figures without a caveat.
10. **Oracle-regret interpretation.** 6 of the 9 "near-oracle" cells have regret exactly 0 and the five strategies are near-tied in several cells (SEA ds42: 0.0566 vs 0.0567); without a random-selection null benchmark, "9/10 near-oracle" demonstrates consistency, not selection skill. The test-oracle is winner's-curse-optimistic (min of 5 noisy EP-0 estimates on 6–15 units). §8 labels regrets descriptive — but the sentence "a stronger, more transferable statement than any fidelity ranking" (§8:61–63) should be softened.
11. **Fig 4a caption/title wording "168 h event grouping"** conflates the POT declustering gap (which defines event units) with storm-group granularity (48 h default, merges nothing; 168 h merges nothing) — a reader can infer cluster-aware inference that is not there.
12. **Percentile bootstrap CIs at n = 20** (SE Australia) and n = 13/8 (2024 seed/matched subsets) are known to undercover; BCa or the cluster-aware intervals already implemented in `audit_p05` would be preferable for the small-n panels.

**OPTIONAL**

13. Holm (or a hierarchical maxT sign-flip procedure respecting the within-region dependence of the 4 contrasts sharing A0) would be uniformly more powerful than Bonferroni at the same FWER; the pre-specified choice is defensible but conservative, and the power cost is never quantified.
14. The 60-association verdict taxonomy would be more informative with per-region ρ and cluster-aware CIs printed, rather than sign counts alone.
15. Per-calendar-year q95 thresholds introduce year-boundary artifacts (a storm spanning New Year splits); a pooled train-period threshold with sensitivity analysis would be more robust. The tolerance sensitivity in `wave27_event_set_audit.json` covers match tolerance only.
16. The 168 h declustering convention should be justified from the data (residual ACF decay, storm-duration distribution), not only by citation of Coles (2001); the 336 h sensitivity already in the artifact is the natural vehicle.
17. The cross-region overlap metric could be upgraded to named-storm matching for the US regions (HURDAT is already in the repo: `scripts/verify_hurdat2.py`), which would turn the dependence caveat into a quantitative bound.

---

*End of review. All artifact values quoted above were read directly from `data/results/*.json`; the verifier was re-executed during this review (116/116 PASS).*
