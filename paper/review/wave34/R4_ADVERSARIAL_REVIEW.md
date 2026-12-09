# R4 — Adversarial Review (Wave 3.4 simulated independent peer-review round)

**Reviewer role:** R4, adversarial. Mandate: attack the paper's core claims as hard as the evidence permits, without fabrication.
**Manuscript:** "Beyond Generative Fidelity: When Synthetic Data Helps Extreme-Event Forecasting in Scientific Machine Learning" (branch `trae/global-data-generative-research-20261031`, HEAD `d1948f1`).
**Method:** read-only forensics over `data/results/*.json`, `scripts/*.py`, `docs/status|audits|experiments`, git history, and `paper/sections/*.tex`. All numbers below were recomputed from artifacts, not copied from the manuscript.

---

## Attack vector 1 — Were the 20 contrasts truly pre-specified? (HARKing risk)

**Attack.** The paper's central inferential object is "20 *pre-specified* contrasts, Bonferroni α=0.0025" (§6.1, Abstract). If the family, its size, or its α was chosen after seeing (any of) the results, the 12/20 headline is an internally constructed family, and "regional heterogeneity" is a narrative written after the fact.

**Evidence found.**
- The repository **admits the programme was never externally registered**: `docs/audits/SCIENCE_UPGRADE_INTEGRITY_AUDIT.md` item 7 (P0.6): *"'pre-registered' → 'pre-specified (frozen)' … the programme was internally frozen, not externally registered."* The manuscript's current wording ("pre-specified") is the corrected form.
- Git forensics: the contrast family is declared in `docs/status/WAVE30_TASK_QUEUE.json`, first committed in `cdee7d2` (2026-11-26 **16:58**); the results commit `f839384` ("12/20 Bonferroni survivors split 6 beneficial/6 harmful") landed the **same day at 17:49** — 51 minutes later, by the same authors. Pre-specification here means an internal task-queue entry, not an independent act.
- **The Gulf TCN benefit was seen before the family was frozen.** The same queue records `prior_wave_verdicts_inherited.expanded_3_region`: *"charleston/ny_bight/us_gulf_coast complete (wave28_expanded_eval.json, 2026-11-20); FM augmentation INCONCLUSIVE-to-harmful; **gulf TCN signal (-1.08/-1.47%) exploratory**"*. The wave30 Gulf TCN survivors (−1.29/−1.11%, p=0.0001) are a **deterministic recomputation of the same underlying test predictions**, not new confirmatory data. An exploratory signal observed on 11-20 became a "pre-specified" surviving contrast on 11-26.
- The region set itself expanded 3→5 at wave30, again after the 3-region results existed ("known_gaps": "southeast_australia + thames_north_sea missing from expanded eval").
- The multiple-testing machinery was iterated after seeing results: the seven-family pilot used a different family and α (9/26 survivors, α=0.0018, all harmful — SI Table disclosed); Wave 3.2.1 corrected a Bonferroni **double-correction** post hoc (3/10 → 4/10 architecture interactions, `docs/status/WAVE32_1_REVISION_REPORT.md`).
- Mitigating facts I must report honestly: the 20 contrasts are the **exhaustive cross-product** of the frozen arms (5 regions × {std, tail} × {GRU, TCN}) — no contrast was dropped or added after results; no region was excluded after testing (Hong Kong's exclusion is licence/datum-based, pre-dating); and the two strongest heterogeneity cells (Southeast Australia benefit, Thames harm) came from regions **freshly run at wave30** (task W30-P1-01), so their signs were not selected from prior waves.

**Strength: SERIOUS** (against the word "pre-specified" as readers will understand it; moderate against the findings themselves).

**Resolution.** (i) State explicitly in §6.1 that pre-specification is *internal and same-day* (frozen in a versioned task queue), not external registration; keep the audit's own wording. (ii) Flag Gulf TCN as a *carried-over exploratory signal re-confirmed on recomputed statistics*, not an independent confirmation. (iii) Report the family-definition history (pilot 9/26 → final 20) in one sentence so readers can judge family-selection risk.

---

## Attack vector 2 — Selection bias in reported results: the unreported dose–response dimension

**Attack.** Are reported results a biased subset of existing artifacts? Specifically: does the repository contain scientifically material results that the manuscript never presents?

**Evidence found.**
- `data/results/p1_fidelity_utility_matrix.json` contains **three augmentation ratios — 0.1, 0.25, 0.5 — 40 matched pairs each** (2 gen seeds × 3 ratios × 2 archs × 2 ds seeds = 24 pairs/region, consistent with §7.1's count). The manuscript mentions "augmentation ratio" only as a matrix dimension (§7.1 line 18) and **never reports the ratio dimension**. Every wave30/p2 headline result is at the single frozen ratio 0.25 (`wave30_expanded_five_region.json`: `"augmentation_ratio": 0.25`).
- The omitted dose–response is **monotone in all five regions** (EP-0 relative Δ vs real-only, mean over gen seeds × archs × ds seeds, n=8 per cell, computed from the artifact):

| Region | 0.1 | 0.25 | 0.5 |
|---|---|---|---|
| Charleston | −7.38% | −15.31% | −18.71% |
| NY Bight | −6.56% | −8.11% | −12.17% |
| US Gulf | −4.10% | −11.77% | −12.46% |
| SE Australia | −5.15% | −13.43% | −13.09% |
| Thames | **+1.45%** | **+5.69%** | **+10.41%** |

  This is scientifically material on both sides: the Thames harm **doubles** from 25%→50% budget, and benefits grow with dose — yet the paper's risk narrative (§6, §8, §9) is calibrated entirely at 25%, with no statement that harm is dose-dependent. A reader cannot learn from the paper that "more augmentation ⇒ monotonically worse in the harmful region and monotonically better in beneficial regions" — arguably the cleanest structure in the whole dataset.
- Other unreported/uncited result artifacts exist (`power_audit_all_splits.json`, `event_endpoint_audit.json`, `p1_forecast_endpoints.json`, `paired_significance_wave26.json`, `wave30_corrected_inference.json`, `wave28_gen_benchmark.json`), but the most sensitive ones are in fact disclosed in the SI (the 7-family pilot with all-9-survivors-harmful, SI §"Historical seven-family pilot"; the withdrawn 100%-budget seed study, cited twice). EP-4/EP-5 endpoints exist in `p2_utility_selection.json` and are relegated to SI. Hong Kong exclusion is disclosed (§3.1).

**Strength: SERIOUS.** This is the single most damaging concrete finding of this review: a complete, three-point, sign-consistent dose–response sits in a cited artifact's parent matrix and is absent from the manuscript, while the paper claims to "contain" the augmentation effect.

**Resolution.** Add a ratio panel (one small table or a panel in Fig. 4) reporting EP-0 Δ at 0.1/0.25/0.5 per region, and state the monotonicity explicitly. This would *strengthen* the heterogeneity claim and make the risk story honest; its omission currently reads as an arbitrary freezing of the operating point.

---

## Attack vector 3 — The 60-association fidelity-utility null: design weaknesses

**Attack.** Claim 2 ("fidelity metrics do not reliably predict downstream utility") could be an artifact of design, not nature: (a) only 5 legacy statistical metrics (scale ratio, Wasserstein-1, q95 exceedance, peak KS, timing MAE) — no learned/discriminative metrics; (b) all 120 pairs come from **one generator family** (Flow Matching chain); (c) verdicts hinge on *region-level sign consistency* with tiny per-region n; (d) the fidelity range is truncated by construction.

**Evidence found.**
- `p1_fidelity_utility_matrix.json`: `matched_chain` = "flow_matching generator checkpoint -> A3_fm downstream predictions"; per region exactly 24 pairs (gen seeds {42,99} × ratios {0.1,0.25,0.5} × {gru,tcn} × ds seeds {42,99}). No non-FM family has downstream results under the final protocol, so the cross-family fidelity-utility relationship (where fidelity varies hugely: scale ratios from 0.08 to 2.8 in the benchmark) is **untestable in the final data**.
- The `excluded` field is explicit: *"frozen 70 P2 fidelity checkpoints (no downstream model was trained from them; not pooled)"* — i.e., the worst-fidelity checkpoints (3 NaN Diffusion-TS, all rejected non-FM families) are excluded from the utility matrix **because they have no downstream models**. The matrix is conditioned on a truncated fidelity range; "fidelity doesn't predict utility" is established where fidelity barely varies.
- `pooled_spearman`: 42 non-null associations, 26 positive / 16 negative, max |ρ| = 0.265 (`fid_test_all_extreme_q95_exceedance_ratio__EP-2_delta`). With n=120 pairs, ρ=0.265 is nominally p≈0.004 uncorrected — dismissed under the region-sign-consistency verdict scheme. The scheme itself is the problem: if the true fidelity-utility association is **region-moderated** (exactly what the rest of the paper claims about everything else!), region-level sign consistency guarantees "inconsistent" verdicts. The framework cannot detect a real but region-heterogeneous association. The artifact's own `interpretation_contract` concedes: *"rank associations over 40-60 matched pairs with overlapping-window dependence; no significance claim is made."*
- Metric panel: all five are distributional statistics computed on windows; none is a learned two-sample/discriminative metric or a conditional-forecast metric. §7.1's own scope note ("We draw no conclusion about fidelity metrics beyond the evaluated panel") is the correct hedge — the risk is that Abstract/§9 readers generalize.

**Strength: SERIOUS against claim 2's generality; the paper's literal wording survives.**

**Resolution.** (i) Rename the claim: "within-family, legacy-metric fidelity does not rank FM augmentation outcomes" and add one sentence acknowledging that cross-family gate status and outcomes co-move in the SI pilot (see vector 8). (ii) Report the pooled-ρ distribution (26/16 sign split, max 0.265) rather than only the three-way verdict counts. (iii) Either add a learned discriminative metric to the panel or state its absence as a limitation.

---

## Attack vector 4 — Is "9/10 near-oracle" distinguishable from "selection barely matters"?

**Attack.** Under a null model (all five strategies statistically equivalent; argmin driven by noise), what regret would any selection rule achieve? Is 9/10 with one 17 mm failure actually informative? Is the Gulf ds42 failure structural?

**Evidence found (all recomputed from `p2_utility_selection.json`).**
- Val-rule regrets (mm): Charleston 0/0, NY 0/0, SEA 0.1/2.43, Thames 0/1.25, Gulf 0/**16.97**. Mean **2.07 mm**.
- Null-model references per cell (mean-over-strategies − min-on-test): random-selection expected regret averages **9.10 mm**; "always pick S0" averages **9.61 mm**; "always pick FM" averages **3.63 mm**. So the val rule beats random/no-augmentation by ~4.4× and beats the best fixed policy (always-FM) by ~43%. Under an exchangeable *independent* null, P(≥9/10 cells within 2.4 mm) ≈ **7×10⁻⁴** — but this null is misspecified: val and test ranks are strongly correlated (global pooled Pearson **+0.934**, Spearman **+0.840**; per-cell val-test Spearman mean **0.63**). The honest statement: the val rule carries real information, but most of it is the trivial fact that FM's validation error tracks FM's test benefit in 4 of 5 regions.
- Decomposition: the val rule's entire advantage over always-FM is Thames avoidance (−10.03 − 9.29 = 19.3 mm) minus SEA cost (+0.1 + 2.43 = 2.5 mm). In Thames, FM has the *worst* validation MAE (0.1956/0.1929), so the rule mechanically avoids it. The "9/10 near-oracle" is largely the statement "FM is val-best in 6 cells (works in 5) and val-worst in Thames (avoided)". That is a real but modest achievement.
- **Criterion ablation is missing.** The artifact stores only `val_all_window_mae_m` — **zero** validation event-span (EP-0) entries. Whether a 2021 *event-span* validation criterion would have avoided the Gulf failure is unknown; the paper asserts all-window validation is "the only pre-test quantity" (§8.1), but a val-EP0 on 2021 events is equally pre-test and was never computed or shown to be infeasible.
- Cosmetic: SEA ds99 regret is 2.43 mm; "within 0.0024 m" (§8.2) is a rounding-level generosity.

**Strength: MODERATE.** The quantitative null-model attack **fails** — the rule beats every reasonable reference — but the claim is weaker than "near-oracle selection": it is one criterion, one operating point, no criterion comparison, with a plausible better criterion left uncomputed.

**Resolution.** Compute (or explain why not) the 2021 validation event-span criterion and report whether it also selects FM in Gulf ds42; state the always-FM/random/always-S0 reference regrets next to the val-rule regret so the reader sees the effect size of selection itself.

---

## Attack vector 5 — Does the Gulf ds42 failure undermine claim 3, or is "instructive failure" spin?

**Attack.** A 17 mm regret is ~12.6% of the Gulf baseline error and ~7× larger than the largest reported benefit anywhere in the paper (SEA TCN −2.29 mm). The paper frames it as "instructive". Is that honest bounding or spin?

**Evidence found.**
- The numbers check out exactly (val selects S3fm25 at 0.0927 m — best of five, 6.4 mm below next-best S2n25 0.0991 — test 0.1515 vs S0 0.1345; regret 16.97 mm). The failure is disclosed in the Abstract, Introduction (contribution 3), §8.2 and Fig. 6c. Disclosure is not the problem.
- **Magnitude context the paper omits:** US Gulf S0 test EP-0 varies by **33.2 mm across downstream seeds** (ds42 0.1345 vs ds99 0.1677) — the largest S0 seed spread of any region (CH 12.2 mm, NY 1.1 mm, SEA 1.7 mm, Thames 0.1 mm). The regret is measured against a *lucky* S0 draw in ds42 and an unlucky one in ds99. Downstream-seed noise alone exceeds the regret; the "17 mm failure" is partly an artifact of cell-level min-selection over a noisy set. The paper declares regrets descriptive without CIs (X4 fix) but never tells the reader that the failure cell's magnitude is within the region's own seed-noise band.
- **No mechanism analysis exists.** §8.2's explanation — "the validation signal was not noisy; it was wrong" — is a description, not a diagnosis. The artifact contains no per-event postmortem, no 2021 event-composition analysis for the Gulf (event counts per year per region are not reported anywhere I could find), and no alternative-criterion comparison (see vector 4). "Instructive" implies a lesson was extracted; only the caveat was extracted.
- With n=10 cells and 1 failure, the Clopper-Pearson 95% CI on the failure rate is roughly [0.3%, 39%] — the data are compatible with "validation selection fails catastrophically ~1 in 3 times". The paper's claim-3 wording ("near-oracle in most cells") never carries this uncertainty.

**Strength: MODERATE.** The failure is honestly reported (this is to the paper's credit and distinguishes it from typical spin), but the *interpretive frame* ("instructive", "stronger, more transferable statement") outruns the analysis delivered.

**Resolution.** Add: (a) the Gulf S0 seed-spread context (33 mm) next to the 17 mm regret; (b) a failure-rate CI or an explicit small-n caveat on "9/10"; (c) either a 2021-event-composition diagnostic for the Gulf or an explicit statement that no mechanism analysis was performed.

---

## Attack vector 6 — Simpler explanations: regularization, noise injection, training-budget effects

**Attack.** Could FM "benefits" be regularization/optimization effects rather than synthetic-information content? Could the Thames harm be a budget artifact? Is there any ablation isolating information content vs effective sample size?

**Evidence found.**
- Compute budget is matched (8,000 steps, batch 256 — verified in `p2_utility_selection.json` `train_meta.actual_steps=8000` for all arms), and window count is matched at exactly +25% (§4.3). The non-generative control set (S1u duplication, S1e extreme oversampling, S2n history-noise) is the right control family, and the Thames harm survives matching (S3fm25 0.2069 vs S0 0.1976; S1u 0.1968 best), so "harm = dilution/budget" is reasonably excluded.
- **But the paper's own table shows the noise control nearly reproduces FM's benefit where the paper claims content effects.** NY Bight ds42: S2n25 0.1217 vs S3fm25 **0.1212** — a 0.45 mm gap; FM's 14.2 mm benefit over S0 is ~97% matched by non-generative Gaussian history-noise. Charleston ds42: S2n25 0.0943 vs S0 0.1038 (−9.2%) vs FM 0.0900 (−13.3%) — noise recovers ~70% of the FM effect. SEA ds42: S1e25 0.0567 ≈ FM 0.0566 — the entire benefit is recovered **without any generator** (the paper admits this one). Yet §7.3 headlines "**Non-generative controls do not reproduce the FM effect**" — strictly true only because S2n25 is never the *single best* cell; in NY ds42 "never best" means losing by 0.45 mm. This is the manuscript's most spin-adjacent sentence.
- The dose–response (vector 2) is itself ambiguous on this point: benefits grow monotonically with the amount of appended data (0.1→0.5), which is what a *capacity/data-quantity* explanation predicts; a pure "synthetic-information" story would need the FM-vs-S1e/S2n gap to also grow with dose, which is never analyzed.
- No ablation varies optimizer steps/epochs at fixed windows, and no ablation appends FM samples *conditioned on shuffled histories* (which would isolate conditional information content). The information-content vs sample-size question is therefore only partially identified: content is isolated against duplication/oversampling/noise at one dose, not across dose.

**Strength: MODERATE.** The control design is genuinely better than typical augmentation papers, and Thames harm is credibly content-specific; but the FM-specific increment over the best non-generative control is small or negative in ~half the cells, and the §7.3 headline overstates the separation.

**Resolution.** Report the FM-minus-best-control increment per cell (mm) alongside the p2 table; temper §7.3's headline to "controls reproduce part of the effect in NY Bight and Southeast Australia, none in Charleston, and FM is specifically harmful in Thames"; ideally add a dose-resolved FM-vs-noise comparison (data already exist at 3 ratios for FM; S2n at other ratios would need new runs, which the paper should say).

---

## Attack vector 7 — Multiple-testing asymmetry: is "6 improves / 6 harms" hiding a net-harm pooled effect?

**Attack.** If the 6/6 Bonferroni split were sign-flipping noise under dependence, pooling would show nothing. Conversely, if pooling shows a consistent sign, the "balanced heterogeneity" framing is misleading. What is the pooled effect?

**Evidence found (recomputed from `wave30_expanded_five_region.json` paired_event_stats, unit-weighted by test units).**
- Pooled EP-0 delta: standard-GRU **+1.91 mm**, tail-aware-GRU **+1.96 mm**, standard-TCN **+0.87 mm**, tail-aware-TCN **+0.95 mm** over 180 units — **net harm on all four arms**. Equal-region weighting also gives net harm (+0.89 to +2.10 mm). The harm is Thames-dominated: std-GRU Thames +10.28 mm × 32 units ≈ +330 mm of the ≈ +349 mm total.
- On the 2024-only basis of the p1 matrix (FM arm, both archs, all seeds, equal region weights), the pooled effect is **net benefit** at every ratio (−4.35% at 0.1, −8.59% at 0.25, −9.20% at 0.5). The two test bases therefore **disagree on the pooled sign**, and the manuscript reports neither pooled number.
- Defense I must concede: heterogeneity is formally *tested* and rejected to the resolution floor (0 exceedances in 10⁵ cluster-block null draws, §6.3), cross-region storm overlap makes naive pooling statistically wrong, and the paper explicitly refuses pooled inference ("never pooled units", §6.3 Scope). Refusing pooled *inference* is correct; never showing the pooled *descriptive* sign while headline-framing "six improve, six worsen" (Abstract) is a framing choice that a casual reader will parse as "net effect ≈ balanced".
- Related basis fragility the paper never confronts head-on: Charleston is a **harm** region in Study A (TCN +1.55/+1.56%, 2022–24 basis) and a **benefit** region in Studies C/D/E (GRU FM best-of-five at 2024 basis; 8/8 seed-robust benefit, 2024 basis). The §7.3 sentence "In Charleston — where the regional analysis found the FM benefit" contradicts Table 1's Charleston rows as literally written.

**Strength: MODERATE.** The heterogeneity claim itself is well-tested; the attack lands on framing (symmetric 6/6 rhetoric; undisclosed pooled signs; Charleston's basis-dependent sign flip).

**Resolution.** Report the descriptive pooled delta per arm (both bases, clearly labelled non-inferential), and fix the §7.3 Charleston cross-reference. One sentence in the Abstract ("net pooled effect at 25% is harmful on the 2022–24 basis, beneficial on the 2024 basis") would preempt the objection.

---

## Attack vector 8 — Benchmark circularity and survivorship in the fidelity lane

**Attack.** The 70-checkpoint fidelity grid and the downstream-consumed generators may be different populations; generators may have survived earlier screens (NaN, double-detide bug, epoch selection); and only checkpoints that produced downstream models enter the utility matrix.

**Evidence found.**
- **Three different fidelity values for the same nominal cell.** Charleston, standard FM, generator seed 42: `p1_fidelity_utility_matrix.json` pair-level `all_extreme.scale_ratio` = **1.0376** (A3 chain); `wave30_expanded_five_region.json` per-FM-seed fidelity = **1.0949** (wave28 chain, `selected_epoch: 14`); `p1_generator_fidelity_corrected.json` (frozen P2 benchmark grid, `data/results/fidelity_checkpoints`) = **1.2106**. Three generator lineages, three recipes: the A3 chain matches *epochs to target steps* (`run_a3_flowmatching_augment.py`), wave30 generators get **epoch selection on 2021 FM loss** (`selection` field; `selected_epoch: 14`), while the §5 benchmark grid uses the "ten epochs … **no model selection**" fairness contract (§4.1). The fidelity lane headline (70 frozen 10-epoch checkpoints, Fig. 3) therefore does **not** describe the checkpoint population that produced the downstream results, and the 60-association matrix uses yet a third population. The paper bridges partially (Table 1 footnote: per-consumed-generator INCONCLUSIVE status from the wave30 artifact) but never reconciles the lineages.
- **Recipe inconsistency for consumed generators:** §8.3 states the seed-42 lineage (used by matched/selection studies) is a "two-epoch … recipe … though not the benchmark's ten-epoch fairness contract". So the generators that produced the paper's central downstream numbers were trained under a different, shorter recipe than the benchmarked grid whose fidelity verdicts headline §5.
- **Survivorship is partially present but disclosed:** the double-detide checkpoints were discarded after the target-semantics fix (`fc45703`, 2026-11-01, "P0 CRITICAL"; §3.2 discards the earlier pipeline); the 3 NaN Diffusion-TS checkpoints are *retained and reported* rather than silently dropped (§5.1) — good practice; the utility matrix excludes fidelity-checkpoints-without-downstream-models by construction (`excluded` field, quoted in vector 3) — disclosed but consequential.
- **Internal tension the paper never reconciles:** the SI seven-family pilot concludes "9 survive Bonferroni — all harmful, **all from rejected generators** … no fidelity-eligible generator shows a surviving effect". That is a *positive* cross-family fidelity-utility association (gate status separates outcomes). The main text's null (within-FM, legacy metrics, region-sign scheme) and the SI's positive cross-family signal are both in the paper; neither is reconciled with the other, and claim 2 as phrased in the Abstract ("the evaluated metrics do not provide a consistent ranking") quietly covers only the within-FM design.

**Strength: SERIOUS as a coherence problem for the fidelity→utility chain as one pipeline; not evidence of fabrication.**

**Resolution.** (i) Declare the checkpoint population explicitly per study (which lineage, which recipe, which fidelity evaluation) — a half-page provenance table would fix this. (ii) Reconcile the SI cross-family signal with the main-text null in one paragraph: "gate status co-moves with harm across families; within the FM family, graded metrics do not rank outcomes" is the defensible joint claim. (iii) Note that consumed FM generators received epoch selection unavailable to benchmarked families.

---

## Overall adversarial verdict

**No attack found is paper-killing.** The headline numbers I attacked all reproduce exactly from artifacts (12/20 split, regrets, 8/8 seed robustness, 70/67 checkpoint accounting, 27/27/6 verdict counts); the withdrawal of the 100%-budget result, the NaN-checkpoint retention, the retest disclosure, and the verification suite are genuine integrity assets that survived adversarial probing. What the attacks do establish is: (1) "pre-specified" means *internal same-day freezing*, with one surviving contrast (Gulf TCN) carried over from exploratory results on the same predictions; (2) a complete, monotone three-ratio dose–response exists in a cited artifact and is absent from the manuscript — the most damaging omission found; (3) the fidelity-utility null is a within-one-family, legacy-metric, truncated-range result whose verdict scheme cannot detect region-moderated associations, resting on three unreconciled generator lineages; (4) the 9/10 selection claim lacks a criterion ablation and a failure-rate uncertainty statement; (5) the pooled effect (net harm on the primary basis) and the noise-control near-tie in NY Bight are withheld or spun. Every one of these is fixable by revision — none invalidates the central regional-heterogeneity finding, the budget-matched control logic, or the honesty of the reported failure.

**Recommended verdict: MAJOR REVISION** (not reject). Highest-priority fixes, in order: publish the ratio dose–response (vector 2); reconcile the fidelity lineages and the SI cross-family signal with claim 2 (vectors 3, 8); correct the "pre-specified" rhetoric and flag Gulf TCN's provenance (vector 1); add selection-rule references and failure-rate uncertainty (vectors 4, 5); temper §7.3 and disclose pooled signs (vectors 6, 7).

---

## Strongest surviving counter-narrative (the paper's best defense, ≤200 words)

The core empirical structure survives every attack I mounted. The 12/20 contrast family is an exhaustive cross-product of frozen arms with nothing dropped; its two strongest cells (Southeast Australia benefit, Thames harm) were computed on regions run fresh at wave30 and replicate direction across four independent generator seeds (8/8) and a corrected budget-matched design. The budget rule is exactly matched and verified in artifacts; the harm in Thames is content-specific against a duplication control, and the benefit in Charleston exceeds duplication, oversampling and noise controls — the paper's control set is stronger than standard practice. Validation selection beats random selection by ~4.4× and the best fixed policy by ~43% in mean regret, so it is not a null-model artifact. The failure cell is disclosed in the abstract, and the withdrawn historical result is preserved and labelled rather than deleted. The dose–response I accuse the paper of hiding, once published, *strengthens* its thesis: augmentation effects are regionally signed and dose-amplified, which is precisely the heterogeneity claim. The fidelity-utility null is narrower than the abstract implies, but the paper's own wording ("the evaluated panel") already bounds it. What remains is framing, provenance hygiene, and completeness of reported dimensions — revision work, not demolition.
