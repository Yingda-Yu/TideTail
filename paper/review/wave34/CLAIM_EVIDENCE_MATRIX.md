# CLAIM_EVIDENCE_MATRIX.md — Wave 3.4 P3

Date: 2026-12-09 · Scope: every substantive scientific claim in the main
text, mapped to its supporting artifact and statistical evidence, with an
independent audit verdict. Rule applied throughout: **non-rejection of a
null hypothesis is never treated as evidence of equivalence.**

Verdict classes: SUPPORTED / PARTIALLY SUPPORTED / UNSUPPORTED /
OVERCLAIM / INCONCLUSIVE. Reviewer-verdict column consolidates the
independent panel (EIC, R1–R4) where their full reports bear on the claim.

| ID | Location | Exact claim (abridged, faithful) | Supporting artifact | Statistical evidence | Scope & limitations (as stated in paper) | Audit verdict | Required revision |
|---|---|---|---|---|---|---|---|
| C1 | §3 protocol; SI Fig. S1; §7.1 | Event-resolved design: 679 deduplicated events 2015–24; 59 extreme test units in 2024; 180 regional event units in the 2022–24 test cohort | `wave27_event_set_audit.json`; guard `test_event_set_arithmetic.py` | Union arithmetic per region (178/138/143/101/119) pinned by tests | 168 h independence grouping is a pre-specified choice; 48 h/336 h sensitivities reported | **SUPPORTED** | None (C1 numbers re-derived by verification suite) |
| C2 | §5.1; Fig 3; abstract | Of 20 pre-specified contrasts, 12 survive Bonferroni (α/n=0.005): 6 improvements, 6 harms | `wave30_expanded_five_region.json` (`primary_comparisons`, `survives_bonferroni`) | sign-flip permutation p-values + unit/cluster CIs; directions pinned in verify family A | Family = 5 regions × 2 variants × 2 architectures; regions treated as strata. **Panel finding (R4/R1):** "pre-specified" = same-day internal code/protocol freeze, not external registration; a Gulf TCN signal was visible in earlier wave28 exploratory results; and the pinned 168 h "storm-group" clustering degenerates (n_groups ≈ n_units in 4 regions), so headline inference is effectively unit-level (336 h: only 8/20 survive) | **PARTIALLY SUPPORTED** (numbers exact; framing needs qualification) | MAJOR: disclose freeze provenance and the clustering degeneracy; move the 336 h sensitivity from SI-only mention into the abstract/§5 emphasis |
| C3 | §5.1; Fig 3; abstract | Regional heterogeneity: benefits in SE Australia & Gulf; harms in Thames (and Charleston-TCN) | same as C2 | 12 survivors' directions match regional pattern (verify A: `expect_dir`) | Heterogeneity is empirical; mechanism explanations are labelled hypotheses | **SUPPORTED** | None |
| C4 | §5.2; Fig 4(b) | Augmentation harm attenuates with event severity (Spearman ρ vs peak; Holm-boxed cells) | `wave30_mechanism_light.json` (`severity_dependence`) | per-arm/region ρ with Holm-adjusted p; boxed = p<0.05 | Correlational, not causal; Δ-vs-severity within test year only | **SUPPORTED** (as correlation) | None; keep correlational wording |
| C5 | §5.2; Fig 4(a) | Architecture interaction: TCN harmed more than GRU; 4/10 interaction contrasts survive Bonferroni | `wave30_architecture_interaction.json` | mean interaction in m with 95% CI + survivor flags | Interaction tested per variant | **SUPPORTED** | None |
| C6 | §6; Fig 5; abstract | Of 70 frozen checkpoints, 67 numerically compatible, 3 INVALID (NaN); checkpoint acceptance ≠ fidelity acceptance | `p1_generator_fidelity_corrected.json` (compat + stratified gates); strict validator 70/70 | compatibility enumerated; NaN cells named | Compatibility is artifact/protocol acceptance, explicitly not fidelity | **SUPPORTED** | None |
| C7 | §6; Fig 5; SI Fig. S3; abstract | Extreme-tail fidelity: 7 INCONCLUSIVE / 3 REJECTED per FM family; no extreme pool ACCEPTED; **never REJECTED in the moderate-tail stratum** (10/10 INCONCLUSIVE); event-level fidelity inconclusive at 2024 event counts | same as C6 | gate statuses per stratum pinned in verify FM-gate family | INCONCLUSIVE includes small-n strata (hatched); non-rejection explicitly not equivalence. **Panel finding (EIC M3):** the abstract's "event-level fidelity remains inconclusive" conflicts with the frozen artifact — E2 event-level gates show **4/10 REJECTED for each FM family** (verify script only pins never-ACCEPTED, not the INCONCLUSIVE count) | **PARTIALLY SUPPORTED** (stratified historical claims exact; the event-level sentence is an overclaim) | **MAJOR (claim correction):** rewrite the abstract/§6 event-level sentence to "mixed: 4/10 REJECTED per FM family, remainder inconclusive"; add an E2 pin to `verify_manuscript_numbers.py` to prevent recurrence |
| C8 | §7; Fig 6; abstract | Evaluated fidelity metrics do not reliably establish downstream utility: 27 sign-inconsistent, 27 inconclusive, 6 weak/mixed of 60 associations | `p1_fidelity_utility_matrix.json` (`verdicts`, 120 pairs) | rank associations per region (n=24 pairs/region), verdict rules pinned in verify C family | Claim is scoped to "evaluated fidelity metrics" (5 legacy metrics, 7 configs, 2024 split) — **not** a universal statement about all possible fidelity measures. **Panel findings (R4/R3):** (a) weak-metric confound — the zero result may partly reflect the legacy metric family, not a universal divergence principle; (b) the artifact also contains an **unreported dose–response dimension** (ratios 0.1/0.25/0.5: Thames harm +1.45%→+10.41% monotone, Charleston gain −7.4%→−18.7% monotone) — reporting it would materially strengthen the utility analysis; (c) fidelity range truncated (single FM-family dominance) | **PARTIALLY SUPPORTED** (exact and honestly scoped, but generality is design-limited) | MAJOR: report the existing dose–response dimension (no new experiments needed — data already frozen); keep "evaluated fidelity metrics" scoping; acknowledge single-family/legacy-metric limits explicitly |
| C9 | §8; Fig 7; abstract | Validation-based selection is near-oracle in 9/10 region–seed cells (regret ≤ 2.4 mm) | `p2_utility_selection.json` (`selection`, `oracle_regret`) | regret = test EP-0 MAE of validation-selected strategy − test oracle; pinned in verify D family | Oracle is the test-set argmin over the same 5 strategies — an upper bound on achievable selection, not an estimable policy | **SUPPORTED** (with oracle-interpretation caveat already in text) | MINOR: one sentence making explicit that the oracle is in-sample-optimal and regret is therefore a lower bound on selection loss (R1 item 10) |
| C10 | §8.2; Fig 7(c); abstract | One instructive failure: US Gulf ds42 regret ≈ 17 mm (selected FM worse than Real-only) | same as C9 | regret_m = 0.0166 m; highlighted vermilion in Fig 7(c) | Failure analysed, not hidden; attributed to validation-error ordering | **SUPPORTED** | None — but ensure §8.2 keeps the honest framing that validation ordering can invert (R4 attack 4) |
| C11 | §8.3; Fig 4(c); SI Fig. S7; abstract | With the P3.1 budget defect repaired, FM benefit (Charleston) and harm (Thames) are direction-robust across generator seeds (8/8 cells); downstream-initialisation variance dominates generator-seed variance where augmentation helps | `p3_seed_robustness_25pct_corrected.json` + `p2_utility_selection.json` (GS42 ref) | unit + storm-group clustered CIs per seed cell | **Scoped to Charleston and Thames** — the only tested configurations; stated in text, caption and figure | **SUPPORTED (scoped)** | None |
| C12 | §7.3 | Stronger simple baselines bound the gains: ridge beats the GRU anchor in Charleston; the reverse holds in Thames | `p2_stronger_baselines.json` | pinned in verify SB family | Baselines are anchors, not SOTA claim | **SUPPORTED** | None |
| C13 | §9.1–9.3 | Limitations: event-independence grouping is a modelling choice; datum offsets in Thames/SE Australia archives; endpoint divergence (EP-0 vs EP-3); grouping-granularity sensitivity | `p3_storm_group_sensitivity.json`; SI §7 | 48/168/336 h declustering 13/13/9 and 8/8/5 groups; no cluster split | Retrospective nature of all 2022–24 inference acknowledged | **SUPPORTED** (as limitations) | None |
| C14 | Title; §1; §10 | Contribution framing: an event-aware, budget-matched, validation-driven evaluation-and-selection framework — not a new generative architecture | framework Fig 1 + §4–§8 | — | Framing claim, consistent with delivered evidence | **SUPPORTED** | None |

## Cross-cutting audit notes

1. **No equivalence over-claim found.** The manuscript consistently uses
   INCONCLUSIVE / "not evaluated" language and never converts
   non-rejection into equivalence (checked §6, §7, §9 and the pinned
   sentences; the one paraphrase drift introduced during editorial
   revision was caught by the verification suite and restored at
   `d1948f1`).
2. **Scope discipline on seed robustness** (C11) is enforced in text,
   figure and caption — a common overclaim vector that this paper avoids.
3. **The weakest link is C8's generality**: the fidelity-metric family is
   small and legacy-flavoured; the claim is correctly scoped, but R4's
   weak-metric confound and R1's small-n pairing caveat mean the abstract
   must not drift toward "fidelity never predicts utility".
4. **Pre-specification** (C2) is evidenced by protocol/code structure, not
   by external registration; the paper should say so once, explicitly.

Severity tally from this matrix (after panel consolidation): CRITICAL 0 ·
MAJOR 3 (C2 framing, C7 event-level correction, C8 dose–response
reporting) · MINOR 2 (C8 scoping sentence, C9 oracle caveat) ·
OPTIONAL 2 (C2 pre-registration wording, Fig 3 caption conversion note).
Reviewer-verdict column consolidates EIC/R1/R2/R3/R4 where their reports
bear on the claim; per-claim detail is in their files in this directory.
