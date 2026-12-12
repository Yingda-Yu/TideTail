# AI for Science — Independent Peer Review (Simulated)

**Programme**: TideTail Science Upgrade P6
**Manuscript under review**: `paper/main.pdf` (30 pp, commit `70ba3f4`) +
`paper/supplementary.pdf` (13 pp)
**Artifacts examined**: `data/results/{wave30_expanded_five_region,
wave30_architecture_interaction, wave30_mechanism_light, p05_statistical_robustness,
wave30_generator_fidelity, p1_generator_fidelity_corrected, p1_fidelity_utility_matrix,
p2_utility_selection, p2_stronger_baselines, p3_seed_robustness_25pct_corrected,
p3_seed_robustness_100pct_historical, p5_4_target_datum_audit, wave27_event_set_audit,
wave28_physics_fm, wave32_tail_calibration}.json` and the producing scripts under
`scripts/`, plus `paper/FIGURE_REGISTRY.md`, `paper/CLAIMS_LEDGER.md` (E6–E49).

> **Independence and status disclaimer.** These are five simulated reviews
> commissioned by the Owner as a pre-submission adversarial audit. They are
> written to attack the paper, not to defend it. They are **not** external
> peer review and must never be described as acceptance, endorsement, or a
> journal decision. Each reviewer below writes from their own field's
> standards and did not see the other reports.

---

## Reviewer 1 — Scientific Machine Learning Editor-in-Chief

**Summary of the submission.** A five-region, event-resolved evaluation of
generative augmentation for coastal water-level residual forecasting,
organised as five studies (A: regional/architectural/severity effects;
B: corrected generator fidelity on 70 frozen checkpoints; C: matched
fidelity–utility matrix; D: budget-matched augmentation controls,
utility-aware selection and stronger baselines; E: corrected seed
robustness). The claimed contribution is an evaluation-and-selection
protocol, not a new architecture.

**Q1. Is the paper genuinely a Scientific Machine Learning contribution?**
Borderline but yes, with reframing risk. The scientific content is the
*characterisation* of when a SciML training practice (generative
augmentation) works — the 6/6 Bonferroni split, the severity gradient, the
fidelity–utility dissociation quantified on both sides. That is SciML in
the same sense as benchmark/evaluation papers in the NeurIPS Datasets &
Benchmarks track. The risk is that a reader expects a method paper: the
title's "When Synthetic Data Helps" delivers a *decision procedure*, not a
model. The abstract and conclusion state this honestly; the intro's
contribution list should lead with the protocol, not the census.
**MAJOR (positioning, fixable in text).**

**Q2. Does utility-aware selection provide anything beyond standard
validation-based model selection?** As statistics: no. The rule is argmin
of 2021 validation all-window MAE — textbook model selection. What is
beyond-standard is (i) the object being selected (augmentation *policy*,
including "no augmentation", rather than hyper-parameters), (ii) the exact
budget matching that makes the comparison interpretable, and (iii) the
quantified failure mode (US Gulf ds42 regret +0.0170 m) that a demo paper
would have hidden. The paper must not oversell this as a novel algorithm;
at present §8.1 calls it "deliberately minimal", which is the right
register. **MINOR (keep current framing; do not strengthen).**

**Q3. Does the small 2024 event count undermine the method claim?** The
event-level fidelity claim is already self-limited (INCONCLUSIVE_SMALL_N at
2–3 events/region, rule n<10). The *method* claim (selection near-oracle
9/10) rests on 10 region–seed cells — the regret diagnostic is descriptive
with no uncertainty attached, and one cell fails. With 6–15 EP-0 units per
region–seed cell in Study D, a single unit can move a regret. The claim as
written ("near-oracle in 9 of 10") is factually accurate but the paper
should state the unit counts and that regrets carry no CI.
**MAJOR (disclosure, fixable).**

**Q9. What is actually generalizable beyond coastal water-level
forecasting?** The transferable content is the checklist: event-level
pairing, matched augmentation budgets, declared testing families,
checkpoint-level numerical acceptance separated from fidelity acceptance,
validation-only policy selection with a published failure mode. The paper
says this in the conclusion ("we claim a protocol for deciding, region by
region"). It must resist any implication that the *effects* (which regions
benefit) generalize — they explicitly do not. **MINOR.**

**Reviewer 1 issues.**
- R1-1 (MAJOR): Study D/E regret diagnostics carry no uncertainty and the
  per-cell unit basis is not stated in §7/§8 — see editorial consolidation.
- R1-2 (MINOR): abstract is very dense (≈450 words); consider trimming.
- R1-3 (MINOR): "five studies" framing is unusual for the venue; a
  schematic of study dependencies would help readers.

---

## Reviewer 2 — Generative Modeling Researcher

**Q (fidelity gates at fixed budget).** The seven-family benchmark gives
every family ten epochs, batch 256, zero search. The paper is exemplary in
refusing family-level verdicts (E30, §S2). But two downstream studies then
use a *different* generator recipe without saying so loudly enough: the P3
generators (seeds 2/3/5) are trained with **2 epochs** ("A3-faithful",
per `p3_seed_robustness_25pct_corrected.json` → `new_checkpoints[*].
epochs = 2`, `generator_recipe`), and the Study D FM arm consumes **only
generator seed 42** (P2 generator-seed audit: "P2 consumed ONLY generator
seed 42 … seed 99 exists as a frozen checkpoint but was never consumed
downstream"). A reader of §7/§8 cannot currently tell (a) which generator
seed produced the S3fm25 arm in the 50 matched cells, or (b) that the seed
panel of Study E mixes a benchmark-recipe seed-42 reference with 2-epoch
new seeds. Direction-robustness across seeds is still valid evidence, but
magnitude comparability between the seed-42 reference and the new seeds is
recipe-confounded. **CRITICAL (disclosure) — must fix before readiness.**

**Q (are generator-seed comparisons now fully matched?)** Budget matching
is now exact and audited (S3fm25 constructor reused; +17,492/+12,609
windows asserted). What is *not* fully matched: the seed-42 reference
checkpoint and the new seeds differ in training epochs (2 vs the
benchmark's 10 — the 2-epoch choice is defensible as A3-faithful since the
downstream A3 predictions came from that lineage, but it must be stated);
and Study D's FM arm is single-generator-seed, so its 6/10 "FM selected"
count inherits whatever seed-42 idiosyncrasies Study A documents (NY Bight
sign flips by generator seed). **MAJOR** (after the CRITICAL disclosure
above is fixed, downgrade to this).

**Q (does the fidelity–utility claim survive statistical scrutiny?)** The
Study C design is honest about its weakness (Spearman ρ over five regions
is barely a rank correlation; 27 "sign-inconsistent" verdicts over
n=5 associations are fragile to one region flipping). The verdict taxonomy
(SIGN_INCONSISTENT / INCONCLUSIVE_SMALL_N / SIGN_CONSISTENT_DESCRIPTIVE)
is declared in the artifact, not post-hoc, and the six survivors are
correctly capped at |ρ|≤0.18 "descriptive only". What does NOT survive
scrutiny is any reading of "fidelity does not predict utility" as a
*positive* finding — it is a failure to find, on one 15-metric panel, one
generator family, n=5 regions. The paper mostly says this (§5.2 last
paragraph); the abstract's "do not reliably establish" is correctly
scoped. **MAJOR (keep scoped; one sentence in §5.2 already does the
work — verify no other paragraph drifts).**

**Q (checkpoint acceptance vs fidelity acceptance).** The 67/70
COMPATIBLE split with the three NaN reproductions matching the historical
Wave 3.0 cells exactly is the strongest single piece of engineering
evidence in the paper. No issue.

**Reviewer 2 issues.**
- R2-1 (CRITICAL): undisclosed in §7 that the FM arm uses generator seed
  42 only; undisclosed in §8 that new seeds use a 2-epoch A3-faithful
  recipe. Fix both.
- R2-2 (MAJOR): Study E mixes recipe-vintages across seeds (2-epoch new
  seeds vs benchmark-recipe seed-42 reference); state it and note the
  variance decomposition is therefore a conservative *upper* bound on
  generator-seed variance only if recipe variance were zero — actually the
  opposite: recipe homogeneity across the three new seeds supports the
  decomposition, but the reference is not recipe-identical. One sentence
  required.
- R2-3 (MINOR): Diffusion-TS residual-space reconstruction (tide
  subtraction) is well disclosed; consider a table footnote pointing from
  Table 2 (datum audit) region order to the fidelity figure region order.

---

## Reviewer 3 — Statistical Methodology

**Q (fidelity–utility under scrutiny)** — see R2; my addition: the 60
associations are not 60 independent tests (the 15 metric summaries are
correlated within stratum, and the 4 endpoint deltas are correlated within
pair), so the 27/27/6 split must not be read as a multiplicity-corrected
family. The paper declares no correction for Study C — correct choice for
a descriptive matrix, but §5.2 should say explicitly that no multiplicity
correction applies because no inferential claim is made. **MINOR.**

**Q (storm-group clustering).** Inconsistent granularity across studies:
Study A's cluster-block null groups at the **168 h** declustering gap
(main text §6.3), while Study E's storm-group CIs use **48 h**
single-linkage union-find (artifact `storm_group_rule.gap_hours = 48.0`),
and the historical physics re-analysis used 168 h with a 336 h
sensitivity check. The 48 h rule in Study E is *more* conservative than
per-unit inference but *less* conservative than 168 h grouping. The paper
states the rule but never explains why it differs from Study A's.
**MAJOR (one-paragraph justification required; the defensible reason is
that Study E's two regions have 13/8 groups at 48 h and far fewer at
168 h, starving the bootstrap — verify and state the counts at 168 h).**

**Q (regret without uncertainty)** — concur with R1-1. Additionally: the
9/10 near-oracle claim pools two downstream seeds per region; the two
cells of a region share the same validation series and overlapping events,
so "9 of 10 independent successes" overstates independence — call them
"region–seed cells", as the paper does, and never "9 of 10 regions".
Check: abstract says "9 of 10 region–seed cells" — correct. **MINOR.**

**Q (is the retrospective test set overused?)** Yes, and the paper admits
it, but the admission deserves sharper language: the 2022–2024 test years
informed split design and threshold conventions in earlier waves, *and*
Studies D/E additionally evaluate the **2024 test year only** (the P2/P3
artifacts score the "primary-2024 event structure": 13/15/11/6/8 EP-0
units, 53 total). Nothing in §7/§8 currently tells the reader that the
selection study's headline endpoint is the single 2024 year, not the
2022–2024 span of Study A. A reviewer comparing Table 3 (units 40/51/37/
20/32) with Table 4 (13 units in Charleston) will notice the mismatch and
currently finds no explanation. **CRITICAL (disclosure) — must fix.**

**Multiplicity audit.** Families are declared and disjoint (20/10/20/26 +
descriptive regret); no family is pooled; the Bonferroni double-correction
defect (E39) is fixed and regression-tested. No issue beyond the above.

**Reviewer 3 issues.**
- R3-1 (CRITICAL): 2024-only test basis of Studies D/E not stated in the
  manuscript.
- R3-2 (MAJOR): 48 h vs 168 h storm-group granularity inconsistency
  unjustified.
- R3-3 (MINOR): state that Study C carries no multiplicity correction by
  design.
- R3-4 (MINOR): give the unit counts (13/15/11/6/8) in §7 design and table
  caption.

---

## Reviewer 4 — Time-Series Forecasting Researcher

**Q (are improved GRU results meaningful when ridge is stronger in
Charleston?)** This is the paper's best self-audit and its sharpest open
flap. Ridge beats the GRU anchor by 0.0227 m in Charleston; the FM benefit
on the GRU is 0.0063–0.0228 m. So in Charleston the entire augmentation
programme has not yet closed the gap to a linear model — the paper says
exactly this (§7.3), which I applaud. But the obvious follow-up is then:
*why is augmentation not evaluated on the ridge?* Answers available in the
design: augmentation arms are defined for stochastic forecasters
(synthetic windows enter SGD training), ridge has no sampling mechanism
through which appended windows act except as extra rows — which the exact
budget rule handles trivially and where augmentation is known to be a
no-op for ordinary least squares at fixed regularisation. That reasoning
is *implicit* at best. One sentence making it explicit (augmentation is
defined on the stochastic training pipeline; row-appending with fixed
regularisation cannot change a ridge fit's *distribution*, only its
already-fixed solution) would close the strongest reviewer objection.
**MAJOR (fixable in text; no new experiments required).**

**Q (does the small event count undermine the method claim?)** For
forecasting practice: 6–15 units per region–seed cell in Study D is
smaller than Study A's 20–51. The paper should say whether Study E's CIs
survive at the Study-A unit basis — it cannot (2024-only), and it should
admit that the corrected seed-robustness evidence is the *narrower* claim
relative to Study A. **MAJOR (same root cause as R3-1).**

**Q (endpoint semantics).** EP-0 spans are peak-free for most of their
length (6–29% contain the peak); the paper is unusually honest here. The
selection criterion (validation all-window) vs headline (test event-span)
divergence is declared and regret-quantified. The remaining trap: a reader
could quote "regret ≤0.0024 m" as if validation selection were verified
for *peak* forecasting; EP-2/EP-3 companions exist in the artifact and a
pointer to them would help. **MINOR.**

**Q (baseline seed variance).** A0 seed spread (up to 25% historical) is
handled by per-unit seed-averaging; Studies D/E report both downstream
seeds separately — adequate.

**Reviewer 4 issues.**
- R4-1 (MAJOR): state why augmentation is not defined for the ridge
  baseline.
- R4-2 (MAJOR): same 2024-only disclosure as R3-1 (from the forecasting
  side: the selection claim is validated on one test year).
- R4-3 (MINOR): point to EP-2/EP-3 companion endpoints in the artifact.

---

## Reviewer 5 — Coastal Science / Physical Oceanography

**Q (are the regional differences caused by target scaling, datum
conventions or training instability?)** The datum audit (Table 2) is the
right response and rare in this literature: Thames' train-q95 of 3.911 m
is dominated by the uncalibrated FES2022 grid transfer (+3.105 m mean
offset), not by 8× storm variability. Two residual concerns. First, Study
A's cross-region comparison is in *relative percent* of regional A0 MAE —
Southeast Australia's −3.02% is 0.0023 m in absolute terms (A0 0.076 m)
while Thames' +4.31% is 0.010 m (A0 0.229 m); the "6/6 split" is a
statement about relative error that mixes regimes whose absolute
variance differs by 5×. The paper flags cross-region absolute
incomparability, but a sentence noting that the *percent* scale is also
regime-dependent would inoculate it. **MAJOR.** Second, training
instability as an alternative explanation is bounded by the paper's own
evidence (direction-robustness across 4 generator seeds × 2 downstream
seeds in Study E; the harm is not a seed artefact), but only for two
regions and one family — the honest scope, correctly stated.

**Q (physical interpretation).** The macrotidal/microtidal reading
(§9.4) is presented as "straightforward but not established" with the
N=5 correlation caveat — good. The 24.7% NaN Thames record is disclosed
and correctly implicated in the generator fit. The FES2022-no-future-
uncertainty point (deterministic tide, archival release) means the
"residual" here is not the operationally-forecastable surge in real time;
the paper's non-operational disclaimer covers it, but the *physical*
point — that part of the "residual" at Thames includes
tide–surge interaction and mean sea-level anomalies that an operational
chain would handle differently — is worth one sentence in §9.4.
**MINOR.**

**Q (coastal specificity of the census).** POT with per-calendar-year q95
over that year's own residuals is unconventional (annual maxima samples
or fixed thresholds are the norm); the paper labels it "a retrospective
evaluation definition" and keeps train-only thresholds for tail metrics —
the separation is correct, but a coastal reviewer will ask whether the
q95 POT cohort is stable year to year (a low-q95 year inflates unit
counts). No sensitivity is reported for the threshold choice itself (the
matching-rule sensitivity is). **MINOR-to-MAJOR (a one-line
acknowledgment suffices; a full declustering/threshold sensitivity study
is beyond scope).**

**Reviewer 5 issues.**
- R5-1 (MAJOR): note that relative-percent effect sizes are
  regime-dependent (variance differs 5× across regions).
- R5-2 (MINOR): tide–surge interaction / mean-state note for Thames.
- R5-3 (MINOR): acknowledge q95 threshold-choice sensitivity as untested
  (matching-rule sensitivity is tested; threshold sensitivity is not).

---

# Consolidated Editorial Assessment

| ID | Source | Issue | Severity | Action required |
|---|---|---|---|---|
| X1 | R2, R3, R4 | Studies D/E evaluate the **2024 test year only** (primary-2024 event structure; EP-0 units 13/15/11/6/8, 53 total) and the manuscript does not say so | **CRITICAL** | State the 2024-only basis in §7 design, Table 4/5 captions and §8.3 scope; add one sentence to the abstract's Study D/E clauses |
| X2 | R2 | Study D's S3fm25 arm consumed **generator seed 42 only** (P2 audit); Study E's new seeds use a **2-epoch A3-faithful recipe** — neither disclosed | **CRITICAL** | Disclose both in §7 design and §8.3 corrected-design paragraph; note recipe vintage of the seed-42 reference |
| X3 | R3 | Storm-group granularity inconsistency: Study A 168 h vs Study E 48 h, unjustified | MAJOR | Add justification paragraph in §8.3 (group counts at both granularities) |
| X4 | R1, R3 | Regret diagnostic has no uncertainty; per-cell unit basis unstated | MAJOR | Add unit counts + "descriptive, no CI" statement (partly overlaps X1) |
| X5 | R4 | Why augmentation is not evaluated on the ridge baseline left implicit | MAJOR | One-sentence design rationale in §7.3 |
| X6 | R5 | Relative-percent effect sizes are regime-dependent | MAJOR | One sentence in §6.1 or §9.4 |
| X7 | R2 | Study C has no multiplicity correction — say so explicitly | MINOR | One clause in §5.2 |
| X8 | R1 | Abstract density; study-dependency schematic | MINOR | Optional, not blocking |
| X9 | R4 | Pointer to EP-2/EP-3 companions | MINOR | Optional |
| X10 | R5 | Tide–surge interaction note; q95 threshold-sensitivity acknowledgment | MINOR | Optional, recommended |

**Editorial decision: MAJOR REVISION — no CRITICAL integrity failure in
the artifacts themselves; both CRITICAL items are *disclosure* failures in
the manuscript, fixable without any new experiment, retraining, or
artifact change.** The underlying numbers are artifact-traceable and
correct; the manuscript under-describes two design facts (test-year basis;
generator-seed/recipe coverage) that a careful reader would otherwise
discover from the artifacts and could mistake for concealment. Both must
be fixed before P7 can declare submission readiness.

**Post-fix classification (forecast):** with X1–X6 applied, no remaining
CRITICAL; remaining MAJORs convert to disclosed limitations. The
methodological-contribution claim (evaluation-and-selection protocol) is
supported; no claim of universal benefit, family superiority, prospective
validation or operational forecasting is made anywhere in the manuscript —
verified by all five reviewers.

**Reminder.** These simulated reviews do not constitute peer-review
acceptance, and the fixed manuscript has not been reviewed by any external
party or journal.
