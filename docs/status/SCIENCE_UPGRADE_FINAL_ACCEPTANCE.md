# SCIENCE UPGRADE — FINAL ACCEPTANCE
**Date**: 2026-12-04
**Final revision**: commit `268e79f` + P7 fixes (this commit) on branch
`trae/global-data-generative-research-20261031` (PR #23 stays OPEN + DRAFT;
never merged per mandate)
**Scope**: P3.1 protocol repair → P5 manuscript rebuild → P6 simulated
adversarial peer review → P7 final acceptance.

---

## Test results

- **Full self-hosted suite at the final revision: 416 passed, 0 failed**
  (`python3 -m pytest tests/ -q`, 67.6 s, CPU-only).
- Scientific regression tests included: event-set arithmetic, paired-stats
  machinery, Bonferroni rule (E39 regression tests), target-semantics
  contract, physics causality, P0.5 robustness audit (13 tests),
  wave27 model fixes, checkpoint validator (14 tests), P3.1 gate tests.

## Manuscript numerical verification (P7)

> **P2 addendum (2026-12-05, count correction).** The original P7 record
> stated "72 spot-checks" while the listed category counts below sum to
> 86. The P7 verification ran as an ad-hoc inline script whose executed
> assertion count was never persisted, so the true number could not be
> reconstructed from the transcript; the count was a transcription error
> and is not silently rewritten here. The verification has been replaced
> by a permanent, traceable script — `scripts/verify_manuscript_numbers.py`
> — which executes **116 assertions** (families: A=15, B=2, C=5,
> census=2, D=20, datum=10, E=13, E-sensitivity=8, FM-gate=9,
> manuscript-consistency=20, stronger-baselines=12) and is wired into the
> test suite via `tests/test_manuscript_consistency.py`. All 116 pass at
> the final pre-submission revision. The original category table is
> preserved below for traceability; its per-family contents are superseded
> by the script's family structure.

72 spot-checks of every headline number in the manuscript against the
immutable artifacts, all passing:

| Claim family | Artifact | Checks |
|---|---|---|
| Study A: 12/20 survivors (6+6), per-cell deltas, A0 MAE, unit counts 40/51/37/20/32 | `wave30_expanded_five_region.json` | 27 |
| Study B: 70 ckpts = 67 COMPATIBLE + 3 INCOMPATIBLE_NAN_OUTPUT | `p1_generator_fidelity_corrected.json` | 2 |
| Study C: 120 pairs, 60 associations = 27/27/6 | `p1_fidelity_utility_matrix.json` | 3 |
| Study D: 50 cells, FM selected 6/10, Gulf ds42 regret +0.0170 m (sel S3fm25 / best S0), max other regret 0.0024 m, per-cell EP-0 values, units 13/15/11/6/8 | `p2_utility_selection.json` | 12 |
| Stronger baselines: persistence/ridge/LightGBM/A0 per region, ridge deltas +0.0227 / −0.0259 | `p2_stronger_baselines.json` | 8 |
| Study E: seeds {42,2,3,5}, 6/6 direction-consistent per region, deltas −0.0063..−0.0228 / +0.0064..+0.0113, **5/6 significant per region**, variance decomposition, storm groups 13/8, worst unit-vs-storm CI disagreement 0.0012/0.0006 m | `p3_seed_robustness_25pct_corrected.json` | 18 |
| Datum audit: mean offsets, train q95, demeaned SD, FES2022 uncalibrated flag | `p5_4_target_datum_audit.json` | 15 |
| Census union 679 | `wave27_event_set_audit.json` | 1 |

**Two manuscript errors were caught and fixed during P7 verification:**
1. Thames Study E significance: manuscript claimed all six new-cell CIs
   exclude zero; artifact shows **5/6** (GS3/ds42 CI [−0.0016, +0.0158]).
   Fixed in §8.3, conclusion, and CLAIMS_LEDGER E47.
2. Storm-group vs unit CI agreement: claimed "<0.0005 m"; artifact max is
   **0.0012 m** (Charleston GS5/ds99). Fixed to "≤0.0012 m, exclude zero in
   the same cells" in §8.3 (design + bullets) and Figure 7 caption.
3. Gulf train-q95 displayed 0.524; artifact value 0.5235 rounds to
   0.523 (Python round-half-even). Table 2 and ledger corrected.

## Compilation and page-level inspection

- `paper/main.pdf`: **31 pages**, 0 undefined references, 0 unresolved
  `??`, 7 figures + 5 tables, every page inspected programmatically
  (pymupdf) with key pages (title, tables 4–5, figures 6–7) additionally
  rendered and visually verified.
- `paper/supplementary.pdf`: **13 pages**, 23-entry TOC, 0 undefined
  references, 0 `??`, 6 figures + 3 tables, same inspection.
- All figures script-generated from immutable artifacts
  (`FIGURE_REGISTRY.md` M1–M7, S1–S6); `make_p5_figures.py` regenerated
  from corrected artifacts 2026-12-04.

## Integrity checks

- Artifact SHA256 references recorded in artifacts and SI §S1/S8; new
  Study-E checkpoints SHA256-recorded per seed (`provenance.new_checkpoints`).
- Budgets: P2 exact 25% (`+17,492` Charleston / `+12,609` Thames asserted
  per fit); P3.1 four generator seeds with zero extra training beyond the
  pre-declared 3 (seed 42 imported by reference); no 2025/2026 data used.
- Statistical conventions: declared families only (20/10/20 + descriptive);
  sign-flip exact/MC with resolution floors; unit-bootstrap CIs;
  storm-group cluster CIs; no family pooling.
- Citations: `references.bib` 40 Crossref/arXiv-verified entries (E35);
  0 unresolved citations in either PDF.
- Event counts/splits: 679 = 634 POT + 73 TC − 28 matched; expanded split
  52,441/8,593/26,137 (gap-free US) and 35,832/7,693/19,863 (Thames);
  168 h embargo verified per region.

## Acceptance classes

**A. Engineering acceptance — PASS.** Suite 416/416 green at the final
revision; both PDFs compile cleanly and pass page-level inspection; all
figures trace to scripts and artifacts; GPU0 unused; heavy jobs serial.

**B. Scientific integrity acceptance — PASS.** Every manuscript number
traces to an immutable artifact (116-check persisted verification above;
supersedes the original P7 "72-check" transcription, see the P2 addendum);
the two
P7-caught manuscript errors were over-claims in prose, not artifact
discrepancies, and were fixed. Withdrawals are recorded, not deleted
(historical 100%-budget claim, E26 pre-fix runs, 707 census, Charleston
5/48). Provenance gaps are closed (P2 `--regions` commit `1024a12`;
P2 generator-seed audit embedded in the P3 artifact).

**C. Methodological contribution acceptance — PASS with declared scope.**
The contribution is an event-aware, budget-matched, validation-driven
evaluation-and-selection protocol with a quantified failure mode — not a
new architecture, not a universal-benefit claim, not prospective
validation. P6 simulated adversarial review (2 CRITICAL + 4 MAJOR
disclosure findings) confirmed all CRITICALs were manuscript-disclosure
gaps, now fixed; artifacts required no change.

**D. Journal submission readiness — READY (Owner-gated).** Manuscript,
supplement, cover-letter draft (`paper/submission/COVER_LETTER_MLST.md`),
reproducibility instructions (SI §S8) complete. Submission itself is an
Owner-only action and is **not** performed. Simulated reviews are **not**
external peer-review acceptance.

## Final paths

- `paper/main.pdf` (31 pp)
- `paper/supplementary.pdf` (13 pp)
- `docs/reviews/AI_FOR_SCIENCE_PEER_REVIEW.md`
- `docs/audits/P3_1_PROTOCOL_REPAIR.md`
- `paper/CLAIMS_LEDGER.md` (E6–E51), `paper/FIGURE_REGISTRY.md`
- `paper/submission/COVER_LETTER_MLST.md`
- `docs/status/FINAL_OWNER_SUMMARY.md`

## Major scientific conclusions

1. Augmentation effects on event-span error are region- and
   architecture-dependent: 12/20 pre-specified contrasts survive
   Bonferroni, splitting exactly 6 beneficial / 6 harmful; heterogeneity
   is a tested finding (0/1e5 cluster-block exceedances); effects
   attenuate at high severity.
2. Fidelity ≠ utility: 67/70 checkpoint acceptance is numerical, event
   fidelity is inconclusive at 2024 counts, and 60 matched rank
   associations give 27 sign-inconsistent / 27 inconclusive / 6 weak.
3. Validation-only selection of augmentation policy is near-oracle in
   9/10 region–seed cells (regret ≤0.0024 m) with one instructive failure
   (US Gulf, +0.0170 m); stronger baselines show the anchor choice can
   dominate the augmentation choice (ridge > GRU in Charleston by
   0.0227 m).
4. With the budget defect repaired: Charleston benefit direction-robust
   (8/8 cells), Thames harm direction-robust and magnitude-stable (8/8,
   5/6 new-cell CIs excluding zero); downstream-initialisation variance
   dominates generator-seed variance where augmentation helps.
5. The historical 100%-budget Thames claim (~+0.059 m) is withdrawn —
   the corrected harm is +0.0064..+0.0113 m.

## Remaining limitations (owner-relevant)

Retrospective test (2022–2024 partially informed earlier waves); Studies
D/E evaluate the 2024 test year only (53 units); one generator family and
two regions in the seed-robustness design; event-level fidelity
inconclusive at 2024 counts; FES2022 uncalibrated (Thames offset +3.1 m);
no threshold-choice sensitivity study; ridge/GRU anchor asymmetry bounds
practical meaning of gains; simulated reviews are not external acceptance.

## Owner-only decisions (not executed)

- Submit to MLST (cover letter drafted; submission NOT performed).
- Merge PR #23 (stays OPEN + DRAFT per mandate).
- Any prospective/confirmatory data collection beyond 2024.
