# MLST Submission Preflight — TideTail

Date: 2026-12-05
Branch: `trae/global-data-generative-research-20261031` (PR #23 — kept **OPEN + DRAFT**, not merged)
Final commit SHA: see "Push record" at the bottom (filled at push time).
Target journal: Machine Learning: Science and Technology (IOP Publishing, ISSN 2632-2153).

## Status matrix

| # | Dimension | Status | Basis |
|---|---|---|---|
| 1 | Scientific integrity | **PASS** | All four verified manuscript/artifact contradictions corrected (see "Corrected contradictions"); corrected claims pinned by tests; no blanket non-rejection, no false ranking, no unsupported mathematics remains in the manuscript. |
| 2 | Experimental reproducibility | **LIMITED** | Suite **427/427 green** (416 previous + 11 new manuscript-consistency tests); persisted numerical verification **116/116 PASS** (`scripts/verify_manuscript_numbers.py`). LIMITED because: raw gauge records are not redistributable (third-party licences), no external archive DOI exists yet, and a full reproduction requires re-obtaining licensed raw data. All derived artifacts, predictions, scripts and provenance (SHA256 per artifact) are public. |
| 3 | Publisher formatting compliance | **PASS (with documented length justification)** | 12 pt documentclass (IOP asks ≥12 pt); abstract **283 words** (IOP hard limit 300); figures/tables embedded and vector-PDF; both PDFs compile with 0 undefined references and 0 `??`. Main text **10,405 words** exceeds the 8,500-word research-paper guideline — justification documented below (IOP policy explicitly permits over-length "provided the length is clearly justified by the scientific content"). |
| 4 | Data and code availability | **READY (statements final) / OWNER ACTION (DOI)** | Formal Data Availability + Code Availability statements added to main.tex. Repository `https://github.com/Yingda-Yu/TideTail` verified **public** (`gh api repos/Yingda-Yu/TideTail` → `private: false`). No restricted dataset or checkpoint is claimed public. Archive DOI (Zenodo or equivalent) does not exist — owner decision, requires editorial acceptance as an exception. |
| 5 | Co-author approvals and declarations | **OWNER ACTION** | Cover letters now contain explicit `[OWNER CONFIRMATION REQUIRED]` fields instead of assertions: co-author approval, competing interests, affiliations/order, corresponding author, ORCID iDs, funding + grant numbers, recommended/opposed reviewers, OA licence decision. Nothing is asserted on the authors' behalf. |
| 6 | Submission status | **NOT SUBMITTED** | No submission action performed. PR #23 remains OPEN + DRAFT. |

## 1. Corrected contradictions (P0)

Each correction is manuscript-only prose; **no artifact value was changed**. Every
corrected claim is pinned by `tests/test_manuscript_consistency.py` and
`scripts/verify_manuscript_numbers.py` (family `M`).

1. **S1u25 definition** — Implementation is uniform random duplication of
   training windows *with replacement* (`rng.integers(0, n, k)`, provenance
   criterion `"uniform random duplication"`), not balanced extreme
   oversampling / `WeightedRandomSampler`. Corrected in Methods §4.4 and the
   Study D strategy list (§7.1). S1e25 remains the separate extreme-only
   oversampling strategy (unchanged).
2. **Flow Matching fidelity-gate wording** — The blanket claim "never
   REJECTED by the fidelity gate in any wave" and "extreme pools INCONCLUSIVE
   everywhere" contradicted the corrected stratified artifact
   (`p1_generator_fidelity_corrected.json`): extreme pools = **7 INCONCLUSIVE
   / 3 REJECTED** per FM family; background pools = 9 INCONCLUSIVE / 1
   REJECTED (US Gulf cell); moderate-tail = 10/10 INCONCLUSIVE. §5.1 text +
   Figure 2 caption + §9.1 now state the corrected split and distinguish
   (i) historical gate results (FM never rejected there), (ii) the corrected
   P1 stratified results (3 extreme cells REJECTED), and (iii) event-level
   INCONCLUSIVE_SMALL_N. The scoped statement that survives is "never
   REJECTED in the moderate-tail stratum".
3. **Ridge-regression argument** — The claim that appending observations to
   a ridge fit "merely moves along its closed form" is mathematically
   unsupported (appending rows changes X'X and X'y and can alter the
   predictor). Removed; replaced by the factual limitation that **ridge
   augmentation was not evaluated in this study**, with no speculation about
   whether it would help or harm. No new ridge experiments run.
4. **S2n25 ranking** — "S2n25 is never the best and never the worst" was
   FALSE: southeast_australia ds42 S2n25 EP-0 = **0.0624 m** is the worst of
   five strategies. §7.2 corrected; a full per-cell best/worst audit against
   `p2_utility_selection.json` confirmed every remaining categorical claim
   (S2n25 never best: true; per-cell bests: FM 7/10, S0 1, S1u25 1, S1e25 1;
   worsts: S3fm25 2×Thames, S1e25 4, S1u25 2, S2n25 1, S0 1) and Table 4 bold
   marks are correct.

## 2. Storm clustering reassessment (P1)

At the artifact-declared 48 h rule the single-linkage grouping merges **no**
units (Charleston 13 eligible units → 13 groups; Thames 8 → 8): the "storm-group
CI" in the P3.1 artifact was a re-run of the per-unit bootstrap and must not be
presented as independent cluster-robustness evidence. New sensitivity artifact
(`scripts/p1_storm_group_sensitivity.py` → `data/results/p3_storm_group_sensitivity.json`,
from **existing per-event differences only** — no training):

| Rule | Charleston groups | Thames groups | merged? |
|---|---|---|---|
| 48 h | 13 | 8 | none |
| 168 h | 13 | 8 | none |
| 336 h | 9 | 5 | yes (4 / 3 units merged) |

At 336 h (the only granularity with actual merging): **all 8 cells per region
keep their sign** (direction-robustness is grouping-level stable); Charleston
CI-exclusion drops to 4/6 new cells (both GS5 cells cross zero); Thames stays
5/6 with Thames at the 5-group estimability floor (pre-declared MIN_GROUPS = 5)
→ **cluster-level inference marked direction-only**. Manuscript §3 (protocol
inference), §8 (corrected design + Result-1 bullets + Figure 7 caption) and
§9 (units-are-not-storms paragraph) updated accordingly.

## 3. Acceptance-record reconciliation (P2)

The P7 record stated "72 checks" while its listed category counts summed to
86; the inline check script was never persisted, so the true executed count
was unrecoverable. Resolution:

- Permanent, traceable script `scripts/verify_manuscript_numbers.py` —
  **116 assertions, all PASS** (families: Study A=15, checkpoints B=2,
  fidelity–utility C=5, census=2, Study D=20, datum audit=10, Study E=13,
  storm sensitivity=8, FM gate=9, manuscript-consistency=20, stronger
  baselines=12).
- New test module `tests/test_manuscript_consistency.py` (11 tests) runs every
  family under pytest and pins the persisted count in the acceptance document.
- `docs/status/SCIENCE_UPGRADE_FINAL_ACCEPTANCE.md` carries a **P2 addendum**
  correcting the count; the original table is preserved below the addendum for
  traceability (not silently rewritten).

## 4. MLST author-guideline compliance (P3)

Verified against the official IOP Publishing Support pages for MLST
(retrieved 2026-12-05):

- Research papers: "normally not more than 8500 words".
- Abstract: "should not normally be more than 300 words... If you submit an
  article with an abstract longer than 300 words, we may rescind the
  manuscript".
- Readability: "please use a reasonable font size (at least 12 point) and
  line spacing"; figures/tables embedded in text; single PDF upload.

Actions taken:

- `main.tex` + `supplementary.tex`: documentclass 11pt → **12pt**. Both PDFs
  recompiled: main **36 pp**, SI **15 pp**, 0 undefined refs, 0 `??`, body
  text verified 12.0 pt via pymupdf span inspection.
- Abstract trimmed **440 → 283 words** (hard-limit compliance; no evidence
  claim removed — the dropped material is restated in the main text, e.g.
  the $10^5$-draw heterogeneity detail and the framework sentence tail).
- **Main-text word count: 10,405 words** (LaTeX-stripped count; abstract
  included; figure/table environments and references excluded). This exceeds
  the 8,500-word guideline.

**Editorial justification for main-text length (documented, per the
"clearly justified by the scientific content" allowance in IOP's own
policy):** the paper ships five pre-specified studies (A–E) across five
regions with an unusually heavy mandatory disclosure load — declared
evidence statuses, withdrawn historical claims (100%-budget seed
comparison, historical zoo), audit conventions (vertical datum, event-unit
declustering, storm-group granularity caveat with the honest 48 h/168 h
no-merge finding), and the corrected fidelity-gate classifications. These
disclosures exist because adversarial review (P6, E50) required them in the
main text; removing them would restore the very over-claims this programme
corrected. Redundancy was reduced where it was safe (abstract); further
body-text compression would remove critical scientific evidence and is
deferred to editorial judgment.

- Formal **Data availability** statement added (public repository + derived
  artifacts; raw gauge records not redistributable; FES2022 via AVISO
  licence; ERA5 via Copernicus Climate Data Store; **no archive DOI exists —
  owner decision**; Hong Kong records excluded pending licence).
- Formal **Code availability** statement added (same public repo, pinned at
  the submission commit; SHA256/commit provenance per artifact; test suite +
  persisted verification script).
- **Cover letters** (`COVER_LETTER_MLST.md`, `COVER_LETTER.md`): all
  unverified assertions ("all authors have approved", "no competing
  interests") replaced with explicit `[OWNER CONFIRMATION REQUIRED]` fields.

## 5. What the Owner must supply before submission

1. **Co-author approval** — explicit confirmation from every listed author
   (cover letter field; MLST requires authorship approval at submission).
2. **Competing interests declaration** — from all authors.
3. **Author list, order, affiliations** — confirm; add corresponding author
   name + email.
4. **ORCID iDs** for all authors (recommended by IOP).
5. **Funding + grant numbers** — must go in the Acknowledgements (IOP policy).
6. **Recommended / opposed reviewers.**
7. **Archive DOI decision** — optionally deposit a versioned repository
   snapshot (e.g. Zenodo) and cite it in the Data Availability statement;
   otherwise the current "no DOI" wording stands and the editor may need to
   accept it (exception documented).
8. **Open-access licence decision** (gold OA APC; IOP agreements).
9. **Length exception** — either accept the documented justification above
   or authorize a further bounded trim wave.

## 6. Verification record

- Full suite: `python3 -m pytest tests/ -q` → **427 passed** (65 s).
- Persisted numerical verification: `python3 scripts/verify_manuscript_numbers.py`
  → **TOTAL CHECKS EXECUTED: 116, ALL CHECKS PASS**.
- PDFs: [paper/main.pdf](computer:///data/yingda/TideTail/paper/main.pdf)
  (36 pp) and
  [paper/supplementary.pdf](computer:///data/yingda/TideTail/paper/supplementary.pdf)
  (15 pp) — compiled clean, inspected page-level with pymupdf (availability
  statements and storm caveat confirmed rendered; body font 12 pt).
- Updated records: `paper/CLAIMS_LEDGER.md` (E52–E55),
  `paper/FIGURE_REGISTRY.md`, `docs/status/SCIENCE_UPGRADE_FINAL_ACCEPTANCE.md`
  (P2 addendum).

## Push record

- Patch content commit: `3ce64cf` (parent `6cfa547`, the verified P7 HEAD).
- Final HEAD: the commit immediately following `3ce64cf` on
  `trae/global-data-generative-research-20261031` (SHA-record commit; final
  SHA reported in the delivery handoff, since a file cannot contain its own
  commit hash).
- PR #23 status: OPEN + DRAFT (unchanged). Main not merged. Nothing submitted.
