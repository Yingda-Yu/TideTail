# MLST FINAL SUBMISSION PACKAGE — TideTail

Date: 2026-12-06. Branch: `trae/global-data-generative-research-20261031`
(baseline HEAD `23da694`; final SHA recorded at push). PR #23 remains
**OPEN + DRAFT**. **Submission status: NOT SUBMITTED** — preparation only;
all owner-only decisions are collected in
`docs/status/OWNER_SUBMISSION_CHECKLIST.md`.

## 1. Deliverables

| Artifact | Path | Status |
|---|---|---|
| Main manuscript PDF | `paper/main.pdf` | 30 pp, 12 pt, 0 undefined refs, 7 vector figures, references p.27 |
| Supplementary PDF | `paper/supplementary.pdf` | 16 pp, 12 pt, 0 undefined refs, new §S8 (relocated material) |
| Cover letter | `paper/submission/COVER_LETTER_MLST.md` | complete except OWNER CONFIRMATION REQUIRED fields |
| Final package report | `docs/status/MLST_FINAL_SUBMISSION_PACKAGE.md` | this file |
| Owner checklist | `docs/status/OWNER_SUBMISSION_CHECKLIST.md` | all owner fields placeholders |
| Release audit | `docs/status/REPRO_RELEASE_AUDIT.md` | secrets CLEAN; data-access table; Zenodo/DOI workflow prepared |
| Claims ledger | `paper/CLAIMS_LEDGER.md` | E6–E55 unchanged (no new claims this wave) |

## 2. P0 — Manuscript compression (10,405 → ≤8,500) — DONE

- Method: LaTeX-stripped word count (comments, floats, labels/refs/cites,
  markup removed; abstract included; figures/tables/bibliography
  excluded). Baseline under the stricter rendered-text counter: 11,368.
- **Final count: 8,187 words (abstract 285 + body 7,902) after the Wave 3.3
  editorial rewrite — ≤8,500 and within the 7,800–8,200 safety target.
  (Pre-rewrite record: 8,496 / 299 / 8,197.)**
- Per-section final counts: intro 744, related 535, protocol 954, method
  795, fidelity 878, regional 921, matched 808, selection 999, discussion
  1025, conclusion 552.
- Preserved: five-region findings, all statistical qualifications, all
  negative results, utility-aware selection, corrected P3.1 seed results,
  datum + event-independence limitations (all ten limitation items kept).
- Moved to supplementary (new **§S8 "Material relocated from the main
  text"**): fidelity metric-panel enumeration, frozen-split window counts
  and embargo internals, census merge-rule sensitivity (τ=24/48/72 h),
  window-integrity checks.
- No important limitation was removed. The historical-gate provenance
  sentence and secondary Flow-Matching citations (tong2024improving,
  albergo2025stochastic) were trimmed; all remaining citations resolve.

## 3. P1 — Reproducibility package — DONE (release candidate ready)

- Secrets audit: `git log -p --all` + worktree scans — **no credentials**;
  no `.env`/`.cdsapirc` tracked.
- Restricted material: **none** in repo. Raw gauge records, FES2022, ERA5
  NOT committed (licence-restricted; see data-access table). The 6 `.pt`
  files in `data/checkpoints/p3_new/` are owner-trained Study E generator
  checkpoints (132 KB each, no third-party IP), committed deliberately for
  exact reproduction; manuscript wording corrected accordingly.
- Data-access table (source / licence / redistribution / reproduction
  alternative): `REPRO_RELEASE_AUDIT.md` §4.
- Zenodo + DOI workflow: prepared, step-by-step, **NOT published**
  (`REPRO_RELEASE_AUDIT.md` §5) — owner approval required.

## 4. P2 — Author/declaration preparation — DONE

`OWNER_SUBMISSION_CHECKLIST.md` covers authors/order, affiliations,
corresponding author + email, ORCID per author, funding, competing
interests, per-author approval, suggested/excluded reviewers, OA licence,
data & code availability, DOI/repository URL — every unverified field is
an explicit `OWNER CONFIRMATION REQUIRED` placeholder. No declaration was
invented; the cover letter's approval/COI sentences remain unverified
placeholders.

## 5. P3 — MLST formatting compliance — PASS

Verified 2026-12-06 from official IOP Publishing Support pages:
- Article length: research papers "normally not more than 8,500 words" →
  **8,187** after the Wave 3.3 editorial rewrite (abstract 285 + body
  7,902; the conventional stripped counter reads lower).
- Abstract: ≤300 words → **285**.
- Reviewer-readable formatting: documentclass 12 pt on main + supplementary;
  12.0 pt body spans verified in both PDFs (pymupdf font inspection).
- Figures/tables: embedded (IOP-preferred); 7 vector figures included
  after the Wave 3.3 redesign (framework, five-region study design,
  20-contrast forest, architecture×severity×seed, 70-checkpoint fidelity
  matrix, fidelity–utility, validation-based selection — see
  `paper/FIGURE_REGISTRY.md` for the artifact provenance of each);
  tables readable at \small/\scriptsize.
- References: consistent author–year (plainnat + references.bib), no
  undefined citations.
- Data availability + Code availability statements: present in main.tex;
  do not assert public availability of restricted datasets; owner-trained
  checkpoints disclosed.
- Supplementary: separate 12 pt PDF, self-contained, repro commands §S9.

## 6. P4 — Final quality gate — PASS

| Check | Result |
|---|---|
| Numerical assertions (`scripts/verify_manuscript_numbers.py`) | **116/116 PASS** |
| Full test suite (`pytest -q`) | **427 passed** (8 warnings) in 193 s |
| CI lint (`ruff check src tests`) | **All checks passed** (fixed pre-existing SIM222 in test helper) |
| Manuscript consistency tests (`tests/test_manuscript_consistency.py`) | 11 passed |
| LaTeX build | main.pdf + supplementary.pdf build clean; **0 undefined references**, 0 `??` on any page |
| Page-level PDF inspection (pymupdf, all pages) | no broken refs; 12 pt body confirmed; references resolve; both documents end cleanly |
| Citation/figure/numerical spot checks | 7/7 figures included; pinned claim strings intact |

## 7. Contradiction fixes carried into this package (from previous patch)

S1u25 = uniform random duplication with replacement; FM fidelity gate
scoped ("never REJECTED in the moderate-tail stratum"; extreme 7
INCONCLUSIVE / 3 REJECTED); ridge-augmentation "not evaluated" limitation
(closed-form argument removed); S2n25 SEA ds42 worst cell (0.0624) stated;
storm-group caveat: 48 h/168 h merge **no** units, only 336 h merges
(9/5 clusters), direction-only inference. All guarded by the M-family of
the 116-assertion script.

## 8. What the Owner must supply before submission

See `OWNER_SUBMISSION_CHECKLIST.md` §11: author/affiliation/ORCID fields,
funding, competing interests, per-author approvals, reviewers, OA licence,
Zenodo deposit decision, final PDF page-through, cover-letter approval.
**The agent will not submit, will not merge PR #23, and will not publish
the Zenodo deposit.**
