# MLST Submission Checklist — Wave 3.6

Status: **CONDITIONAL HOLD — not ready for final upload until Owner items in
§B are confirmed.** Policy evidence: `JOURNAL_POLICY_VERIFICATION.md`
(official IOP pages read 2026-12-13; 0 topics fully unverified, 7 partial on
sub-details). This checklist is operational, not a journal decision.

## A. Package contents (generated)

- [x] `main_identified.pdf` — 34 pp, identity retained.
- [x] `main_anonymous.pdf` — 34 pp, 0 identity hits in text/links/metadata.
- [x] `supplementary_identified.pdf` — 23 pp.
- [x] `supplementary_anonymous.pdf` — 23 pp, 0 identity hits.
- [x] Shared-source dual LaTeX build (no duplicated scientific text).
- [x] `AUTHOR_DECLARATIONS_DRAFT.md` — candidates only, unapproved.
- [x] `TITLE_PAGE_DRAFT.md` — **editor-only working sheet**; IOP no longer
      requires a separate title page for new submissions; enter author data
      in Step 4 of the submission form.
- [x] `COVER_LETTER_FINAL_DRAFT.md` — anonymous + editor-only variants.
- [x] `ANONYMOUS_REPRODUCIBILITY_PACKAGE.zip` — full 108 MB archive, tests
      executed inside the unpacked tree (430 passed; 173 assertions).
- [x] `MLST_SUPPLEMENTARY_BUNDLE.zip` — 7.7 MB, under the 50 MB per-file and
      150 MB combined limits; 173 assertions pass inside it.
- [x] `EDITOR_ONLY_PACKAGE.zip` — contains identity files; never send to
      reviewers as the anonymous PDF package.
- [x] `ANONYMOUS_REVIEW_PACKAGE.zip` — manuscript + SI + small verification
      bundle only; member-name guard rejects identity files.
- [x] Figure PDFs: vector preferred format per IOP; 7 main + 2 new SI plus
      historical SI figures; no SVG reliance.
- [x] Final integrity/anonymisation/citation reports under
      `paper/review/wave36/`.

## B. OWNER ACTIONS — submission blockers

- [ ] **Final author list and order.** Current names are a repository draft,
      not confirmed as complete.
- [ ] **Corresponding author** — must match the manuscript and cannot be
      changed easily after nomination (IOP policy §3).
- [ ] **All affiliations, emails and ORCIDs.** Submitting author ORCID is
      required; prepare all co-authors conservatively.
- [ ] **Funding truthfulness** — approve the no-specific-grant sentence or
      provide exact funders/grant numbers. Online funder fields must match
      the final Acknowledgements.
- [ ] **Competing interests** — every author confirms or supplies disclosure.
- [ ] **CRediT roles** — optional but encouraged; assign in the submission
      system. Yingda Yu's candidate list is not approval and other authors'
      roles are blank.
- [ ] **AI disclosure and Methods note** — confirm tools/uses and that the
      statement is accurate for all authors; current text is a candidate
      although it now appears without a "draft" marker in the PDFs.
- [ ] **Review mode** — Owner selected double-anonymous for this wave; at
      upload choose the corresponding option in ScholarOne. If the system
      actually processes it as single-anonymous after seeing identity, that
      is outside local file control.
- [ ] **Anonymous data/code access mechanism** — ask editor whether the
      self-contained ZIP suffices, or whether a reviewer-access/private
      link or pre-registered DOI is required. Do not publish a repository,
      change visibility or mint Zenodo DOI without authorisation.
- [ ] **Raw-data access / SEA gauge identity** — confirm licences and the
      documented route to original providers; replace the SEA regional
      anchor caveat only if real station metadata become available.
- [ ] **Preprint disclosure** — declare any existing arXiv/preprint URL;
      assess whether title/author lookup compromises the chosen anonymity.
- [ ] **Article type** — Research paper vs Benchmarks; this package is
      prepared as Research paper. Benchmarks has additional reproducibility
      expectations.
- [ ] **Word count** — confirm with the journal/system whether the 8,500-word
      norm includes captions/tables/declarations/references; current shared
      convention ≈8.1k body+abstract.
- [ ] **APC / OA** — MLST is fully OA CC BY; verify APC and any transformative
      agreement eligibility before acceptance.

## C. Final scientific gate (executed 2026-12-13)

- [x] 173/173 numerical assertions.
- [x] 430/430 tests.
- [x] 45/45 frozen JSON SHA-256 unchanged.
- [x] No undefined citations/references in final LaTeX builds.
- [x] Main scientific core identical identified vs anonymous; SI differs
      only in author line.
- [x] 0 identity hits in anonymous PDF text/links/metadata and repro tree.
- [x] Dose/selection/new analyses explicitly retrospective/exploratory.

## D. Upload order suggestion (subject to actual form)

1. Complete manuscript PDF: `main_anonymous.pdf`.
2. Supplementary file: `supplementary_anonymous.pdf` (title ≤30 chars,
   description ≤30 words in the form, e.g. title "Supplementary Information";
   description "Audit tables, robustness analyses, supplementary figures
   and reproduction notes.").
3. Optional data/code supplemental archive: `MLST_SUPPLEMENTARY_BUNDLE.zip`.
4. Author/funding/CRediT/ORCID details: submission form Step 4 / policy
   fields, **not** the anonymous PDF.
5. Cover letter: use the anonymous variant if reviewer-visible; editor-only
   identified variant otherwise.
6. Keep `EDITOR_ONLY_PACKAGE.zip` and `TITLE_PAGE_DRAFT.md` out of reviewer
   downloads.
