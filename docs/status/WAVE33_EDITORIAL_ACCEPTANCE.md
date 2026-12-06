# WAVE33_EDITORIAL_ACCEPTANCE.md — Scientific figure redesign & journal editorial rewrite

Date: 2026-12-06 · Baseline HEAD: `18c8185` · PR #23 remains OPEN + DRAFT
Scope: editorial only — no new training, no new experiments, no data
acquisition, no artifact changes, no claims changes.

## Deliverables completed

| Phase | Deliverable | Status |
|---|---|---|
| P0 | `paper/review/FIGURE_VISUAL_AUDIT.md` — all 14 legacy figure PDFs rendered with PyMuPDF and individually inspected; scored on 6 dimensions; artifact tracing verified | DONE |
| P0 | `paper/review/FIGURE_CONTACT_SHEET.pdf` / `.png` — composed and re-inspected | DONE |
| P1 | `scripts/plot_style.py` — unified colorblind-safe design system (semantic palette: real-only dark neutral, beneficial teal/blue, harmful vermilion/orange, inconclusive grey, selected dark outline; vector PDF+SVG+PNG export; region order constants) | DONE |
| P2 | `scripts/make_wave33_figures.py` → 7 redesigned main figures (framework schematic separating fidelity vs utility lanes; five-region geographic figure with world locator + coastal insets + temporal split; 70-checkpoint fidelity matrix; 20-contrast forest plot in absolute mm with storm-cluster sensitivity panel; fidelity–utility verdict matrix + 120-pair scatter; three-panel validation selection with Gulf failure; architecture × severity × seed-robustness panel) | DONE |
| P3 | `scripts/make_wave33_si_figures.py` → 9 supplementary figures (S1 census, S3 architectures, S4 per-season fidelity matrix, S5 trajectories, S6 numerical failures, S7 physics ablation, S8 seed robustness detail, S9 storm-group sensitivity, S10 baseline seed variance). Mandated S2 (decomposition) correctly SKIPPED: source timeline CSVs uncommitted → not reproducible, not fabricated | DONE |
| P4/P5 | Manuscript rewritten as four-RQ narrative: abstract 285 words (no Study A–E), 4 contributions, results restructured §5–§8, SI cross-references re-anchored, all M-family pins preserved contiguously, limitations/negatives retained, 8,187 words (target 7,800–8,200) | DONE |
| P6 | Supplementary rewired: Fig. S1–S9 numbered by appearance, self-contained captions, old W27/W32/P5 SI figures retired; SI cross-refs verified (S1/S2/S5/S6/S7/S8) | DONE |
| P7 | PDFs rebuilt and page-inspected: `main.pdf` 32 pp (all 32 rasterized and inspected), `supplementary.pdf` 20 pp (figure pages inspected); `paper/review/MANUSCRIPT_EDITORIAL_AUDIT.md`; this file; `paper/CLAIMS_LEDGER.md` entry E56 | DONE |

## Verification gate (self-hosted CI)

| Check | Result |
|---|---|
| `ruff check src tests` (+ new scripts) | PASS (0 errors) |
| `python3 -m pytest tests/ -q` | **427 passed** (65 s) |
| `python3 scripts/verify_manuscript_numbers.py` | **116 checks, ALL PASS** (incl. 20 manuscript-text M-pins) |
| latexmk main + supplementary | clean; no undefined citations/references |
| Page-level inspection | main 32/32 pages, SI figure pages, contact sheet — no overlaps, clipped text, stranded floats, or margin violations |
| Float placement | diagnosed and fixed (tall figure + long caption exceeded all float fractions → `\floatpagefraction=0.6`, `[htbp]`); figures now inline near their sections |

## Notes and deviations

1. **SI figure numbering**: figures are numbered by order of appearance
   (S1–S9); the mandated S2 decomposition figure is absent because its
   source data are uncommitted licensed CSVs — documented in the registry,
   the script docstring and the ledger. Later figures shift up one number.
2. **Caption numbering vs file stems**: caption "Figure 3" is
   `W33_fig4_forest.pdf` etc. (numbering follows the new narrative
   \input order). Mapping in `paper/FIGURE_REGISTRY.md`.
3. **Geographic figure**: coastlines from Natural Earth 1:10m Admin 0
   Countries (public domain), committed with a source passport; station
   coordinates from committed source files. No new dataset downloads.
4. **Unit conversion in Fig 3**: mm = mean_delta_pct/100 × A0 unit MAE;
   artifact `ci95` verified to already be in absolute metres.
5. All claims and their numbers are unchanged; the claims ledger records
   the redesign as entry E56 (editorial-only).

## Reproducibility

Every figure regenerates from committed scripts and artifacts:

```
python3 scripts/make_wave33_figures.py
python3 scripts/make_wave33_si_figures.py
cd paper && latexmk -pdf main.tex && latexmk -pdf supplementary.tex
python3 scripts/verify_manuscript_numbers.py && python3 -m pytest tests/ -q
```

## Status

- PR #23: OPEN + DRAFT (unchanged).
- Not merged to main; not submitted to the journal.
- Owner decisions still pending (authors/declarations/repository DOI):
  see `docs/status/OWNER_SUBMISSION_CHECKLIST.md` (placeholders intact).
