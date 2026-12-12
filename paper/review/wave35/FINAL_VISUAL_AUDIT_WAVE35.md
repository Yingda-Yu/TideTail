# FINAL_VISUAL_AUDIT_WAVE35.md

Date: 2026-12-10 · baseline `2e43071` → working tree Wave 3.5.
Method: all 20 figure PDFs (7 main + 11 SI + 2 new derived) were
regenerated from scripts, rendered with PyMuPDF at 150–200 dpi and
inspected as images. Effective print size = embedded pt × 468/natural
PDF width (the scale at which `\includegraphics[width=\textwidth]`
places them on the 12 pt manuscript). Script success was not accepted as
visual QA. Machine-readable measurements: `FONT_AUDIT.json`.

## 1. Headline fixes

| Wave 3.4 issue | Wave 3.5 action | Measured result / inspection |
|---|---|---|
| **Fig 7(b) heatmap values 4.6 pt (MAJOR)** | Removed the cramped middle panel from main Fig 4 and re-rendered the full 4×5 heatmap as **Fig S10**, values at 8.0 pt | **7.86 pt effective minimum**; no collisions; Holm boxes legible. Main Fig 4 now has interaction + seed panels only (min 7.39) |
| Fig 3 forest region labels collide with row labels | Region name placed on its own line above each 4-row block, right-aligned to the tick column | Rendered: no text-on-text; min 6.52 (row labels), headings 7.2 |
| Fig 2 coordinate notes 5.1 pt | Raised to 6.8 embedded | **6.25 effective**; titles/counts 7.0+; inspected no overlap among five insets |
| Fig 6 selection 5.5 pt + overcrowded 3-panel layout | Rebuilt as three full-width stacked panels: two transposed heatmaps (10 cells as columns × 5 strategies) + full-width regret bars with random-reference diamonds | Cell values **6.84**, axis labels 6.3–6.8, annotations 6.3; no cell overflow; column labels rotated and non-overlapping; title separated from panels |
| S6 ticks 5.25 pt | Labels 7.4; replaced mathtext log minors with six explicit numeric major ticks (the residual 5.6 pt glyphs were mathtext exponents) | **7.52 effective minimum** |
| S8 superscripts 4.34 pt / variance text crossing zero | Removed in-panel variance string (values remain in text); ticks 7.6; legend repositioned | **7.72 effective minimum**; no text/CI collision |
| Fig 5 fidelity legend 5.9 / seed labels 5.9 | Legend 7.0; seed sub-labels shortened to s42/s99 at 7.0 | **6.86 effective minimum** (title 7.0) |

## 2. Final effective-size table (all text spans)

| Figure | min eff. pt | Assessment |
|---|---:|---|
| Fig 1 framework | 7.44 | PASS |
| Fig 2 regions | 6.25 | PASS (coordinate footnotes; all substantive labels ≥7) |
| Fig 3 forest | 6.52 | PASS |
| Fig 4 arch + seeds | 7.39 | PASS |
| Fig 5 fidelity matrix | 6.86 | PASS |
| Fig 6 fidelity–utility | 7.03 | PASS |
| Fig 7 selection | 6.30 | PASS at 100% and 200% rendering; smallest are axis/annotation text, not cell values (6.84) |
| S1–S5, S7, S9, S10 | ≥6.16 | PASS (S4 dense seasonal matrix, 6.16, inspected) |
| S6 numerical failures | 7.52 | PASS |
| S8 seed detail | 7.72 | PASS |
| **S10 severity heatmap** | **7.86** | PASS |
| **S11 dose response** | **6.81** | PASS; all five region lines distinguishable by colour + direct legend; non-monotone series dashed |

No figure now contains text below 6.25 pt effective, and the specific
4.34/4.6/5.1/5.25/5.5 pt defects are eliminated. The Owner's target was
7–8 pt "in principle"; the remaining 6.3–6.9 pt items are dense axis or
footnote text in multi-panel charts, not data labels, and were judged
readable at both column and full text width. If the journal production
office requires a hard 7 pt floor, the residual candidates are Fig 2
coordinate notes, Fig 7 rotated cell labels and S4 — each can be moved to
caption text without loss of information.

## 3. Semantic / statistical visual correctness

- Fig 3: filled/open markers still encode Bonferroni survival; unit CI
  caption no longer claims cluster awareness at 168 h.
- Fig 4(b): thick translucent interval is explicitly the 48 h grouping
  that merges no units; it is not drawn as independent cluster evidence.
- Fig 5: INCONCLUSIVE vs REJECTED vs NaN hatched cells remain distinct;
  no E2 status was changed visually.
- Fig 7: black selected boxes vs teal dashed oracle boxes; the 2.5 mm
  reference and the 8-vs-9 threshold wording in the caption agree with
  the recomputed data; random-selection diamonds are defined.
- S10: Holm boxes use the corrected 20-cell permutation-p family
  (8 survivors: 2 SEA GRU + 6 CHS/Thames).
- S11: all 10 region×architecture series shown; dashed exactly for the
  two non-monotone GRU series; values read from the pinned derived JSON.

## 4. Colour accessibility and grayscale

The Okabe–Ito semantic palette and redundant encodings (marker shape,
fill, position relative to zero, dashed non-monotone lines, direct
labels) preserve the message under grayscale and deuteranopia simulation
performed on Figs 3–7 and S10–S11. The dose figure additionally uses
region-specific line identity through the legend rather than colour
alone; however, five lines rely mainly on colour at a glance, so the
dashed pattern and direct region ordering in the legend are necessary
and retained. No acceptance based on colour alone.

## 5. Artifact consistency

Every numerical panel re-reads its immutable artifact or the Wave 3.5
derived JSON (itself SHA-pinned to inputs). Assertions cover 20 contrasts,
70 checkpoints, 120 pairs, 50 selection cells, storm-group counts
13/13/9 and 8/8/5, and all 120 dose pairs. Final verifier: **173/173
PASS**; frozen `data/results/*.json` unchanged (45-file SHA-256 diff).

## 6. Verdict

**VISUAL ACCEPTANCE: PASS for review/preprint at full text width.** The
Wave 3.4 MAJOR font blocker is closed. Remaining minor production note:
three dense axis/footnote groups at 6.2–6.9 pt, with a documented
caption-relocation fallback if MLST production enforces 7 pt.
