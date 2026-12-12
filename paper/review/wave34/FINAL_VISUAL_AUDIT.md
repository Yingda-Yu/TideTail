# FINAL_VISUAL_AUDIT.md — Wave 3.4 P2 (final visual audit at `d1948f1`)

Date: 2026-12-09 · Method: every one of the 16 figure PDFs (7 main + 9 SI)
was rendered with PyMuPDF at 150–320 dpi and inspected as an image;
font sizes were measured **programmatically** from embedded PDF text spans
(`get_text("dict")`) — not estimated from scripts; grayscale
(`PIL.ImageOps.grayscale`) and deuteranopia-simulated (channel-matrix
approximation) variants of the six semantic-colour figures were rendered
and inspected. Script success alone was NOT treated as acceptance.

## 1. Objective font-size audit (effective print size at `\textwidth`)

Effective size = embedded pt × (468 pt / natural width), i.e. the size a
12 pt-page reviewer actually sees.

| Figure | Natural width | Scale | Min effective pt | Max | Verdict |
|---|---|---|---|---|---|
| Fig 1 framework | 378 pt | ×1.24 | **7.4** | 9.7 | GOOD |
| Fig 2 regions | 509 pt | ×0.92 | **5.1** (inset coordinate notes) | 7.8 | MINOR — smallest text below 5.5 pt |
| Fig 3 forest (`W33_fig4_forest`) | 462 pt | ×1.01 | **6.1** | 8.6 | GOOD |
| Fig 4 arch/severity (`W33_fig7_arch_severity`) | 471 pt | ×0.99 | **4.6** (panel-b cell values, 16 spans) | 8.5 | **MAJOR — below reviewer-readable threshold** |
| Fig 5 fidelity matrix (`W33_fig3_fidelity_matrix`) | 478 pt | ×0.98 | **5.9** (legend) | 8.3 | ACCEPTABLE (borderline) |
| Fig 6 fidelity–utility (`W33_fig5_fid_utility`) | 408 pt | ×1.15 | **6.1** | 11.5 | GOOD |
| Fig 7 selection (`W33_fig6_selection`) | 497 pt | ×0.94 | **5.5** (cell values) | 8.0 | BORDERLINE |
| SI S1–S9 | — | — | 4.34 (S8 superscripts), 5.25 (S6 ticks); all others ≥6.0 | — | MINOR (S6, S8) |

**Answer to the owner's specific question: yes — the 4.6 pt values in
Figure 4(b) (severity heatmap) are too small for reviewer-readable print.**
Recommended fix (Wave 3.5): widen panel (b)'s gridspec ratio and print
values at ≥5.5 pt, or restrict printed values to Holm-significant cells
and give the full matrix as an SI table. The same round should bump
Fig 2's coordinate notes and Fig 7(selection)'s cell values to ≥5.5 pt
effective.

## 2. Layout inspection (all 16 figures, rendered)

- **Figure 1 (framework)**: after `d1948f1` fixes — all text inside boxes;
  deployment dashed path starts at H's top edge and crosses no box or
  text; arrows terminate on box edges. PASS.
- **Figure 2 (regions)**: locator + 5 coastal insets with Natural Earth
  coastlines, station anchors, event counts; titles do not collide;
  temporal split strip legible. MINOR: inset coordinate notes at 5.1 pt.
  PASS with minor issue.
- **Figure 3 (forest)**: 20 contrasts with n-counts in tick labels,
  Bonferroni fill encoding, panel (b) storm-cluster sensitivity. Found in
  this round: **region bold labels (NY Bight … Thames/N. Sea) collide
  with the row tick labels** ("US Gulf Coast" over "Std-GRU (37)",
  "SE Australia" over "Std-GRU (32)"). MINOR–MAJOR (text-on-text at print
  size): shift labels further left or add left margin in Wave 3.5.
  Otherwise PASS.
- **Figure 4 (arch/severity/seed)**: panel (a) CI plot clean; panel (b)
  values now inside cells but at 4.6 pt (see above); panel (c) region
  names folded into first-row labels, GS42 reference rows labelled,
  separator between region blocks. PASS structurally, MAJOR on font.
- **Figure 5 (fidelity matrix)**: sub-cell strips legible, legend below
  axes at 5.9 pt borderline. PASS with borderline note.
- **Figure 6 (fidelity–utility)**: panel (a) verdict matrix + legend;
  panel (b) common x-axis scatter, 5 region colours + GRU/TCN, dashed
  x = 1.0 reference explained by caption. PASS.
- **Figure 7 (selection)**: three panels; matrix values at 5.5 pt
  borderline; Gulf failure annotation clear. PASS with borderline note.
- **SI S1–S9**: all structurally clean at this round's render; S6 tick
  labels 5.25 pt and S8 two superscript glyphs 4.34 pt flagged MINOR.

## 3. Colour accessibility (grayscale + deuteranopia simulation)

- **Fig 3 (forest)**: under deuteranopia simulation the direction colours
  (benefit blue vs harm vermilion→olive) remain distinct AND the message
  survives grayscale because direction is redundantly encoded by position
  relative to the zero line, marker shape (GRU circle / TCN square) and
  fill (Bonferroni survivor). PASS.
- **Fig 6 (fidelity–utility)**: the five region colours remain separable
  in deuteranopia simulation (blue / olive / navy / grey / yellow);
  GRU-vs-TCN encoded by dot-vs-square. The verdict matrix (panel a) uses
  olive/grey/navy — separable. PASS.
- **Fig 5 (fidelity matrix) & Fig 7 (selection)**: teal/grey/vermilion +
  dark-outline encodings survive grayscale (lightness ordering differs);
  semantic mapping is consistent set-wide. PASS.
- **Fig 1**: schematic colours are decorative tints only (train/val/test
  strips labelled in text). PASS.

## 4. Caption self-containment spot check

Captions for Figs 1–7 and S1–S9 were re-read in
`paper/main.tex`/`sections/*.tex` and `paper/supplementary.tex`: each
states what is plotted, the artifact of record, the encoding of
colour/shape/fill, and the scope restriction (e.g. Fig 4(c) "evaluated
only in these two regions"; Fig 3 unit conversion note in the registry).
The dashed x = 1.0 line in Fig 6(b) is defined in its caption. PASS —
with one recommendation: move the mm-conversion formula from the registry
into Fig 3's caption so the caption is fully standalone (OPTIONAL).

## 5. Artifact consistency

Every figure script re-reads its immutable artifact at render time and
pins sizes with assertions (120 pairs / 60 verdicts / 70 checkpoints /
20 contrasts / 50 selection cells / storm-group counts 13-13-9 and 8-8-5);
`scripts/verify_manuscript_numbers.py` (116 checks) re-derives the
manuscript's numbers from the same JSONs. All PASS at `d1948f1` — no
figure value can silently diverge from the artifacts.

## 6. Verdict

| Dimension | Verdict |
|---|---|
| Composition / layout | PASS (all 16 rendered and inspected) |
| Statistical visualization correctness | PASS (encodings match artifact semantics; INCONCLUSIVE never drawn as REJECTED) |
| Colour + grayscale + colour-vision accessibility | PASS |
| Caption self-containment | PASS |
| **Reviewer-readable font sizes** | **FAIL — Fig 4(b) 4.6 pt (MAJOR); Fig 2 5.1 pt, Fig 7(sel) 5.5 pt, Fig 5(matrix) 5.9 pt, S6/S8 borderline (MINOR)** |
| Artifact consistency | PASS |

**Overall: figures are scientifically sound and accessible, but Wave 3.5
must include one MAJOR visual revision — raise every effective font below
5.5 pt (priority: Fig 4(b) heatmap values) — before submission.**
