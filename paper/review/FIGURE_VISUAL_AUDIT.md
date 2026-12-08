# FIGURE_VISUAL_AUDIT.md — Wave 3.3 P0 (pre-redesign baseline) + post-redesign verification

Date: 2026-12-06 · Baseline commit: `18c8185` · Redesign commit: `ab988f0`
Method: every PDF listed below was **actually rendered** with PyMuPDF at
~200 dpi (`page.get_pixmap`), the raster previews were **individually
inspected as images**, and the composed contact sheet
([FIGURE_CONTACT_SHEET.pdf](FIGURE_CONTACT_SHEET.pdf) /
[FIGURE_CONTACT_SHEET.png](FIGURE_CONTACT_SHEET.png)) was re-inspected
after composition. No figure was scored from its script or filename alone.

Inventory audited: **7 main figures** (as embedded in `paper/main.tex`),
**6 supplementary figures** (embedded in `paper/supplementary.tex`), and the
unused legacy study-region map. All 14 PDFs are single-page vector files.

Scoring: 1–5 per dimension (5 = publication-ready).
Dimensions: SC = scientific clarity, VH = visual hierarchy, TY = typography,
ST = statistical correctness, CA = colour accessibility, PR = publication
readability.

---

## Part 1 — Main figures

### M1. `W27_schematic.pdf` (main Fig. 1, §4 method) — SC 2 · VH 2 · TY 3 · ST 2 · CA 3 · PR 3

Rendered 383×155 pt. Findings from the actual render:

- Shows only the generator→forecaster pipeline as four boxes; **does not
  depict the conceptual centre of the paper** — the distinction between
  generative-fidelity evaluation and downstream-utility evaluation — nor the
  train/validation/retrospective-test split discipline, nor
  validation-based selection (mandated for the new Fig. 1: nodes A–H).
- The red in-figure headline "**Physics covariates are causal**…" is an
  unsupported causal claim (also inconsistent with the manuscript's own
  limitation that mechanisms are not established). Must be removed.
- In-figure title duplicates caption content; icon-level typography.
- Trace: values are schematic (no plotted data); the 8,000-window budget
  claim matches `p2_utility_selection.json` train budgets.

Verdict: **REPLACE** (new Fig. 1 research-framework schematic).

### M2. `W32_fidelity_stratified.pdf` (main fidelity figure, §5) — SC 3 · VH 2 · TY 2 · ST 4 · CA 3 · PR 2

Rendered 1028×268 pt (aspect ≈3.8:1). Findings:

- Large dead whitespace to the right of the seventh generator group; the
  plot occupies ~65 % of canvas width.
- Status strip uses cryptic abbreviations (`REJECT`, `INCONCL +`, `+NAN`)
  whose meaning is delegated to a microscopic grey footnote; footnote text
  is far below reviewer-readable size at print width.
- Two outlier annotations (`2e4`, `8e4`) are clipped by the top axes edge.
- Reads as a scale-ratio check, **not as the mandated 70-cell
  benchmark matrix** (5 regions × 7 configurations × 2 seeds); the
  checkpoint-compatibility (3 `INVALID_NAN_OUTPUT`) vs. fidelity-acceptance
  distinction is buried in the footnote.
- Trace: statuses trace to `data/results/wave30_generator_fidelity.json`
  (verified via `scripts/make_wave32_figures.py::_load`).

Verdict: **REPLACE** (new Fig. 3, 70-cell matrix with compatibility row
separated from stratified fidelity gates).

### M3. `W32_five_region_effects.pdf` (main regional-effects figure, §6) — SC 4 · VH 3 · TY 3 · ST 4 · CA 3 · PR 3

Rendered 459×224 pt. Findings:

- Effect axis is **percent change**, while the mandate requires absolute
  mm as the primary axis for the primary-effects forest plot.
- Thames/North Sea contrasts are plotted **without CIs and without any
  "CI not estimable" label** — a silent substitution risk the mandate
  explicitly forbids.
- No event-unit counts, no 168 h/336 h grouping distinction, no
  multiple-testing annotation beyond filled/open markers (which are
  explained only in the legend).
- Region ordering (SEA → Thames → Gulf → Charleston → NYBight) differs
  from every other regional figure (NYB → Gulf → Charleston → SEA →
  Thames), forcing the reader to re-map columns.
- Trace: `wave30_expanded_five_region.json` (20 pre-specified contrasts,
  12 Bonferroni survivors) — consistent with the rendered filled markers.

Verdict: **REDESIGN** (new Fig. 4: forest plot, absolute mm, explicit
"CI not estimable" labels, unit counts, grouping status).

### M4. `W32_arch_interaction.pdf` (main architecture figure, §6) — SC 3 · VH 3 · TY 2 · ST 3 · CA 3 · PR 3

Rendered 417×259 pt. Findings:

- TCN−GRU difference bars without uncertainty; the four `p_B` labels are
  rotated 90° inside bars at ~6 pt effective size — illegible in print.
- The floating annotation "4/10 survive Bonferroni (raw threshold
  α/n=0.005)" is a statistic that belongs in the caption, not painted
  into the axes.
- No severity dimension, although the mandate wants architecture,
  region and severity shown together (new Fig. 7).
- Trace: `wave30_architecture_interaction.json`.

Verdict: **REDESIGN** — merged into new Fig. 7 (architecture × severity ×
seed-robustness panels).

### M5. `W32_heterogeneity_severity.pdf` (main severity figure, §6) — SC 4 · VH 3 · TY 3 · ST 4 · CA 3 · PR 3

Rendered 725×211 pt. Findings:

- Spearman-ρ heatmap is scientifically sound (per-cell values printed;
  Holm-adjusted cells boxed; direction explained in caption-side note);
  printed numbers free the figure from colour-only encoding.
- Right-hand third of the canvas is empty; footnote microtext.
- Red/blue diverging colormap is acceptable but inconsistent with the
  rest of the figure set (which uses navy/brick, two blues, green bands…).
- Trace: `wave30_mechanism_light.json`.

Verdict: **REDESIGN** — merged into new Fig. 7.

### M6. `P5_utility_selection.pdf` (main selection figure, §8) — SC 3 · VH 2 · TY 2 · ST 4 · CA 2 · PR 2

Rendered 552×239 pt. Findings:

- Shows **only the 2021 validation criterion**; the mandate requires a
  three-panel structure (validation criterion / 2024 test performance /
  oracle regret) with the validation-selected policy visually
  distinguished from the test-set oracle.
- Five panels with independent y-scales and no shared reference; panel
  titles are the only ordering cue.
- Strategy labels (`Oversample`, `Extreme-only`, `Noise`, `FM 25%`) do
  not match manuscript terminology (`S1u25` uniform random duplication,
  `S1e25` extreme-only, `S2n25` history-noise, `S3fm25` Flow Matching).
- The black edge (validation-selected strategy) is never explained in the
  legend; the Gulf seed-42 failure appears only as red text
  ("max regret 17.0 mm").
- In-panel legend overlaps bars in panel 1.
- Trace: `p2_utility_selection.json`; the printed regrets match the
  artifact's `oracle_regret` values (2.4/1.2/17.0/0/0 mm).

Verdict: **REPLACE** (new Fig. 6: three-panel A/B/C with Gulf failure
highlight).

### M7. `P5_seed_robustness.pdf` (main seed-robustness figure, §8) — SC 4 · VH 3 · TY 3 · ST 4 · CA 3 · PR 3

Rendered 526×224 pt. Findings:

- Correctly restricted to Charleston and Thames (the only evaluated
  configurations) — must be preserved in the redesign.
- Legend collides with the first CI in the Charleston panel.
- Variance annotations (`gen-seed var … / ds-init var …`) are ~6 pt grey
  text — unreadable in print.
- "GS42 (P2 ref)" uses project-phase jargon inappropriate for a journal
  figure (should read "primary generator seed 42 reference").
- Different y-limits per panel invite misreading of CI widths.
- Trace: `p3_seed_robustness_25pct_corrected.json`.

Verdict: **REFINE/FOLD** into new Fig. 7 as the seed-robustness panel,
retaining the two-region restriction explicitly.

---

## Part 2 — Supplementary figures

### S-a. `W27_recovery.pdf` (SI, numerical failure cases) — SC 3 · VH 3 · TY 3 · ST 4 · CA 3 · PR 3

Rendered 385×199 pt. Title "Diagnostic recovery: legacy vs repaired
(Charleston, 20k windows)" is progress-report jargon ("legacy", "repaired"
are repository-history terms). Bars uniformly brick-red whether inside or
outside the acceptance band; the `NaN` and `1.22e+05` annotations are fine.
Trace: `wave27_model_recovery.json`. Verdict: **REFINE** → new S6.

### S-b. `W27_fidelity_gate.pdf` (SI, dispersion by generator) — SC 3 · VH 3 · TY 3 · ST 3 · CA 3 · PR 3

Rendered 455×188 pt. Shows the four-configuration scale-ratio dispersion
with a green acceptance band; duplicates part of the message of
`W32_fidelity_stratified` at coarser granularity — SI should not duplicate
main-text content (mandate P3). Green band + green side-text colour
inconsistent with the rest of the set. Trace:
`{vae,timegrad,diffusion_ts,flow_matching}_96_72.json`. Verdict:
**REFINE/RESCOPE** → folded into the new S4 fidelity-matrix sequence.

### S-c. `W27_architecture_region.pdf` (SI, augmentation effect by region/forecaster) — SC 3 · VH 3 · TY 3 · ST 4 · CA 3 · PR 3

Rendered 432×218 pt. Grouped bars with printed values; navy/brick palette;
note this uses the earlier extreme-**window** endpoint and legacy Wave-2.7
artifact, so units differ from the main forest plot — caption must keep
that distinction explicit. Trace: `paired_significance_wave27.json`.
Verdict: **REFINE** → S3/S10 sequence.

### S-d. `W27_baseline_seed.pdf` (SI, A0 seed variance) — SC 3 · VH 3 · TY 3 · ST 3 · CA 3 · PR 3

Rendered 412×200 pt. Paired dots per region/architecture; **SE-Australia
GRU shows only one dot** (second data seed absent in the plotted artifact —
needs an explicit note in the caption rather than a silently missing
point). Rotated labels; navy/red pairing. Trace: Wave-2.7 result JSONs.
Verdict: **REFINE** → S10.

### S-e. `W32_representative_extremes.pdf` (SI, representative trajectories) — SC 3 · VH 3 · TY 3 · ST 4 · CA 3 · PR 2

Rendered 962×367 pt with **~40 % dead whitespace on the right**; legend
overlaps both panels' curves; series labels use legacy jargon
(`A0 real-only GRU`, `A3 FM-augmented GRU`); datum-offset caveat is
microtext. Trace: prediction arrays (`np.load` of committed
`data/predictions/` archives). Verdict: **REFINE** → new S5.

### S-f. `W32_tail_calibration.pdf` (SI, six-arm physical-prior ablation) — SC 3 · VH 2 · TY 2 · ST 4 · CA 3 · PR 2

Rendered 754×243 pt. Enormous fonts relative to content; six-arm x labels
rotated to ~6 pt effective size; "Stage A (validation-frozen adoptions)"
and "Stage B" are project-phase jargon; microtext footnote. Trace:
`wave32_tail_calibration.json`. Verdict: **REFINE** → new S7.

---

## Part 3 — Legacy / unused

### L1. `F1_study_regions.pdf` (not referenced by any tex file) — SC 2 · VH 2 · TY 2 · ST 3 · CA 2 · PR 2

Rendered 956×425 pt. A bare latitude–longitude scatter with **no
coastline or geographic context**, green/red markers (deuteranopia-risk
pairing used with no shape encoding), tooltip-style annotation boxes with
truncated/overlapping text ("Tide: 2.52m", "Δ: -8.9%" clipped), the
SE-Australia label colliding with its legend, and the in-figure title
"F1 — TideTail Study Regions" plus legacy "A3" jargon. Station
coordinates themselves trace to the committed region configs.
Verdict: **REPLACE** by the new Fig. 2 five-region geographic figure
(reusing the same in-repo station coordinates; no new downloads).

---

## Part 4 — Set-wide findings (drive the P1 design system)

1. **No unified palette.** At least five ad-hoc colour schemes coexist
   (navy `#1f4e79`/brick `#c0504d`; two blues; blue/red scatter; green
   band + grey; red bars). Mandated semantic mapping (real-only = dark
   neutral; beneficial = teal/blue; harmful = vermilion/orange;
   inconclusive = grey; selected = dark outline) must be centralised in
   `scripts/plot_style.py`.
2. **Colour sometimes the only encoding** (e.g. improves/harms bars,
   legacy map markers). Every semantic colour must be paired with a
   marker shape, hatch, edge or printed value.
3. **In-figure titles duplicate captions** and embed project jargon
   ("A0/A3", "P2 ref", "Stage A", "legacy"). Journal figures should carry
   no in-axes title; terminology must match the manuscript.
4. **Microtext footnotes** inside several figures (≤6 pt effective).
   Footnote-level content belongs in self-contained captions.
5. **Dead whitespace / inconsistent canvas aspect ratios** (1028×268,
   725×211, 962×367) — figures must be sized to their content.
6. **Region ordering inconsistent across figures.** Standard order for
   all redesigned figures: NY Bight, US Gulf Coast, Charleston,
   Southeast Australia, Thames/North Sea (west→east by longitude,
   matching the new Fig. 2 locator map).
7. **Panel letters absent** in multi-panel figures — new figures use
   explicit (a)(b)(c) labels.
8. **Artifact tracing is intact**: every audited figure is produced by a
   committed script reading committed immutable artifacts
   (`make_wave27_figures.py`, `make_wave32_figures.py`,
   `make_p5_figures.py`); no hand-typed values were found in the scripts'
   plotting paths.

## Verdict summary

| Figure | Role now | Verdict |
|---|---|---|
| W27_schematic | main Fig (§4) | REPLACE → new Fig 1 |
| W32_fidelity_stratified | main Fig (§5) | REPLACE → new Fig 3 |
| W32_five_region_effects | main Fig (§6) | REDESIGN → new Fig 4 |
| W32_arch_interaction | main Fig (§6) | REDESIGN → new Fig 7 |
| W32_heterogeneity_severity | main Fig (§6) | REDESIGN → new Fig 7 |
| P5_utility_selection | main Fig (§8) | REPLACE → new Fig 6 |
| P5_seed_robustness | main Fig (§8) | FOLD → new Fig 7 (2-region limit kept) |
| W27_recovery | SI | REFINE → S6 |
| W27_fidelity_gate | SI | RESCOPE → S4 |
| W27_architecture_region | SI | REFINE → S3 |
| W27_baseline_seed | SI | REFINE → S10 |
| W32_representative_extremes | SI | REFINE → S5 |
| W32_tail_calibration | SI | REFINE → S7 |
| F1_study_regions | unused legacy | REPLACE → new Fig 2 |

---

## Part 5 — Post-redesign verification (after `ab988f0`)

Deliverables produced by the redesign, all actually rendered and inspected:

- [FIGURE_CONTACT_SHEET_BEFORE.pdf](FIGURE_CONTACT_SHEET_BEFORE.pdf) /
  [.png](FIGURE_CONTACT_SHEET_BEFORE.png) — the 14 audited legacy figures
  (Part 1–3 above), i.e. the "before" state at baseline `18c8185`.
- [FIGURE_CONTACT_SHEET_AFTER.pdf](FIGURE_CONTACT_SHEET_AFTER.pdf) /
  [.png](FIGURE_CONTACT_SHEET_AFTER.png) — the 16 redesigned figures
  (7 main + 9 supplementary) as committed.
- [BEFORE_AFTER_COMPARISON.pdf](BEFORE_AFTER_COMPARISON.pdf) /
  [.png](BEFORE_AFTER_COMPARISON.png) — the 7 main-text figures paired
  old-vs-new on one sheet.

Resolution of the Part-4 set-wide findings:

| Finding | Resolution in the redesign |
|---|---|
| No unified palette | `scripts/plot_style.py` semantic system used by every new figure |
| Colour as the only encoding | direction colour paired with marker shape (forest), fill-vs-open (Bonferroni), printed values (matrices, heatmaps), hatches (not-evaluated, NaN) |
| In-figure titles with jargon | removed; captions carry definitions; "A0/A3/P2 ref/Stage A/legacy" replaced by manuscript terminology |
| Microtext footnotes | eliminated; footnote content moved to self-contained captions |
| Dead whitespace / aspect mismatch | every figure sized to content (largest now 7.1×5.4 in natural size) |
| Inconsistent region ordering | fixed NY Bight → Gulf → Charleston → SE Australia → Thames everywhere |
| Missing panel letters | (a)(b)(c) labels on all multi-panel figures |
| Silent Thames CI gap (M3) | explicit CI rendering; storm-cluster panel (b) covers Charleston/Thames |
| Gulf selection failure buried in text (M6) | dedicated regret panel with vermilion highlight and 2.4 mm reference line |
| Unsupported causal headline (M1) | removed; framework figure now states the fidelity-vs-utility question without causal claims |

Verification gate at `ab988f0`: ruff clean · 427 tests PASS · 116/116
numerical assertions PASS · main.pdf 32 pp and supplementary.pdf 20 pp
page-inspected. The complete mapping of figure files to caption numbers
and source artifacts is in [`paper/FIGURE_REGISTRY.md`](../FIGURE_REGISTRY.md).

## Part 6 — Post-ChatGPT re-render audit (HEAD `9aa498e`, this round)

After pulling the editorial agent's direct commits (`7e1f43f`,
`9aa498e`), all figures were regenerated from the updated script and the
three priority figures were re-inspected at full resolution:

| Figure | ChatGPT change | Finding on re-render | Action |
|---|---|---|---|
| Fig 1 | simplified B/H/G text, removed split-band strip, renamed G/H | G and H body text **overflowed their boxes**; the deployment dashed line started **inside** box H and struck through the "choose whether to deploy" label | rewrapped body lines to fit; dashed path now starts at H's top edge and routes through the clear corridor; label moved off the line; verified clean |
| Fig 5 | panel (b) redesigned to a true common x-axis (observed extreme-stratum scale ratio) with region colours | legend colours correct (5 regions + GRU/TCN), no crowding, no clipping | accepted as-is |
| Fig 7 | panel encodings kept | (b) cell values **overlapped cell borders** (5.8 pt in narrow cells); (c) region labels **collided with row tick labels** (hiding "GS3 ds42"), GS42 reference squares unlabelled | (b) cell font → 4.6 pt (values fit inside cells); (c) region names folded into first-row tick labels and GS42 reference given a dedicated labelled row per region; verified clean |

Also repaired by this round: the editorial rewrite had paraphrased the
pinned fidelity claim in §9 discussion ("less frequently rejected"),
which both broke the M-family verification pin and understated the
artifact finding (the moderate-tail stratum is 10/10 INCONCLUSIVE, i.e.
never rejected). Restored the exact scoped sentence; gate re-run:
**ruff clean · 427/427 tests PASS · 116/116 assertions PASS**; both PDFs
rebuilt (main 32 pp, supplementary 20 pp); AFTER contact sheet and
BEFORE/AFTER comparison regenerated from the new renders.

Artifact-consistency check: every figure script pins its artifact sizes
(120 pairs, 60 verdicts, 70 checkpoints, 20 contrasts, 50 selection
cells, storm-group counts 13/13/9 and 8/8/5) and `verify_manuscript_
numbers.py` re-derives all caption/table numbers from the JSONs — all
pass, so no figure value diverges from the committed artifacts.
