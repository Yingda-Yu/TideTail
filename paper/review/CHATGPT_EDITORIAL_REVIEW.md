# Independent Editorial and Figure Review — Wave 3.3

Review basis: rendered assets and manuscript source at commit
`6142bfc75ed5e839447056c661bd8a7e12faf895`.

This review is based on direct inspection of the BEFORE/AFTER comparison
and full-resolution PNGs for Figures 1, 3, 5 and 7, plus the current
LaTeX sources. It is an editorial review, not a rerun of the experiment
pipeline.

## Figure-level findings

### Figure 1 — Framework
- The bottom validation-selection and downstream-utility boxes contain
  too much text for their height; text visibly escapes/overlaps the boxes.
- The small train/validation/test strip inside the observations box is
  unreadable and duplicates the temporal split shown in Figure 2.
- The dashed deployment-selection route competes with the main data flow.
- Correction: shorten node copy, remove the miniature split strip, retain
  the full temporal split in Figure 2, and reserve dashed arrows for the
  policy-selection feedback.

### Figure 3 — Primary forest plot
- The 20 contrasts are the correct primary evidence and the forest-plot
  encoding is appropriate.
- The left panel is dense at single-column width; region labels and row
  labels need more horizontal separation and slightly larger final-size
  typography.
- The storm-group panel is a restricted sensitivity (FM/GRU, Charleston
  and Thames only), not a second full five-region inference panel. Its
  title/caption must keep this scope explicit.
- Avoid treating filled markers as the only indication of inferential
  status; retain explicit corrected/non-corrected labels in the caption.

### Figure 5 — Fidelity and utility
- The previous panel (b) used arbitrary region offsets to place scale
  ratios on the x-axis, hid all x ticks, and called the axis
  "facet-rescaled". This did not show a common quantitative relationship
  and could be read as a conventional scatter plot when it was not.
- Correction: plot the actual scale ratio on one common numeric axis,
  use a reference line at ratio 1, show EP-0 delta on the y-axis, and
  encode region and forecaster architecture separately.
- The left verdict matrix is useful but should be read as a descriptive
  summary, not a significance test or proof of independence.

### Figure 7 — Selection
- The three-panel structure is appropriate and the Gulf seed-42 failure
  is visible.
- Full strategy names at a 32-degree rotation and 5.4-pt cell values
  are difficult to read at final print size.
- Correction: use short axis labels with full strategy definitions in
  the caption, increase cell-value typography, and give the panel more
  vertical space.
- The test-set oracle must remain clearly labelled as retrospective
  diagnostic, not as an available selection policy.

## Manuscript-level corrections

1. Replace the abstract's phrase "all inference keyed to independent
   storm events". The 180 observations are region-specific event units;
   cross-region storm dependence is not eliminated.
2. Do not describe 67 numerically compatible checkpoints as having
   "reconstructed faithfully". Compatibility is an artifact-integrity
   property, not scientific fidelity.
3. Limit generator-seed robustness claims to Charleston and
   Thames/North Sea.
4. Do not call the regional heterogeneity a causal physical explanation.
5. Describe validation-based selection as useful but fallible; distinguish
   its all-window validation objective from the event-span test endpoint.
6. Preserve the retrospective status of 2022--2024 and the small-n
   limitations of extreme-tail fidelity.
7. The study is an empirical evaluation and decision analysis, not a new
   generator architecture or a general theory of fidelity and utility.

## Changes made in this editorial pass

- Rewrote the abstract, Introduction, Discussion and Conclusion around
  the four research questions.
- Clarified regional event-unit dependence and the restricted scope of
  seed robustness.
- Replaced unsupported generalisations with empirical, scoped wording.
- Corrected Figure 1 node text and removed the unreadable duplicate split
  strip.
- Replaced Figure 5's arbitrary facet-rescaled x-axis with the actual
  common scale-ratio axis.
- Shortened Figure 7 strategy labels and increased matrix readability.

## Required local verification

The updated figure script and LaTeX sources must be rendered/compiled in
the repository's self-hosted environment. This review does not claim that
new PDFs have already been generated or that the updated figures have
passed visual acceptance.
