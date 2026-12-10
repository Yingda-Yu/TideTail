# Independent targeted second-round re-review — Wave 3.5

Date: 2026-12-10 · Internal simulated review, not a journal decision.

## Verdict

**E2 correction: CLOSED.** Both frozen fields are now reported correctly in the
abstract, §5 and §9, and the independent recomputation below reproduces them.

No blocking numerical error was found in the requested headline values. The
active targeted findings are **C0 / M0 / m3**: two minor verification/wording
residues and one misleading legacy check label. D1 remains a **conditional
CRITICAL submission gate** if double-anonymous review is selected, and D4
remains an **owner-pending MAJOR submission input**. These owner items are
tracked separately from active scientific/text defects.

## Independent numerical evidence

| Check | Independent result | Evidence |
|---|---:|---|
| E2 per FM family | **4 REJECTED / 6 INCONCLUSIVE**; **10/10 INCONCLUSIVE_SMALL_N**, 2–3 events; rejected cells are NY ×2 and SEA ×2 | `data/results/p1_generator_fidelity_corrected.json`, read directly; agrees with `E2_RECLASSIFICATION.json` and `paper/sections/5-fidelity.tex:26-35` |
| Selection regret | mean **2.073565 mm**; expected random **9.101533 mm**; always-FM **3.628774 mm**; **8/10 ≤2.4 mm**, **9/10 ≤2.5 mm**; largest non-failure **2.425431 mm**; Gulf ds42 **16.965063 mm** | Mean and counts recomputed from ten `cell_rows` in `SELECTION_AUDIT_RESULTS.json`; text at `8-selection-seed.tex:24-42` |
| Dose response | **8/10 monotone**; exceptions **NY-GRU** (−7.708, −6.932, −10.904 mm) and **SEA-GRU** (−0.573, −3.074, −2.621 mm) at ratios 0.10/0.25/0.50 | `DOSE_RESPONSE_RESULTS.json`, all ten `patterns`; “non-monotone” means the first signed effect weakens from 0.10 to 0.25 for NY-GRU and from 0.25 to 0.50 for SEA-GRU |
| Severity Holm | **8 survivors**: 2 SEA GRU + 6 CHS/Thames = both CHS GRU + all four Thames | Holm recomputed over 20 `perm_p_peak` values in `wave30_mechanism_light.json`; maximum difference from stored `p_holm` = 0 |
| Abstract length | **297 words** under this review's simple LaTeX-strip regex; verifier prints **290**; tracker claims **287** | `paper/main.tex:28-61`; all counts are ≤300, but the convention/ledger differs (m2) |

`python3 scripts/verify_manuscript_numbers.py` completed with **173 checks,
ALL CHECKS PASS**, including the new E2, selection, dose, Holm, clustering and
provenance checks. This was run instead of pytest as instructed.

## Remaining findings

### CRITICAL

None unconditional in the scientific manuscript. **D1 is OWNER-PENDING**:
`main.tex:107-113` explicitly prepares a single-anonymous build but still says
an owner decision is required. If MLST double-anonymous review is elected, the
author/repository identifiers become a submission-blocking CRITICAL again.

### MAJOR

None active in the targeted scientific text. **D4 is OWNER-PENDING** because
funding, competing interests, CRediT and ORCID are explicit placeholders at
`main.tex:115-131`; these must be replaced before submission.

### MINOR

- **m1 — D9/W35-24 is only PARTIALLY closed in the figures.** Current
  `paper/figures/W33_fig4_forest.pdf` text still reads **“20 pre-specified
  contrasts (168 h event grouping)”**, whereas `REVISION_TRACKER.md` W35-24 says
  the title was shortened to “20 protocol-frozen contrasts (unit-level)”. This
  leaves an unqualified pre-specification phrase and the grouping conflation
  that W35-24 was meant to remove. Main-text disclosure at §6 and the internal
  freeze/exploratory-Gulf disclosure make this a localized consistency defect,
  not a new MAJOR inference problem. Change the title and correct the tracker.
- **m2 — abstract-count provenance is inconsistent.** 287 (tracker), 290
  (verifier output) and 297 (independent regex) are reproducible under different
  conventions or stale edits. The ≤300 limit is not threatened; record the exact
  normalization and current count. The separate full-paper word-count
  convention also remains a residual owner/editorial item.
- **m3 — legacy verification label is weaker/misleading.**
  `scripts/verify_manuscript_numbers.py:258-259` labels a check
  “9/10 regrets <= 0.0024 m” but executes `sum(r <= 0.0025) == 9`. The new W35
  checks separately pin 8/10 ≤2.4 and 9/10 ≤2.5 exactly, so this does not hide
  a current numerical error; rename or split the legacy assertion.

## Test-diff and visual audit

`git diff 2e43071 -- tests/test_manuscript_consistency.py` shows **added** E2
dual-layer and dose-grid regressions, not weakened scientific assertions. The
total-count guard now checks the executed total in
`paper/review/wave35/WAVE35_VERIFICATION.md` and preserves the historical
Wave 3.3 count of 116; this is a deliberate provenance split, not deletion of a
numeric claim.

All four requested `/tmp/audit_*.png` files were inspected: forest, selection,
architecture/seed and severity heatmap. No obvious collision, clipping or
sub-threshold-looking matrix text remains at the inspected resolution. Their
mtimes are **22:18**, while the four current PDFs are **22:34**, so the PNGs are
stale relative to the final PDFs and are supporting rather than final-layout
evidence. Text extraction from the current PDFs confirms the forest wording
issue above and the eight-box severity layout. Exact effective font sizes were
not independently remeasured.

## Scope limits

This was a targeted second-round review, not a full repository audit. It did not
run pytest, fetch web pages, read raw/licensed data, inspect every supplementary
table/reference, or re-adjudicate every one of the 17 consolidated MINOR items.
Closure states for reviewer items outside the inspected sections rely on the
tracker and cited artifacts, with direct recomputation limited to the requested
headline numbers. Absence of a new finding outside this scope is not a full
submission guarantee.
