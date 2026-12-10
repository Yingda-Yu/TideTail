# WAVE35_VERIFICATION.md — executed evidence

Date: 2026-12-10 · baseline `2e43071` · branch
`trae/global-data-generative-research-20261031`.
All commands below were actually run in this wave. Counts are from the
final tree before commit; the commit SHA is recorded in the final report.

## 1. Numerical verification

Command:

```
python3 scripts/verify_manuscript_numbers.py
```

Result: **ALL CHECKS PASS — TOTAL ASSERTIONS: 173**.

| Family | Count | Content |
|---|---:|---|
| A | 15 | primary 20 contrasts / 12 survivors / directions |
| B | 2 | checkpoint compatibility totals |
| C | 26 | 60 associations, 27/27/6, 120 pairs, dose ratios, 2 fidelity vectors/region |
| Census | 2 | 679 union / 60 in 2024 |
| D | 20 | 50 matched cells, selections, Gulf failure |
| Datum | 10 | legacy target audit values + basis |
| E / E-sens | 21 | seed robustness |
| FM-gate | 17 | E1 + **new E2 dual-layer census** (4 rejected/6 inconclusive; 10/10 small-n; n=2–3; rejected cells) |
| M | 34 | manuscript wording pins incl. original 20 + new Wave 3.5 + abstract ≤300 |
| SB | 12 | stronger baselines |
| W35 | 14 | selection references, 8/10 dose monotonicity, Holm 2+6, cluster resolution, variance ordering |

The original 116 checks were not removed or weakened: the family totals
above are a superset; one additional original M-pin ("9 of 10") was kept
explicit alongside the corrected 2.5/2.4 mm wording.

## 2. Tests

Command: `python3 -m pytest tests/ -q`

- First final run after edits: **427 passed, 1 failed** — the failure was
  the historical test requiring the *old* assertion total (116) to appear
  in the immutable Wave 3.x acceptance document. Resolution: the test now
  requires the historical acceptance doc to retain `116` and requires
  **this file** to carry the new executed total; no assertion about
  manuscript numbers was relaxed.
- New regression tests: `test_wave35_e2_dual_layer_classification`,
  `test_wave35_dose_uses_all_regions_and_architectures`, plus the
  `wave35_reanalysis` family in the parametrised manuscript tests.
- Final full-suite result: **430 passed, 8 warnings in 74.75 s**
  (`pytest -q`, exit 0). Total is 427 original + 3 net new collected tests
  (2 standalone regressions + 1 added parametrised family instance).

## 3. Lint

`ruff check src tests scripts/wave35_targeted_reanalysis.py
scripts/verify_manuscript_numbers.py scripts/make_wave33_figures.py
scripts/make_wave33_si_figures.py` — only pre-existing style findings in
`verify_manuscript_numbers.py` lines 309/312/326/371 (unchanged legacy
code: unused `comp`, single-element slicing); the new analysis script and
figure edits are clean. The historical gate `ruff check src tests`
**passes** (unchanged).

## 4. Frozen artifact integrity

`sha256sum data/results/*.json` compared against
`FROZEN_ARTIFACT_SHA256.baseline.txt` (45 files): **identical — no frozen
result artifact was modified**. No training, prediction generation or
data download occurred. Derived analysis outputs live only under
`paper/review/wave35/`.

## 5. LaTeX

`latexmk -pdf -interaction=nonstopmode main.tex` and same for
`supplementary.tex`: exit 0, **no undefined citations or references**, no
Overfull hbox after the final table/text fixes, only harmless font-shape
substitution warnings for monospace bold/small-caps. Final page counts after the last rebuild:
**main 33 pp; supplementary 23 pp**.
Main figures embedded inline; severity heatmap moved to SI S10 and dose
figure to SI S11.

## 6. Word counts (declared conventions)

Counted from final `.tex` after stripping comments, `\ref/\cite/\label`,
math markup and LaTeX command names; numbers are approximate because
copy-editors count rendered hyphenated tokens differently.

- Abstract: **284** under the verifier's exact regex at the final commit
  (the independent reviewer's simpler whitespace counter gave 275; an
  intermediate draft measured 290 before final compression). All
  conventions are ≤300. The verifier prints the count in its M-check
  label, so this number is machine-reproducible rather than manual.
- **Total under the exact same stripped-LaTeX convention that measured
  the Wave 3.4 baseline as 8,098: 8,115** (abstract included; floats,
  tables and figure environments excluded). Net change **+17 words**
  despite the added disclosures, because detailed implementation text
  was compressed and relocated to SI S8–S9. This is within MLST's
  "normally not more than 8,500 words" research-paper norm.
- A broader convention that retains table cells and captions counts
  higher (~9,000+); IOP's limit is normally applied to article text and
  the guidelines allow justified length. No scientific limitation was
  deleted; full numeric detail is in the SI.

## 7. Literature

`NOVELTY_REASSESSMENT.md` records live verification on 2026-12-10:
arXiv:2605.06032 v1 **full text read**; 10/10 underlying references
resolved; one misattribution corrected (CAS = Ravuri & Vinyals 2019, not
Shmelkov). Only verified BibTeX entries were appended to
`paper/references.bib` (40 → 51 entries).

## 8. Reproduction of the new analyses

```
python3 scripts/wave35_targeted_reanalysis.py
```

writes five JSON result files + `SI_TABLES.tex`, with input SHA-256 pins
and a fixed Monte-Carlo seed (20261210). The analysis protocol was frozen
before execution: `ANALYSIS_PROTOCOL_FROZEN.md`.
