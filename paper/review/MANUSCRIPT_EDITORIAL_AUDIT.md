# MANUSCRIPT_EDITORIAL_AUDIT.md — Wave 3.3 editorial rewrite review

Date: 2026-12-06 · Baseline commit: `18c8185` · Scope: full editorial audit
of the rewritten manuscript (`paper/main.tex` + `paper/sections/*.tex`).
Every item below was **actually verified** against the compiled PDF
(`latexmk`, 32 pages, all 32 pages rasterized and inspected) and the
verification tooling.

## 1. Structural audit

| Item | Requirement (owner mandate) | Result |
|---|---|---|
| Abstract | continuous narrative, no Study A–E enumeration, ≤300 words | PASS — 285 words, no study letters |
| Research questions | four RQs stated verbatim in Introduction | PASS — RQ1–RQ4 on p. 2 |
| Contributions | ≤4 items | PASS — exactly 4 |
| Results order | regional effects → architecture/severity → fidelity → fidelity–utility → selection → seed robustness | PASS — §5–§8 in that order (`\input` order 1,2,3,4,6,5,7,8,9,10) |
| No project phase identifiers | no "Wave x.y", no P2/P3 phase numbers, no test-suite statistics as contributions | PASS — grep-verified |
| SI cross-references | main text cites supplementary sections by number | PASS — S1 (audit chain), S2 (recovery/terminal step), S5 (tail calibration), S6 (withdrawal), S7 (storm-group audit), S8 (relocated detail); all match the supplementary section order |
| Limitations preserved | datum, event-independence, grouping-granularity, endpoint-divergence, seed-scope limits all retained | PASS — §9.1, §9.3, §8.3 keep every caveat; negative results (Thames harm, physics priors, tail calibration, stronger baselines) all present |

## 2. Numerical-claim audit

- `python3 scripts/verify_manuscript_numbers.py` → **116 checks, ALL PASS**
  (families: A 15, B 2, C 5, Census 2, D 20, Datum 10, E 13, E-sens 8,
  FM-gate 9, **M 20** manuscript-text pins, SB 12).
- All 20 raw-text pins survived the rewrite contiguously
  ("precisely 25\% extra training windows", "Uniform random duplication",
  "Extreme-only oversampling", "S1u25 uniform random duplication",
  "0.0624", "not evaluated in this study",
  "never REJECTED in the moderate-tail stratum" ×2,
  "7 INCONCLUSIVE / 3 REJECTED" ×2, "9 of 10",
  "withdrawn as a seed-robustness claim", "{2, 3, 5}",
  "merges \emph{no} units", "merges no eligible units", "336\,h",
  "8/8 cells negative", "8/8 cells positive",
  "five of six with unit-bootstrap CIs").
- Absence pins verified clean (no "moves along its closed", "no mechanism",
  "never the worst", "WeightedRandomSampler", "balanced extreme oversampling",
  "never REJECTED in any background", "INCONCLUSIVE everywhere",
  "never \textsc{rejected} by the fidelity…gate").
- Spot checks of non-pinned numbers against artifacts: abstract figures
  (12 of 20 Bonferroni survivors; 67/70 compatible; 27/27/6 association
  verdicts; regret ≤ 0.0024 m, Gulf ~0.017 m) — all consistent with
  `wave30_expanded_five_region.json`, `p1_generator_fidelity_corrected.json`,
  `p1_fidelity_utility_matrix.json`, `p2_utility_selection.json`.

## 3. Figure–text integration audit

- Every figure is introduced in the text before it appears.
- Caption numbers follow appearance: Fig 1 framework (p. 6), Fig 2 regions
  (p. 8), Fig 3 forest (p. 13), Fig 4 architecture/severity/seed (p. 15),
  Fig 5 fidelity matrix (p. 17), Fig 6 fidelity–utility (p. 19),
  Fig 7 selection (p. 23). No float was stranded; the earlier all-floats-
  flushed-to-end defect was diagnosed (figure+caption height exceeding all
  float fractions) and fixed via `\floatpagefraction=0.6` + `[htbp]`.
- Captions are self-contained: Fig 2 caption carries per-region event
  counts (178/51, 138/44, 143/41, 101/20, 119/34; reconciled with the
  180 EP-0 test units in text), verified station anchors, the 96 h→72 h
  contract and the temporal split.
- Fig 4 conversion documented: mm = mean_delta_pct/100 × A0 unit MAE;
  artifact `ci95` already absolute metres (numerically cross-checked).
- No old figure files (W27_*, W32_*, P5_*) remain in the main text.
- Panel terminology is jargon-free ("real-only", not "A0"; no "Stage A").

## 4. Language audit

- Academic register maintained; no first-person promotional phrasing;
  no causal-mechanism claims; no "universal Flow Matching superiority".
- Negatives phrased as results, not apologies (§5.2 zero Bonferroni
  survivors for tail-aware contrasts; §7.1 fidelity–utility divergence;
  §8.3 Gulf selection failure analysed, not hidden).
- Terminology consistent across text/figures/captions
  (S1u25 "uniform random duplication", S1e25 "extreme-only oversampling",
  S2n25 "history-noise perturbation", S3fm25 "Flow Matching").

## 5. Compliance snapshot

| Check | Status |
|---|---|
| Main-text word count | 8,187 (abstract 285 + body 7,902) — within 7,800–8,200 target and under the 8,500 MLST norm |
| 12 pt reviewer-readable | `\documentclass[12pt]{article}` |
| Reference style | author–year (natbib, plainnat), consistent |
| Citations | no undefined citations/references (latexmk log clean) |
| Figure resolution | all figures vector PDF, ≥6 pt smallest text |
| Data availability statement | present, updated for Natural Earth (public domain) |
| Code availability statement | present, includes figure scripts + verification script |

## 6. Known residual limitations (accepted, documented)

- The mandated supplementary decomposition figure (S2 in the mandate's
  sequence) is absent: its source timeline CSVs are uncommitted licensed
  data, so it cannot be reproduced from committed artifacts and was not
  fabricated. SI figure numbering is contiguous S1–S9; the mapping is in
  `paper/FIGURE_REGISTRY.md`.
- Fig 4(b) storm-group sensitivity covers only the FM/GRU arm in
  Charleston and Thames — exactly the artifact's scope; the caption and
  text state this restriction.
- Word counter is a whitespace-token approximation after LaTeX stripping;
  the exact count may differ from the journal's own counter by ~1–2 %.
