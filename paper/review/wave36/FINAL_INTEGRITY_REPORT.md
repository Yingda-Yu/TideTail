# Final Scientific Integrity Report — Wave 3.6

Date: 2026-12-13 · Scope: no new training, data acquisition or experiments;
verification and packaging only.

## Verdict on preserved scientific claims

| Check | Result | Evidence |
|---|---|---|
| E2 dual-layer fidelity wording | **PASS** | Each FM family: historical `status` 4 REJECTED/6 INCONCLUSIVE (NY/SEA both seeds; scale-ratio floor), `inference` 10/10 INCONCLUSIVE_SMALL_N at 2–3 events. Abstract/§5/§9/conclusion/SI consistent; no equivalence interpretation. |
| Dose completeness | **PASS** | All 120 pairs, 5 regions × 2 arch × 3 ratios × 2 gen × 2 ds; 4 runs per mean; no omitted region/architecture. |
| 8/10 monotone series | **PASS** | Independently recomputed; exceptions NY-GRU and SEA-GRU. Text labels dose amplification as hypothesis, retrospective/exploratory. |
| Selection mixed evidence | **PASS** | 2.0736 vs 9.1015 random / 9.6074 S0 / 3.6288 FM; 8/10 ≤2.4, 9/10 ≤2.5; P(mean≤2.07)=0.140, P(count≥9)=0.047; oracle winner's-curse caveat retained. |
| Gulf ds42 failure | **PASS** | +16.97 mm fully reported; 33.18 mm S0 seed spread and CP95 [0.25,44.50]% retained; no mechanism invented. |
| 180 units / cross-region dependence | **PASS** | Region-specific POT∪TC units, not globally independent storms; calendar-adjacency metric not storm identity; heterogeneity null anti-conservatism disclosed. |
| 336 h sensitivity | **PASS** | 8/20 survivors; Thames 7 groups, exact floor 0.0078 > 0.0025; 168 h nearly vacuous. All in abstract/§6/conclusion/SI. |
| arXiv:2605.06032 boundary | **PASS** | Full-text-verified antecedent cited; no priority claim for mixed outcomes, ratio sweeps or fidelity–utility dissociation. Residual concurrent-preprint monitoring remains. |
| SE Australia station identity | **PASS as limitation** | Explicitly regional/FES anchor, gauge identity unverified; 5.0 km is to that anchor. Owner data-provenance action remains. |
| References | **PASS** — `CITATION_INTEGRITY_AUDIT.md` | All **51/51 cited entries verified** against DOI/arXiv/official venue: 26 DOI, 19 preprint, 6 title-match; 0 missing/duplicate/uncited keys, 0 UNVERIFIED, 0 substantive mismatch. One optional 2025/2026 version-year consistency note for `wu2026pragmatic`; volume/page fields not exhaustively certified. |
| 45 frozen JSON artifacts | **PASS** | SHA-256 diff against Wave 3.5 baseline: zero changes. |
| New-analysis status | **PASS** | Dose/selection/power/variance analyses labelled retrospective/exploratory; no descriptive result upgraded to causal or confirmatory language. |
| Tracker arithmetic | **CORRECTED** | 50 rows = 42 CLOSED + 2 CLOSED-BY-EVIDENCE + 4 OWNER-PENDING + 1 FUTURE-WORK + 1 ACCEPTED-RISK. The earlier 52 count double-counted two dual-status rows; follow-ups now have separate IDs. |

## Executed gates (final identified working tree)

- `python3 scripts/verify_manuscript_numbers.py`: **173/173 PASS**.
- `python3 -m pytest tests/ -q`: **430 passed**, 8 warnings, 67.50 s.
- `ruff check src tests`: **All checks passed**.
- LaTeX four entry points: exit 0 after BibTeX; no undefined citations or
  references; no overfull hbox in the final main logs.
- Pages: main identified **34**, main anonymous **34**, SI both **23**.
  (Main grew from 33 to 34 because the policy-required AI disclosure and
  Methods note were added; scientific results unchanged.)
- Abstract remains ≤300 words under all encountered counters.
- Word count under the Wave 3.5 shared convention remains within the
  approximate 8,500 norm; IOP does not define inclusion of captions/tables/
  references, so the final system count is an Owner/editor check (policy §2).

## Anonymous-package execution

Inside the unpacked anonymous reproducibility tree before ZIP compression:

- verifier **173/173 PASS**;
- full pytest **430 passed in 67.50 s**;
- no network or raw data required.

The small upload bundle (`MLST_SUPPLEMENTARY_BUNDLE.zip`, 7.7 MB) also passed
the 173 assertions in its own unpacked directory.

## Integrity boundaries that remain open

These are disclosed limitations, not failed checks:

1. Test period 2022–24 informed earlier exploration; no prospective holdout.
2. Cluster/power limits, percentile-bootstrap coverage and pseudo-replicated
   fidelity vectors remain.
3. Target-dispersion ordering is an n=5 rival hypothesis using a retired-split
   SD, not a mechanism.
4. Raw gauge redistribution and SEA gauge identity require Owner/data-provider
   confirmation; “upon request” alone would not meet IOP data policy.
5. Anonymous repository/reviewer-access mechanism is not explicitly settled
   by public IOP policy; no public hosting or DOI was created.
6. Author list/order, corresponding author, affiliations, ORCID, funding,
   competing interests and final AI-use wording remain unconfirmed.
7. 8,500-word counting convention requires journal-side confirmation.

**Scientific verdict: PASS. Submission readiness: CONDITIONAL HOLD pending
Owner declarations and access/identity decisions (see final report).**
