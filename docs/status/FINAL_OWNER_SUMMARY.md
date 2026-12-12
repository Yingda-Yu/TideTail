# FINAL OWNER SUMMARY — TideTail Science Upgrade
**Date**: 2026-12-04 · **Final commit**: see git log (P7 commit on
`trae/global-data-generative-research-20261031`) · **PR #23**: OPEN +
DRAFT, never merged (per mandate)

## What was asked and what was delivered

| Phase | Deliverable | Status |
|---|---|---|
| P3.1 | Protocol repair (exact 25% budget, seed provenance, feature corrections, SHA-seeded CIs + storm-group CIs) + integrity gate | **PASSED** (`49cf3a2`) |
| P5 | Manuscript rebuild: 10-section main text (five-study architecture) + 8-section SI; datum audit; figures regenerated; registry + ledger updated | **DONE** (`70ba3f4`) |
| P6 | Five simulated adversarial reviews + consolidated editorial assessment; 2 CRITICAL disclosure fixes applied | **DONE** (`268e79f`) |
| P7 | Final acceptance: 416/416 tests, 72-check numerical verification, page-level PDF inspection, acceptance classes A–D, cover letter | **DONE** (this commit) |

## Deliverable paths

- [main.pdf](paper/main.pdf) (31 pp) · [supplementary.pdf](paper/supplementary.pdf) (13 pp)
- [AI_FOR_SCIENCE_PEER_REVIEW.md](docs/reviews/AI_FOR_SCIENCE_PEER_REVIEW.md)
- [P3_1_PROTOCOL_REPAIR.md](docs/audits/P3_1_PROTOCOL_REPAIR.md)
- [SCIENCE_UPGRADE_FINAL_ACCEPTANCE.md](docs/status/SCIENCE_UPGRADE_FINAL_ACCEPTANCE.md)
- [COVER_LETTER_MLST.md](paper/submission/COVER_LETTER_MLST.md)
- [CLAIMS_LEDGER.md](paper/CLAIMS_LEDGER.md) (E6–E51) · [FIGURE_REGISTRY.md](paper/FIGURE_REGISTRY.md)

## Acceptance verdict (details in the acceptance document)

- **A Engineering: PASS** — 416/416 tests, clean compilation, page-level
  inspection of every PDF page.
- **B Scientific integrity: PASS** — every number traces to an immutable
  artifact; P7 verification caught and fixed two prose over-claims
  (Thames 5/6 not 6/6 significant; storm-group CI agreement ≤0.0012 m
  not <0.0005 m) and one rounding (Gulf q95 0.523).
- **C Methodological contribution: PASS with declared scope** — an
  event-aware, budget-matched, validation-driven evaluation-and-selection
  protocol with a quantified failure mode; explicitly not a new
  architecture, universal-benefit claim, or operational system.
- **D Submission readiness: READY (Owner-gated)** — submission NOT
  performed; simulated reviews are not external acceptance.

## Headline scientific results (all artifact-traced)

1. **Study A**: 12/20 pre-specified augmentation contrasts survive
   Bonferroni — exactly 6 beneficial / 6 harmful; heterogeneity tested
   (0/1e5 cluster-block exceedances); effects attenuate at high severity.
2. **Study B**: 67/70 frozen checkpoints compatible; 3 NaN-incompatible
   (Diffusion-TS) — checkpoint acceptance is engineering, not fidelity.
3. **Study C**: 60 fidelity–utility associations = 27 sign-inconsistent /
   27 inconclusive / 6 weak (|ρ|≤0.18) — evaluated fidelity metrics did
   not establish utility.
4. **Study D**: exact 25% budget, 50 cells; validation-only selection
   near-oracle 9/10 (regret ≤0.0024 m) with one failure (US Gulf,
   +0.0170 m); ridge beats the GRU anchor in Charleston (+0.0227 m) —
   anchor choice can dominate augmentation choice.
5. **Study E**: budget defect repaired; Charleston benefit direction-robust
   (8/8 cells, 5/6 significant), Thames harm direction-robust
   (8/8, 5/6 significant, magnitude +0.0064..+0.0113 m); downstream-init
   variance dominates generator-seed variance where augmentation helps;
   historical 100%-budget claim (+0.059 m) withdrawn.

## Constraints honoured

No 2025/2026 data; no new generator training beyond the pre-declared 3
seeds; no search-space expansion; PR #23 never merged; paper never
submitted; GPU0 never used; heavy jobs serial; all commits pushed.

## Owner-only decisions remaining

(1) approve and submit to MLST using the drafted cover letter; (2) decide
whether to keep PR #23 as the integration record or close it; (3) any
beyond-2024 confirmatory data plan.
