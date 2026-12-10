# WAVE35_REVISION_ROADMAP.md — Wave 3.4 P5 (directed revision plan)

Date: 2026-12-09 · Input: five reviewer reports + claim-evidence matrix +
final visual audit, all at `d1948f1`.
Rule: **no new training, no new datasets, no frozen-protocol changes** —
every work package below uses committed artifacts or text revision only.

## Work packages (execution order)

| WP | Fixes | Where | Effort | Owner input needed? | Submission-blocking? |
|---|---|---|---|---|---|
| WP1 | D1 anonymization: strip author block + replace repo URLs with anonymous snapshot links (or confirm single-blind mode and keep names) | `main.tex`, `supplementary.tex` | S | **YES — review-mode decision** | YES (if double-blind) |
| WP2 | D2 claim correction: rewrite abstract/§6 event-level fidelity sentence ("4/10 REJECTED per FM family, remainder inconclusive"); add E2 gate pin to `verify_manuscript_numbers.py` + test | abstract, §6, verify script, tests | S | YES — approve corrected wording | YES (claim-artifact mismatch) |
| WP3 | D3 abstract trim to ≤300 journal-counted words | abstract | S | No | YES (limit) |
| WP4 | D4 acknowledgements/funding/competing interests skeleton with OWNER CONFIRMATION REQUIRED placeholders | main.tex new section + OWNER_SUBMISSION_CHECKLIST | S | **YES — funding/CI text** | YES (IOP must) |
| WP5 | D5 clustering-degeneracy reframing: abstract + §5 emphasis on unit-level inference, 336 h 8/20 prominently in §5 (SI disclosure stays); verify no claim change | abstract, §5 | M | No | YES (misleading emphasis) |
| WP6 | D6 target-semantics disclosures: tide-model-error leakage paragraph (move artifact secondary caveat into §3); node–gauge distance table/sentence; **fix Table 2 provenance** (regenerate table row from the correct 2015–2020 training-window artifact or relabel; commit the producing script) | §3, Table 2, SI | M | No (relabel is factual) | YES (provenance contradiction) |
| WP7 | D7 rival-hypothesis analysis: compute per-region de-meaned target variance from frozen artifacts, add §9 paragraph presenting variance-ordering as alternative explanation for heterogeneity sign pattern | §9, SI (small table) | M | No | Recommended before submission |
| WP8 | D8 dose–response reporting: add 0.1/0.25/0.5 ratio dimension from `p1_fidelity_utility_matrix.json` to §7/SI (new SI figure from frozen artifact via `plot_style`) | §7 + SI | M | No | Strongly recommended (strengthens paper) |
| WP9 | D9/D10 framing: "protocol-frozen" wording + freeze-provenance disclosure + explicit fidelity–utility design-limit paragraph | §1, §5.1, §7 | S | No | YES (honesty of framing) |
| WP10 | D11 novelty repositioning: add the 10 verifiable missing citations (incl. arXiv:2606.06032 priority discussion), rewrite §2.2–2.3 gap statements to cite prior fidelity-utility lineage | `references.bib`, §2 | M | No | YES (reviewer risk) |
| WP11 | D12 + MINOR visual pass: Fig 4(b) fonts ≥5.5 pt effective; Fig 3(forest) region-label collision; Fig 2/S6/S8 font bumps; Fig 3 caption mm-formula relocation; regenerate contact sheets | `make_wave33_figures.py`, captions | S–M | No | YES (readability) |
| WP12 | Re-run full gate: verify script (extended pins), 427+ tests, ruff, PDF rebuilds, page inspection; update CLAIMS_LEDGER + registry | — | S | No | — |

Effort: S = ≤half day, M = ~1 day. No package requires retraining or new
data. WP2/WP5/WP6 change numbers-adjacent wording → the verification
suite must be updated in the same commit (pins follow claims, claims
follow artifacts).

## Suggested sequencing

1. **Owner decisions first**: review mode (WP1) and funding/CI text (WP4)
   — these block final formatting but not the scientific revisions.
2. Scientific text corrections in one pass: WP2 → WP5 → WP6 → WP9 → WP10.
3. Re-analyses from frozen artifacts: WP7 → WP8.
4. Visual pass: WP11 (last content change).
5. Gate + docs: WP12, then rebuild BEFORE/AFTER sheets if figures change.

## Explicitly out of scope for Wave 3.5 (recorded, not planned)

- Skew-surge reformulation of the target variable (R2): scientifically
  interesting, but changes the frozen protocol — recorded as future work,
  not a revision item.
- Multi-generator-family fidelity–utility expansion (R4 vector 3/8 full
  resolution): requires new generator training — future work.
- Cross-region joint storm dependence modelling (R1 item 2): future work.
