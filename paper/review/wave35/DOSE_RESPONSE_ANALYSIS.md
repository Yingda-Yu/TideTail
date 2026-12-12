# DOSE_RESPONSE_ANALYSIS.md — Wave 3.5 P2

**Status:** retrospective / exploratory. The test predictions existed
before this wave; the analysis protocol was frozen before the new
statistics were computed
(`ANALYSIS_PROTOCOL_FROZEN.md`). This is not a preregistered or
confirmatory dose–response experiment.

**Reproduce:**
`python3 scripts/wave35_targeted_reanalysis.py` →
`DOSE_RESPONSE_RESULTS.json` (all 120 run rows), auto-generated
`SI_TABLES.tex` (complete GRU/TCN table), Fig. S11
(`W35_fig8_dose_response`).

## 1. Data and completeness

Source: `p1_fidelity_utility_matrix.json`, matched FM chain, 2024 test.
All **120 pairs** are used: 5 regions × 2 architectures × 3 ratios ×
2 generator seeds × 2 downstream seeds. No region, architecture, seed,
ratio or endpoint was dropped for the dose summary. Endpoint: EP-0
event-span unit MAE delta vs the paired real-only baseline; negative =
improvement. Each cell mean below is over 4 runs.

## 2. Complete results (mean relative EP-0 Δ, %)

| Region | Arch | 10% | 25% | 50% | Pattern | 50−10 (pp) |
|---|---|---:|---:|---:|---|---:|
| Charleston | GRU | −7.56 | −13.61 | −13.64 | monotone benefit | −6.08 |
| Charleston | TCN | −7.20 | −17.00 | −23.78 | monotone benefit | −16.58 |
| NY Bight | GRU | −5.70 | −5.15 | −8.05 | **non-monotone** | −2.35 |
| NY Bight | TCN | −7.42 | −11.07 | −16.30 | monotone benefit | −8.88 |
| US Gulf | GRU | −6.17 | −13.60 | −14.45 | monotone benefit | −8.28 |
| US Gulf | TCN | −2.02 | −9.93 | −10.48 | monotone benefit | −8.46 |
| SE Australia | GRU | −0.99 | −5.22 | −4.43 | **non-monotone** | −3.44 |
| SE Australia | TCN | −9.30 | −21.64 | −21.75 | monotone benefit | −12.45 |
| Thames | GRU | +0.99 | +8.96 | +10.21 | increasing harm | +9.22 |
| Thames | TCN | +1.91 | +2.43 | +10.60 | increasing harm | +8.69 |

Region-pooled over both architectures (8 runs per ratio):

| Region | 10% | 25% | 50% | 50−10 pp |
|---|---:|---:|---:|---:|
| Charleston | −7.38 | −15.31 | −18.71 | −11.33 |
| NY Bight | −6.56 | −8.11 | −12.17 | −5.62 |
| US Gulf | −4.10 | −11.77 | −12.46 | −8.37 |
| SE Australia | −5.15 | −13.43 | −13.09 | −7.95 |
| Thames | +1.45 | +5.69 | +10.41 | +8.96 |

(The R4 review's original Charleston pooled figure of −18.71% at 50%
and Thames +10.41% reproduce exactly; the architecture split shows why
pooled monotonicity should not be read as universal.)

## 3. Answers to the seven mandated questions

1. **Does dose systematically change utility?** Descriptively, yes in
   most series: 8/10 are strictly monotone in the signed effect. This is
   not a tested systematic effect — no dose randomisation, three levels,
   four correlated runs per cell.
2. **Do benefits grow with dose?** In 6/8 beneficial-sign series at both
   architectures (CHS, Gulf, NY-TCN, SEA-TCN) plus the two non-monotone
   GRU cases still end more beneficial at 50% than 10%. "Grow
   monotonically" fails for NY-GRU and SEA-GRU between 25% and 50%.
3. **Do harms grow with dose?** Yes, monotonically for both Thames
   architectures (+0.99→+8.96→+10.21 GRU; +1.91→+2.43→+10.60 TCN).
4. **Non-monotone relations?** Two: NY-GRU dips at 25% (−5.15 vs −5.70
   at 10%) and SEA-GRU weakens at 50% (−4.43 vs −5.22 at 25%).
5. **Region × architecture interaction?** The dose contrast is
   architecture-dependent: Charleston 50−10 is about −6.1 pp (GRU) vs
   −16.6 pp (TCN); NY −2.4 vs −8.9; SEA −3.4 vs −12.5. Thames is the
   exception where both architectures amplify similarly (+9.2/+8.7 pp).
   These are descriptive interactions without CIs.
6. **Can fidelity explain the dose–utility relation?** **No within this
   design.** Fidelity is constant for all 12 pairs sharing a region and
   generator seed across ratio, architecture and downstream seed: 24
   pairs per region carry only two distinct extreme-fidelity vectors.
   Fidelity therefore cannot covary with the within-seed dose slope; a
   between-generator-seed association is unidentifiable at two vectors.
7. **Simpler explanations?** Training volume/regularisation is fully
   viable: more appended windows can change optimisation regardless of
   synthetic information. Non-generative controls exist only at 25%:
   at that ratio history noise reproduces ~97% of NY ds42 and ~69% of
   CHS ds42 FM gains, and extreme oversampling ~96% of SEA ds42, while
   Thames harm is FM-specific against controls. Whether the
   FM-minus-control gap grows with dose cannot be tested from frozen
   artifacts. Shared test units across seeds/architectures also mean
   the run means are not independent replicates.

## 4. Interpretation and decision

Candidate concept **"dose-dependent utility amplification"** is retained
only as a labelled hypothesis. The figure goes to **Supplementary
Fig. S11**, not the main text: it is exploratory, FM-only and lacks
dose-resolved controls; the main text reports the pattern in one
paragraph and the complete table in SI S9. No "first dose–response"
priority claim is made — Cazaux et al. (2026) sweep broader synthetic
ratios in generic forecasting.

## 5. Integrity

Input SHA-256 values are embedded in `DOSE_RESPONSE_RESULTS.json`;
`data/results/*.json` were not modified (45-file baseline hash diff
empty). No new training or data acquisition.
