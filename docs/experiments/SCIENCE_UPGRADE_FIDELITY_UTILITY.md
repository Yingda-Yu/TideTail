# SCIENCE UPGRADE P1.3 — Matched Fidelity–Utility Matrix

**Owner mandate** (2026-11-30): match generator checkpoints to the
downstream models actually trained using their generated samples;
distinguish validation fidelity, test fidelity, validation utility, test
utility (region, architecture, seeds, augmentation ratio); do NOT pool the
2024-only P2 benchmark with expanded-split downstream experiments; analyze
whether fidelity metrics are associated with downstream utility and
whether the relationship is stable across regions and architectures;
report negative, inconclusive and contradictory results.

**Artifacts**: `data/results/p1_fidelity_utility_matrix.json` (+ `.csv`),
`scripts/p1_fidelity_utility_matrix.py`,
`data/logs/p1_fidelity_utility_matrix.log`.

## 1. What is actually matchable (scope decision, declared first)

Only ONE generator→downstream chain has a fully matched stored trail in
the primary-2024 protocol:

    generator  = data/checkpoints/flow_matching_{region}_seed{S}.pt
                 (checkpoint recorded as consumed by
                 run_a3_flowmatching_augment.py for the A3 arms)
    downstream = data/predictions/v2/{region}_A3_fm_s{S}_ratio_{r}_{arch}
                 _seed{n}.npz  (stored arrays scored by P1.2)

Consequently:
- The **frozen 70 P2 fidelity checkpoints are NOT pooled into the
  matrix** — no downstream model was ever trained from them (fidelity
  benchmark only).
- The **expanded-split downstream experiments are NOT pooled** — their
  prediction arrays were never stored (P1.0 category B) and their
  generators are not the frozen P2 set.
- The two-region seven-configuration pilot (P3, `wave28_gen_benchmark`)
  remains the only multi-configuration matched set; it is referenced for
  context, not pooled here.

## 2. Matrix construction

120 matched pairs (5 regions x 2 generator seeds x 3 augmentation ratios
x 2 downstream architectures x 2 downstream seeds). Per pair:

- **Test fidelity** — corrected stratified metrics (scale ratio,
  Wasserstein-1, q95-exceedance ratio, peak KS stat, peak-timing MAE) of
  the ACTUAL A3 generator checkpoint on the 2024 test strata
  (P0.2-corrected selection, declared forecast-origin season convention,
  joint declustering; pooled-KS semantics descriptive only).
- **Validation fidelity** — the same metrics on the 2021 VALIDATION split
  with identical strata rules.
- **Test utility** — paired per-unit deltas vs the same-architecture A0
  anchor (EP-0 / EP-1A / EP-2 / EP-3, identical eligible windows,
  unit-level bootstrap CIs, leave-one-event-out sensitivity) from
  `p1_forecast_endpoints.json`.
- **Validation utility — UNAVAILABLE** and recorded as such: no
  validation-split prediction arrays were ever stored. They are NOT
  substituted (no legacy-for-expanded substitution rule).

Checkpoint provenance per pair is recorded (path + SHA256 + weights-finite
flag). The A3 generator checkpoints are 2-epoch training runs (checkpoint
`history` field), consistent with their role as cheap augmentation
generators — noted as a fidelity-relevant limitation.

## 3. Association analysis (descriptive; no significance claims)

Rank (Spearman) association between each fidelity metric and each utility
delta, computed per region and pooled; 60 metric x endpoint combinations
over 40–60 finite pairs. Verdicts:

| verdict | count |
|---|---:|
| SIGN_INCONSISTENT_ACROSS_REGIONS | 27 |
| ASSOCIATION_INCONCLUSIVE_SMALL_N | 27 |
| SIGN_CONSISTENT_DESCRIPTIVE | 6 |

The 6 sign-consistent combinations are all weak (pooled |rho| ≤ 0.18) and
involve EP-1A/EP-2 deltas against extreme/background/moderate W1 and
background q95-exceedance ratio — signs are mutually contradictory
(+rho for W1, −rho for the exceedance ratio on the same endpoint pair),
so even the consistent set does not form a coherent "better fidelity →
better utility" direction.

## 4. Conclusion (scoped exactly as P0-1.4)

Over the ONLY matched chain available, **the evaluated fidelity metrics
did not reliably establish whether augmentation would improve downstream
forecasting**: most associations are region-sign-inconsistent or
small-n-inconclusive, and the few sign-consistent ones are weak and
directionally contradictory across metric families. This matches the
paper's scoped wording; no stronger claim (positive or negative) is
supported, and no claim of a general fidelity–utility decoupling is made.

## 5. Negative / inconclusive / contradictory results (explicit, per mandate)

- **Negative**: no fidelity metric achieves a stable cross-region rank
  association with any utility endpoint.
- **Inconclusive**: 27/60 combinations have < 5 finite regional
  correlations or degenerate inputs; validation utility is unavailable.
- **Contradictory**: background q95-exceedance ratio and W1 give opposite
  signs for the same endpoints; the Thames region reverses the utility
  sign of every A3 arm (P1.2) while its fidelity metrics do not stand out
  as anomalous — fidelity alone does not explain the Thames reversal.

## 6. Interpretation contract

- Descriptive only: overlapping-window dependence; no significance test.
- No general claim: a sign-consistent association would NOT establish
  that fidelity metrics carry downstream-utility information in general.
- P2 benchmark (fidelity-only) and expanded downstream experiments are
  never pooled as matched.
