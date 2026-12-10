# SELECTION_SENSITIVITY_AUDIT.md — Wave 3.5 P3

Retrospective audit of the frozen `p2_utility_selection.json`; no new
selection rule, no validation-EP0 computation, no test-driven tuning.
Full per-cell values: `SELECTION_AUDIT_RESULTS.json`; auto table in
`SI_TABLES.tex` (`tab:si-selection`).

## 1. Fixed definitions

- Candidates per cell: **S0 real-only, S1u25 uniform duplication, S1e25
  extreme oversampling, S2n25 history noise, S3fm25 Flow Matching**.
- Cells: 5 regions × downstream seeds 42/99 = 10; GRU; 2024 EP-0.
- Selected = argmin **2021 validation all-window MAE**, fixed before test
  inspection in the original protocol.
- `regret = EP0(selected) − min_s EP0(s)` in mm. The minimiser is the
  **test oracle**, non-deployable and winner's-curse optimistic.
- Random reference per cell = mean regret over the five strategies
  (expected uniform choice); always-S0/FM are fixed-policy regrets.
- MC: 200,000 independent uniform choices per cell, seed 20261210,
  conditional on observed test errors; ignores EP0 sampling uncertainty.

## 2. Recomputed headline values

| Quantity | Value |
|---|---:|
| Mean regret, validation rule | **2.0736 mm** |
| Mean expected random regret | **9.1015 mm** |
| Mean always-S0 regret | **9.6074 mm** |
| Mean always-FM regret | **3.6288 mm** |
| Cells ≤2.4 mm | **8/10** |
| Cells ≤2.5 mm | **9/10** |
| Largest non-failure regret (SEA ds99) | **2.4254 mm** |
| Gulf ds42 regret | **16.9651 mm** |

Per-cell regrets (mm): CHS 0/0; NY 0/0; Gulf 16.97/0; SEA 0.10/2.43;
Thames 0/1.25. Validation selects FM 6/10; S1e25 once, S1u25 once, S0
twice.

## 3. Random-selection distribution

Mean regret under uniform random choice: mean 9.10 mm, SD 5.82,
5/50/95% = **1.41 / 9.96 / 17.96 mm**.

- `P(mean regret ≤ 2.07 mm) = 0.1399` — the validation rule's **average**
  regret is not unusually small at the 5% level under this null.
- `P(≥9 cells within 2.5 mm) = 0.0473` — the **count** of near-zero
  regrets is marginal at 5%.
- These are different statistics, not contradictory results. The null
  is exchangeable across strategies and ignores the strong validation–test
  association (pooled Pearson 0.934, Spearman 0.840; mean within-cell
  Spearman 0.63), so it is not a calibrated model of selection skill.
- Much of the advantage over always-FM comes from avoiding Thames, where
  FM has the worst validation MAE in both seeds.

## 4. Gulf seed-42 failure

Validation selected FM at 0.0927 m, 6.4 mm below the next strategy; test
EP0 0.1515 m vs S0 0.1345 m. Gulf S0 itself differs by **33.18 mm**
between ds42 (0.1345) and ds99 (0.1677), exceeding the 16.97 mm regret.
With 1 failure/10 cells, Clopper–Pearson 95% for the failure probability
is **[0.25%, 44.50%]**. No per-event post-mortem or validation event-span
values exist; no mechanism is claimed.

## 5. Was there post-hoc tuning?

The stored rule is singular and pre-declared; the artifact contains only
validation **all-window** MAE, so no alternative criterion can be
evaluated from frozen data. This wave explicitly did not compute or
select a new rule after seeing test results. The earlier paper's
"stronger, more transferable statement" was removed; current wording:
**informative but fallible**, with mixed null evidence and no claim of
confirmed selection skill.

## 6. Answer to the Owner's question

The 2.07 vs 9.10 mm figures are exactly reproducible. They support a
descriptive advantage over blind/always-real-only choices, and a modest
advantage over always-FM (3.63 mm), but **not** a clean significance claim
for mean selection skill: the random-null tail probability is 0.140.
The 9/10 near-oracle statement must carry the 2.5 mm threshold, the 8/10
at 2.4 mm count, the small-n failure interval and the oracle caveat.
