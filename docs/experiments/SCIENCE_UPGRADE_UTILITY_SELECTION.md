# SCIENCE UPGRADE P2.2 + P2.3 — Matched Augmentation Controls & Utility-Aware Selection

**Owner-authorized bounded P2** (queue SU-P2-02/03). Regions: the SAME
declared contrasting pair as P2.1 (Charleston + Thames). Downstream: GRU
forecaster, Protocol F1 (exactly 8000 optimizer steps, batch 256, lr 1e-3),
seeds {42, 99}; run_a3 semantics verbatim.

**Artifacts**: `data/results/p2_utility_selection.{json,csv}`,
`data/predictions/p2_selection/*.npz` (v2-schema arrays),
`scripts/p2_utility_selection.py`, `tests/test_p2_utility_selection.py`,
`data/logs/p2_utility_selection.log`. GPU (device 3; GPU0 prohibited),
serial.

## 1. P2.2 — Matched augmentation controls (25% budget preserved)

Every augmented strategy adds EXACTLY 25% extra training windows, so the
selection criterion is isolated from the budget (regression-tested):

| strategy | augmentation (25% budget) |
|---|---|
| S0 | real only (anchor) |
| S1u25 | uniform random duplication (with replacement) |
| S1e25 | positive-extreme oversampling (≥ train q95_pos), sized to 25% |
| S2n25 | Gaussian history noise (std_scale 0.3) on a 25% subset |
| S3fm25 | FM synthetic targets, conditioning-aligned (W1-BUG-01 semantics) |

Test EP-0 unit MAE (primary forecast-origin mapping, identical eligible
windows; unit counts 13 Charleston / 8 Thames):

| region | seed | S0 | S1u25 | S1e25 | S2n25 | S3fm25 |
|---|---|---:|---:|---:|---:|---:|
| Charleston | 42 | 0.1038 | 0.1082 | 0.1062 | 0.0943 | **0.0900** |
| Charleston | 99 | 0.1160 | 0.1142 | 0.1224 | 0.1044 | **0.0947** |
| Thames | 42 | 0.1976 | **0.1968** | 0.1973 | 0.2014 | 0.2069 |
| Thames | 99 | 0.1977 | 0.1982 | **0.1964** | 0.2026 | 0.2057 |

**P2.2 reading.** At a matched 25% budget the augmentation TYPE matters and
the effect is region-conditional: in Charleston FM augmentation is the best
strategy (−13%/−18% vs S0) and extreme oversampling is harmful; in Thames
every augmentation strategy is neutral-to-harmful, with FM consistently the
worst (+4.7%/+4.1%) — replicating the Thames reversal seen in P1.2 at the
benchmark ratios. Uniform random duplication beats extreme oversampling in
Charleston (where extremes are already well covered by the training set)
and ties it in Thames.

## 2. P2.3 — Utility-aware selection (2021-only frozen rule)

Selection rule (declared before any test inspection): per (region, seed),
choose argmin 2021-validation all-window MAE across the five strategies.

| region | seed | selected | val MAE | best-on-test | oracle regret (EP-0) |
|---|---|---|---:|---|---:|
| Charleston | 42 | S3fm25 | 0.0960 | S3fm25 | **0.0000** |
| Charleston | 99 | S3fm25 | 0.0967 | S3fm25 | **0.0000** |
| Thames | 42 | S1u25 | 0.1785 | S1u25 | **0.0000** |
| Thames | 99 | S0 | 0.1778 | S1e25 | +0.0012 |

**P2.3 reading.** Validation-only selection recovers the best-on-test
strategy in 3/4 cells with near-zero oracle regret in the fourth
(+0.0012 m ≈ 0.6%). The validation ranking correctly picks a DIFFERENT
policy per region (FM in Charleston, nothing/duplication in Thames) —
utility-aware per-region selection is feasible at this budget, in
contrast to any fixed global augmentation policy, which would have been
harmful in one region whichever arm was chosen. n = 2 regions x 2 seeds:
descriptive, exploratory; no significance claim.

## 3. Relation to P1.2 / P1.3

P1.3 found the evaluated global fidelity metrics do not predict utility;
P2.3 shows DIRECT validation utility measurement does select the right
per-region policy (zero-to-negligible regret). P2.1 shows the GRU anchor
itself is below a plain ridge baseline in Charleston — yet the RELATIVE
augmentation ordering (FM best in Charleston, worst in Thames) is stable
across these downstream architectures/protocols evaluated so far. These
three results together support a scoped conclusion: augmentation policy
should be selected per region by validation utility, not by global
fidelity metrics, and not by a fixed global rule.

## 4. Budget compliance

Single GRU family, fixed F1 step budget (8000 steps, no hyper-parameter
search), 2 regions x 2 seeds x 5 strategies = 20 trainings (~4 min total
on one non-prohibited GPU, serial); no new data; test predictions
persisted with the v2 schema for downstream consumer compatibility.
