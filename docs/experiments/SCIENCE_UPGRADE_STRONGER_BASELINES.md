# SCIENCE UPGRADE P2.1 — Stronger Forecasting Baselines

**Owner-authorized bounded P2** (queue SU-P2-01): stronger baselines —
persistence, linear, one modern lightweight architecture — in two
contrasting regions, with validation-only budget calibration.

**Artifacts**: `data/results/p2_stronger_baselines.{json,csv}`,
`scripts/p2_stronger_baselines.py`, `data/logs/p2_stronger_baselines.log`.

## 1. Design (declared before evaluation)

- **Regions (contrasting pair)**: Charleston (best-powered US west-Atlantic
  event set) and Thames (European shelf regime with the historical
  reversal anomaly).
- **Baselines**: persistence (last observed history value, flat 72 h —
  semantics verified against the stored `baselines_v2` arrays);
  multi-output linear ridge (96 h history → 72 h residual; alpha grid
  {1e-3…100} calibrated on 2021 validation only); LightGBM (modern
  lightweight: stacked rows [96 h history + lead index], ~1.08 M training
  rows, frozen grid {num_leaves 31 × estimators 300/800}, learning rate
  0.05, objective L1 — calibrated on 2021 validation only).
- **Validation-only budget calibration**: hyper-parameters are chosen by
  2021 validation all-window MAE; the 2024 test split is scored exactly
  once per selected configuration (ridge selected alpha 10.0 in
  Charleston, 0.001 in Thames; LightGBM selected 300 estimators in both).
- No GPU, no dataset expansion, serial heavy jobs.

## 2. Results (primary-2024 protocol, EP endpoints from P1.2 machinery)

| region | method | val MAE (2021) | EP-0 unit MAE (test) | EP-3 all-window MAE |
|---|---|---:|---:|---:|
| Charleston | persistence | 0.1738 | 0.2213 (13 units) | 0.1762 |
| Charleston | linear ridge | 0.0935 | **0.0924** | **0.0949** |
| Charleston | LightGBM | 0.1008 | 0.1011 | 0.1003 |
| Charleston | A0 GRU (anchor) | — | 0.1151 | — |
| Thames | persistence | 0.6479 | 0.7241 (8 units) | 0.6413 |
| Thames | linear ridge | 0.2130 | **0.2271** | 0.2128 |
| Thames | LightGBM | 0.2584 | 0.2648 | 0.2578 |
| Thames | A0 GRU (anchor) | — | 0.2012 | — |

Paired per-unit comparisons vs the A0 GRU seed42 anchor (A = baseline,
B = A0; delta = A0 − baseline; positive = A0 worse):

- **Charleston EP-0**: A0 is significantly WORSE than the linear ridge
  (delta +0.0227 m, CI [+0.0080, +0.0379]) and directionally worse than
  LightGBM (delta +0.0140, CI includes 0). A0 remains clearly better than
  persistence (delta −0.1062, significant).
- **Thames EP-0**: A0 is significantly better than ridge (delta −0.0259,
  CI [−0.0387, −0.0115]) and LightGBM (delta −0.0636, significant), and
  far better than persistence (−0.5229).

## 3. Scoped reading

1. A cheap linear ridge on the raw history is competitive with — and in
   Charleston significantly better than — the learned GRU downstream on
   event-span error. **The augmentation deltas measured in P1.2/P2.3 are
   differences between weak learners relative to this simple floor**, and
   the Charleston direction of the ridge-vs-GRU comparison reverses in
   Thames. No claim is made beyond the two evaluated regions.
2. The validation ranking (ridge < LightGBM in both regions) carries over
   to the test EP-0 ranking in both regions — consistent with, but not
   proof of, validation utility being informative for baseline selection.
3. LightGBM (the "modern lightweight" architecture) does not beat the
   linear ridge under the frozen validation-selected grid.

## 4. Budget compliance

CPU-only; two small declared grids (6 ridge alphas, 2 LightGBM configs);
test scored once per selected configuration; no new data; no GPU0; serial.
