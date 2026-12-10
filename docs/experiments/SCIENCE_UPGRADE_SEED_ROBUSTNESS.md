# SCIENCE UPGRADE P3 — Seed & Mechanism Robustness (CORRECTED, P3.1)

> **REPAIR NOTE (2026-12-04)**: the original P3 protocol had a 100%
> augmentation budget (claimed 25%), process-randomized bootstrap seeds,
> and two invalid feature definitions. The full repair audit is
> [P3_1_PROTOCOL_REPAIR.md](../audits/P3_1_PROTOCOL_REPAIR.md); the
> historical (invalid) run is preserved as
> `data/results/p3_seed_robustness_100pct_historical.{json,csv}`. This
> document reports ONLY the corrected results
> (`data/results/p3_seed_robustness_25pct_corrected.{json,csv}`).

**Design** (queue SU-P3-01, owner-authorized): Standard FM, declared
contrasting pair (Charleston + Thames); generator-seed coverage raised
from ONE (the P2 audit established P2 consumed only generator seed 42)
to FOUR with predetermined additional seeds {2, 3, 5} (never
performance-selected; exact 6-new-generator-training cap honoured).
Recipe faithful to the existing A3 checkpoints (2 epochs / batch 256 /
lr 1e-3, verified against checkpoint `history`). Downstream: GRU
Protocol F1 (8000 steps) x 2 downstream seeds per (region x generator
seed); **exact 25% matched augmentation** via
`strategy_train_set("S3fm25")` asserted before every fit; S0 anchors
reused from P2. Storm-group cluster CIs (48 h single-linkage rule).

## 1. Corrected per-generator-seed effects (EP-0, identical windows)

**Charleston — FM augmentation beneficial in ALL cells (10/10 sign
consistent across generator seeds 42/2/3/5):** deltas −0.0063..−0.0228 m;
5/6 new cells individually significant (unit and storm-group CIs agree);
downstream-initialization variance (1.8e-5) dominates generator-seed
variance (8.8e-6).

**Thames — FM augmentation harmful in ALL cells (10/10), magnitude
STABLE:** deltas +0.0064..+0.0113 m (gen-seed means 0.0081–0.0095;
gen-seed var 4.0e-7, downstream-seed var 3.8e-9); 5/6 cells significant.

## 2. Withdrawn claim

The historical P3 report's headline finding — "Thames harm magnitude is
generator-seed sensitive (~6×: +0.059 vs P2's +0.009)" — is WITHDRAWN.
The +0.059 was an artifact of the unintended 100% augmentation budget.
Under the corrected protocol, Thames deltas (+0.0064..+0.0113) reproduce
P2's generator-seed-42 values (+0.0080/+0.0093). The direction contrast
(Charleston benefit vs Thames harm) survives on 16/16 matched cells; the
magnitude-variation story does not.

## 3. Corrected mechanism features (descriptive only, n = 2 regions x 4
generator seeds — INCONCLUSIVE, hypothesis-generating)

* Valid conditional diversity (8 trajectories per same history):
  Charleston 0.153–0.173 m vs Thames 0.396–0.432 m — Thames generators
  produce more diverse draws. Grouped contrast, not a mechanism claim.
* Separate scale diagnostics (std ratio 0.93–1.13; peak-mean ratio
  0.90–1.06; peak-q95 ratio 0.79–1.28; mean bias −0.094..+0.049 m; tail
  exceedance ratio 0.79–1.28): no scale defect is indicated, but no
  single near-1.0 ratio is treated as a certificate either.
* `cross_history_generated_difference` (renamed; was mislabelled
  conditional diversity): Charleston 0.195–0.273 m, Thames 0.482–0.606 m.
* Raw gauge missingness (build metadata, not filtered windows): Thames
  2,296 rows / 10 y; Port Kembla 31; US stations 0. Affects S0 and
  augmented arms equally.

## 4. Scoped conclusions

1. Direction robustness: Charleston benefit and Thames harm hold across
   4 generator seeds x 2 downstream seeds (16/16 cells).
2. Effect magnitudes are stable under the matched 25% budget; the
   earlier seed-sensitivity claim was a protocol artifact.
3. Deployment guidance unchanged and strengthened: per-region
   validation-based selection (Study D), not a fixed augmentation rule.
4. Mechanism evidence remains descriptive/inconclusive; the
   severity–diversity contrast is a hypothesis for future work.

## 5. Budget compliance

6 new generator trainings (exact cap, historical run, unchanged and
reused); 12 corrective downstream fits (zero generator retraining);
GPU3 serial (~2 min); no new data; no performance-selected seeds.
