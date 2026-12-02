# SCIENCE UPGRADE P3 — Targeted Seed & Mechanism Robustness

**Owner-authorized** (queue SU-P3-01, max 6 new generator trainings — the
exact cap used). Standard FM, declared contrasting pair (Charleston +
Thames); generator-seed coverage raised from two to five with THREE
ADDITIONAL PREDETERMINED seeds **{2, 3, 5}** (never performance-selected).
Recipe faithful to the existing A3 checkpoints (`train_gen_bench.
train_flow_matching`, 2 epochs / batch 256 / lr 1e-3 — verified against
the `history` field of the frozen checkpoints). Downstream reuses samples
across seeds: GRU Protocol F1 (8000 steps) x 2 downstream seeds per
(region x generator seed); S0 anchors reused from P2 (no retraining).

**Artifacts**: `data/results/p3_seed_robustness.{json,csv}`,
`data/checkpoints/p3_new/*.pt` (6 new generators, provenance embedded),
`data/predictions/p3_robustness/*.npz` (v2-schema arrays),
`scripts/p3_seed_robustness.py`. GPU3, serial, ~5 min total. No new data.

## 1. Per-generator-seed effects (EP-0, identical eligible windows)

Every cell is the paired event-level delta vs the region's S0 anchor at
the same downstream seed (12 cells = 2 regions x 3 gen seeds x 2 ds seeds):

**Charleston — FM augmentation beneficial in ALL cells (10/10 sign
consistent across gen seeds 2/3/5 + 42/99):**

| gen seed | ds 42 delta [CI95] | ds 99 delta [CI95] |
|---|---|---|
| 2 | −0.0065 [−0.0142, +0.0023] | **−0.0169 [−0.0274, −0.0058]** |
| 3 | −0.0066 [−0.0181, +0.0045] | **−0.0169 [−0.0297, −0.0038]** |
| 5 | −0.0040 [−0.0113, +0.0034] | **−0.0143 [−0.0254, −0.0030]** |

Per-cell CIs mostly cross 0 at ds42; the ds99 cells are individually
significant. Direction is fully consistent; the Charleston benefit is
robust to generator-seed resampling (variance across gen seeds 1e-6),
with downstream-initialization variance (2.7e-5) dominating the
per-cell uncertainty.

**Thames — FM augmentation harmful in ALL cells, with a LARGER magnitude
than P2.2:**

| gen seed | ds 42 delta [CI95] | ds 99 delta [CI95] |
|---|---|---|
| 2 | +0.0669 [+0.0574, +0.0768] | +0.0577 [+0.0473, +0.0675] |
| 3 | +0.0587 [+0.0476, +0.0691] | +0.0621 [+0.0515, +0.0715] |
| 5 | +0.0590 [+0.0453, +0.0716] | +0.0586 [+0.0474, +0.0693] |

All 6 cells significant and same-signed (gen-seed means 0.0588–0.0623;
gen-seed var 2e-6 > ds var 1e-6 — the degradation is systematic across
generator seeds).

## 2. The new finding: harm MAGNITUDE is generator-seed sensitive

P2.2 (frozen generator seeds 42/99) measured Thames FM harm at
+0.0093/+0.0080 m; the new predetermined seeds measure +0.059 m — a
~6x difference. Scale sanity is verified (generator dispersion ratios
0.90–1.06; conditional diversity in the plausible range), so this is a
genuine generator-seed effect, not a scale bug. Reading: the DIRECTION
of the Thames FM effect (harm) is robust across all five generator
seeds, but its MAGNITUDE is not a stable quantity — no precise harm
figure should be quoted for Thames; only the qualitative reversal
vs Charleston is defensible. This is exactly the kind of
seed-conditional instability the P3 mandate anticipated, and it
strengthens the case for validation-based per-region selection (P2.3)
over any fixed policy with a point-estimated effect size.

## 3. Mechanism features (existing evidence, grouped, descriptive only)

n = 2 regions x 5 generator seeds — all associations below are
DESCRIPTIVE / INCONCLUSIVE; no significance tests, no causal mechanism
claims:

- Charleston (FM helps): higher forecast difficulty in absolute terms is
  NOT the discriminator (Thames is harder by test-obs MAE). The contrast
  tracks the feature pair {lower event severity (train q95_pos 0.51 m vs
  3.92 m; lower peak mean), lower generator conditional diversity
  (0.20–0.27 m vs 0.48–0.61 m)} — Charleston's synthetic targets stay
  close to real conditions, Thames' diverse draws apparently inject
  conditions the forecaster overfits. Historical-volatility and
  missing-data features show no contrast (Thames' higher missingness
  predates FM and affected S0 equally).
- Generator dispersion ratio is ~1 in both regions, so the effect is not
  a scale artifact.
- Grouped analysis only (per-region): with 2 regions no cross-region
  regression is estimable; the feature contrast is reported as a
  hypothesis for future work, not a mechanism finding.

## 4. Conclusions (scoped)

1. The Charleston benefit and Thames harm of FM augmentation are
   DIRECTION-robust across generator seeds (10/10 and 6/6 cells).
2. Effect magnitudes are generator-seed sensitive (Thames harm varies
   ~6x) — point-effect claims are not defensible; per-region validation
   selection remains the right deployment rule.
3. Uncertainty decomposition: downstream-initialization variance
   dominates in Charleston; in Thames the systematic across-seed shift
   dominates. Event-level paired CIs are reported per cell.
4. Mechanism evidence is descriptive only and inconclusive; the
   severity-diversity contrast is a hypothesis, not a finding.

## 5. Budget compliance

6 new generator trainings (exact cap), 12 downstream GRU trainings
(F1, fixed 8000 steps), all on GPU3 serial in ~5 min; generator seeds
predetermined; no dataset expansion; no performance-selected seeds.
