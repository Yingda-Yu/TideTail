# SCIENCE UPGRADE P1.1 — Corrected Generator Fidelity (Frozen P2 Checkpoints)

**Owner mandate** (2026-11-30): proceed with the frozen 70 P2 fidelity
checkpoints, NO generator retraining; reconstruct each architecture, verify
SHA256 and required inference state, test sampling compatibility; corrected
timestamps; legitimate 2024-only test period; declared season convention;
actual POT event IDs (not 168 h origin separation); three separated
evaluations; small-n extreme strata descriptive/INCONCLUSIVE; pooled KS
descriptive only; historical gate preserved for traceability; Diffusion-TS
limitation explicit; new versioned results, no Wave 3.0 overwrite.

**Artifacts**:
- `data/results/p1_generator_fidelity_corrected.json` (+ `.csv`)
- `scripts/p1_fidelity_corrected.py`
- `data/logs/p1_fidelity_corrected.log`
- Baseline for this phase: commit `a6a63ed` (P0 residuals cleared).

## 1. Reconstruction and sampling compatibility (70/70 cells)

Every (region x family x gen-seed) checkpoint from
`data/results/fidelity_checkpoints/` was re-hashed (all 70 SHA256 match the
P1.0 provenance registry / baseline manifest), rebuilt into its original
architecture (`VelocityTCN`, `ConditionalVAE`, `TimeGrad`+`TimeGradDenoiser`,
`Diffusion`+`TemporalDenoiser`, `ConditionalWGANGP`,
`DiffusionTS`+`ResidualDenoiser`) and loaded with `strict=True` (zero
missing/unexpected keys in every cell). Sampling reuses the exact closure
semantics of the original trainers (same per-sample normalisation, same
`seed_base` convention, same output space) and the seeded sampler was
verified deterministic (bit-equal repeat sample per cell).

**Verdict**: 67/70 `COMPATIBLE`; **3 `INCOMPATIBLE_NAN_OUTPUT`** — the
frozen `diffusion_ts` checkpoints for ny_bight seed42, us_gulf_coast seed42
and southeast_australia seed99 contain NaN weights (3/10 diffusion_ts
checkpoints). This is not a reconstruction defect: the frozen
`wave30_generator_fidelity.json` shows scale_ratio = NaN for EXACTLY these
three cells, i.e. the historical run hit the same corrupt inference state.
No metric was fabricated; gate statuses remain verbatim (REJECTED with
failed checks). Provenance flag: checkpoint saving during Wave 3.0 did not
guard against NaN weights — a recording defect, not re-tried here
(no-retraining mandate).

## 2. Season convention (declared, verified)

**Declared convention**: forecast origin = window start + 96 h (first
target hour); strata assigned by the origin month under local
meteorological seasons (southern-hemisphere relabelling). Discordance vs
history-start labelling: 1–5 windows per region across all strata, at most
2 extreme windows (payload `season_discordance` per region). The P0.2
corrected selection helpers (actual elapsed hours, joint declustering
across seasons) are reused unchanged.

## 3. POT event mapping (actual event IDs)

Extreme/moderate windows are mapped to `multiyear_declustering.json`
clusters by forecast-origin-inside-[start,end] — the same rule as the
forecasting task. Cluster peak times are computed from the residual
timeline (the manifest stores peak magnitude only). Windows of one long
storm share one event ID and are never treated as independent. Per region
133–171 POT events (all years); every extreme stratum window maps to an
event (0 unmatched).

## 4. E1 — Historical corrected stratified protocol (gate preserved)

All per-stratum metrics use `tidetail.quality.evaluate` unchanged — the
historical Wave 3.0 gate (hard window [0.5, 2.0] + warnings; statuses
ACCEPTED / INCONCLUSIVE / REJECTED) is preserved. The frozen wave30
verdicts are embedded verbatim in the payload (`historical_gate`, SHA256
recorded) for traceability.

Corrected assessment (pooled over 10 cells per family; full detail in the
JSON):

| family | extreme scale (mean [range]) | extreme gate | background scale | moderate scale |
|---|---|---|---|---|
| flow_matching | 0.79 [0.34, 1.23] | 7 INCONCLUSIVE / 3 REJECTED | 1.52 | 0.90 |
| tail_aware_fm | 0.80 [0.35, 1.22] | 7 INCONCLUSIVE / 3 REJECTED | 1.52 | 0.90 |
| cvae | 1.02 [0.84, 1.21] | 5 ACCEPTED / 4 INCONCL / 1 REJ | 1.25 | 1.00 |
| timegrad | 2.9e4 (explodes) | 10 REJECTED | explodes | 5.9e5 |
| ddpm_cond | 1.37 [0.77, 2.79] | 5 INCONCL / 5 REJECTED | 1.36 | 0.99 |
| wgan_gp | 1.47 [1.20, 1.99] | 9 REJECTED / 1 INCONCL | 1.10 | 0.99 |
| diffusion_ts | NaN on 3 cells / 1.42 [1.14, 1.81] else | REJECTED | 1.15 | 0.97 |

Differences vs the historical wave30 numbers (e.g. FM extreme scale
0.7–1.7 historical vs 0.34–1.23 corrected) come from the corrected
selection: forecast-origin season assignment, joint declustering across
seasons, and 2024 timeline indices — the historical gate itself is NOT
re-litigated; both verdicts coexist in the artifacts.

**The historical gate verdict (per stratum) is traceability-only.** The
corrected assessment is: under the declared convention the residual-native
families are gate-INCONCLUSIVE on extremes (scale collapse below the 0.5
hard window in the worst cells) and the historical rejections of timegrad
(exploding AR sampling), wgan_gp (over-dispersive extremes) and
diffusion_ts (3 corrupt checkpoints, otherwise over-dispersive extremes)
are reproduced. Pooled KS p-values and Wasserstein distances POOL DRAW
CONDITIONED ON THE SAME HISTORY — they are descriptive diagnostics only,
never evidence of equivalence and never an independence-valid rejection
criterion (P0.3 contract restated in the payload).

## 5. E2 — Maximum-defensible event-level evaluation

One representative window (highest target peak) per POT event. The extreme
strata contain only **2–3 events per region** (2024 has few POT clusters;
joint declustering leaves 1–4 extreme windows per region). **All E2
extreme cells are `INCONCLUSIVE_SMALL_N`** (n_events < 10) and are
descriptive only — no family is promoted or demoted on event-level
fidelity. Moderate-tail event-level counts are likewise reported with the
same flag when below the threshold.

## 6. E3 — Background and moderate-tail evaluation

Reported per family per seed in the payload (`all_background`,
`all_moderate_tail`, plus per-season background strata). Scale ratios
cluster near 1.0 for the residual-native families on moderate windows and
1.1–1.5 on background windows (over-dispersion), with the same family
ordering as E1.

## 7. Diffusion-TS target-semantics limitation (explicit)

Diffusion-TS is trained/conditioned on TOTAL water and its samples are
reconstructed to residual space by tide subtraction before scoring. Its
residual-space scores are therefore not directly comparable to the
residual-native families and no cross-family ranking including diffusion_ts
is drawn (limitation carried from the paper; restated in the payload's
`interpretation_contract`).

## 8. Compliance summary

- No retraining; no Wave 3.0 artifact modified (frozen JSON untouched).
- Small-n extreme strata: descriptive/INCONCLUSIVE only.
- Pooled KS: descriptive only.
- Historical gate: preserved + embedded; corrected assessment separated.
- New versioned artifacts: `p1_generator_fidelity_corrected.{json,csv}`.
