# SCIENCE UPGRADE P1.2 — Forecasting Endpoint Evaluation (EP-0 … EP-5)

**Owner mandate** (2026-11-30): evaluate EP-0/1A/1B/2/3/4/5 on verified
existing prediction arrays; identical eligible windows across compared
methods; no reconstruction of peak/timing/lead-time metrics from aggregated
event MAE; zero eligible events → explicit NOT_EVALUATED with null event
MAE; expanded-split arrays missing → complete the valid historical
analyses and prepare a minimal reproduction plan within the authorized P2
budget; no duplicate or unapproved training.

**Artifacts**:
- `data/results/p1_forecast_endpoints.json` (+ `.csv`)
- `scripts/p1_forecast_endpoints.py`, `scripts/make_p1_endpoint_figures.py`
- Figures `paper/figures/F13_p1_ep0_unit_mae.png`, `F14_p1_paired_delta_ci.png`
- Endpoints frozen in `docs/audits/EVENT_ENDPOINT_AUDIT.md` §4.

## 0. Data basis and availability verdict (from P1.0)

The ONLY stored downstream prediction arrays are the primary-2024
protocol arrays (`data/predictions/v2`, 170 downstream + 30 baseline
files, all SHA256-verified against the baseline manifest; category B
expanded 2022–2024 arrays were never persisted). Per the mandate, P1.2
therefore completes the valid historical analyses below and records the
reproduction plan (§6); no training was launched.

## 1. Conventions and verification (declared before evaluation)

- **Forecast origin** = window start + 96 h (first target hour); window
  timestamps in the arrays are window STARTS.
- **Event mapping — convention divergence found and resolved.** The v2
  arrays' stored `event_ids` condition events on the WINDOW START lying
  inside the POT cluster span (verified: agreement 1.0 with the stored
  ids under that rule), NOT on the forecast-origin rule used by the
  expanded pipeline and the frozen endpoint definitions (agreement with
  the primary rule is only 0.11–0.80 per region). Resolution: the
  **declared forecast-origin mapping is PRIMARY**; the stored mapping is
  additionally evaluated as `EP-0_historical_stored_event_ids` for
  traceability — it reproduces the benchmark's own bootstrap point MAE
  (0.10893 vs 0.10872 m for ny_bight A3 FM s42 r0.5).
- **Eligibility is computed ONCE per region** from observation/event
  structure only — every compared method is scored on IDENTICAL eligible
  windows.
- **EP-1A** (origin strictly before onset AND horizon intersects the
  exceedance span) uses a next-upcoming-cluster rule and deliberately does
  NOT require an event mapping (pre-onset windows are outside every span
  by construction). **EP-1B** (origin before peak) uses the window's
  in-span cluster, else the next upcoming cluster. **EP-2** requires the
  in-span cluster's peak inside the 72 h target. Lead-time bins for
  EP-4: 6/12/24/48/72 h (column h−1; first column = 1 h ahead).
- **EP-5** threshold is TRAIN-DERIVED: q95 of 2015–2020 train-split hourly
  residuals (0.44–0.52 m US regions, 1.12 m SE Australia, 3.90 m Thames —
  consistent with the declustering manifest's per-year q95 3.87–4.00 m).
  Exceedance is POSITIVE (direction-aware), window-level; window-level
  base rates are reported (a 72 h window exceeds an hourly threshold with
  high probability in high-variance regions: Thames observed-exceedance
  base rate 66%).
- **Zero-eligible rule**: `NOT_EVALUATED` with null unit MAE (never 0.0);
  comparisons are skipped on null cells.

## 2. Sample coverage (before performance, per mandate)

| region | test windows | units (primary mapping) | EP-0 windows | EP-1A windows | EP-1B windows | EP-2 windows |
|---|---:|---:|---:|---:|---:|---:|
| Charleston | 8,601 | 13 | 2,187 | 852 | 6,745 | 398 |
| NY Bight | 8,601 | 15 | 2,291 | 1,025 | 6,891 | 485 |
| Gulf | 8,601 | 11 | 1,540 | 710 | 6,973 | 468 |
| SE Australia | 8,601 | 6 | 798 | 426 | 8,081 | 197 |
| Thames | 8,601 | 8 | 4,422 | 462 | 4,339 | 210 |

Unit counts are 6–15 per region — **small-n; all comparisons are
exploratory** (the retrospective/exploratory scope of the whole science
upgrade applies; nothing here is confirmatory inference).

## 3. Results — learned A0 vs persistence/seasonal baselines

A = baseline, B = A0_real_only (GRU seed42 anchor); delta = A0 − baseline
(negative = A0 better). Unit-level bootstrap B = 2000, leave-one-event-out
sensitivity recorded per comparison.

- **EP-0 event-span unit MAE**: A0 beats persistence in 5/5 regions
  (delta −0.017…−0.523 m, significant in 4/5; SE Australia n.s. at
  6 units) and beats the seasonal baseline in 5/5 (significant 4/5).
- **EP-3 all-window**: A0 beats persistence in 5/5 (all significant) and
  the seasonal baseline in 5/5 (all significant).
- The learned model's advantage is largest where baselines are weakest
  (Thames EP-0 delta −0.52/−0.24 m).

## 4. Results — augmentation arms vs the A0 anchor (delta = arm − A0)

Paired per-unit deltas on identical eligible windows; 20 cells per arm
(5 regions x GRU/TCN x 2 downstream seeds). Cell counts and per-region
means in the JSON `comparisons`; figures F13/F14. EP-0, primary mapping:

| arm | help | sig help | harm | sig harm |
|---|---:|---:|---:|---:|
| A1_oversampling | 9 | 3 | 11 | 2 |
| A2_history_noise | 13 | 5 | 7 | 3 |
| A3_fm_s42_ratio_0.1 | 14 | 3 | 6 | 3 |
| A3_fm_s42_ratio_0.25 | 16 | 8 | 4 | 2 |
| A3_fm_s42_ratio_0.5 | 16 | 9 | 4 | 4 |
| A3_fm_s99_ratio_0.1 | 18 | 5 | 2 | 0 |
| A3_fm_s99_ratio_0.25 | 16 | 7 | 4 | 4 |
| A3_fm_s99_ratio_0.5 | 16 | 7 | 4 | 4 |

**Per-region structure (dominant pattern).** FM augmentation (A3) is
help-leaning in Charleston / NY Bight / Gulf (mean deltas −0.005…−0.034 m,
often significant) and near-neutral in SE Australia, but consistently
HARMFUL in Thames under the primary mapping (mean deltas +0.004…+0.056 m,
frequently significant) — the same Thames reversal already observed in the
historical P3 arm set. Under the STORED mapping the same A3 arms are much
more mixed (help 11–15/20, sig help 2–6, sig harm 2–4): the two event
conventions disagree because the stored rule conditions a different window
population. A1 oversampling is genuinely mixed (9/11); A2 history-noise
helps Charleston/NY but harms Gulf/Thames cells.

- **EP-1A/EP-1B/EP-2**: same inconclusive pattern on smaller eligible
  sets (pooled 3,475 / 33,029 / 1,758 windows); EP-2 peak-timing errors
  are dominated by sampling within long exceedance spans.
- **EP-4 lead-time**: MAE grows smoothly with horizon in every arm; no
  arm-specific lead-time advantage beyond seed noise.
- **EP-5 detection**: learned models recover 30–47% of observed
  exceedance windows at precision 0.85–1.0 (precision high because the
  learned residual field is smooth; recall bounded by the window-level
  base rate); no arm separates from the A0 anchor beyond seed noise.

**Verdict (scoped, exploratory).** FM augmentation shows a regionally
structured, mapping-sensitive descriptive signal (help in 3–4 US/
Australian regions at all ratios; consistent harm in Thames), but no
endpoint shows a robust uniform effect across regions and mappings, and
unit counts are 6–15. **Augmentation benefit remains INCONCLUSIVE at the
2024-only budget; nothing here is confirmatory.**

## 5. Interpretation contract

- All comparisons are retrospective and exploratory (small-n, 2024 only).
- The two event-mapping conventions are reported side by side; no claim is
  attached to either alone.
- No peak/timing/lead-time metric is reconstructed from aggregated MAE:
  EP-2/EP-4 are computed from raw prediction rows directly.
- NOT_EVALUATED cells carry nulls; no downstream consumer can convert them
  into artificial zero errors (P0-1.3 consumer audit holds).

## 6. Minimal reproduction plan for expanded-split arrays (P2 budget)

Expanded (2022–2024) endpoint evaluation requires persisting downstream
prediction arrays. Minimal plan, within the previously authorized P2
budget: during a rerun of `wave28_expanded_eval` / wave30 evaluation
passes, save per-window `npz` arrays (pred/obs/tide/timestamps/event_ids)
for the 5 regions x {A0, A3_fm_s42_ratio_0.1/0.25, A3_fm_s99_ratio_0.1}
x {gru} — estimated storage ≈ 40 GB; ~1 GPU-day serial (GPU0 prohibited).
No new training arms; reuses the authorized expanded-split downstream
budget (artifact persistence only). The task is queued behind P2
priorities and does NOT run in P1.
