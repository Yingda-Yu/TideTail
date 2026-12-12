# P4 — Independent Future-Period Validation Feasibility Report (SU-P4-01)

**Mandate**: a genuinely untouched post-2024 test would materially
strengthen the paper; NO automatic data download; NO scope expansion;
Owner authorization gate before any acquisition or evaluation. If no
suitable untouched period exists, state the limitation explicitly. The
manuscript must remain valid without this optional extension.

**Verdict: FEASIBLE (conditional)** — all five regions have public,
continuously operating gauge sources whose 2025 (and partial 2026) hourly
data are expected to be retrievable under the same identities; the
residual definition is fully reproducible for any future date because the
tide component is a deterministic model (FES2022), not an observation.
Nothing from 2025/2026 has ever been accessed by this project. The gate
below must be cleared before any download.

## 1. Original gauge identities (from the frozen build metadata)

| region | gauge | network | source file (SHA256 recorded in target_tide_build_metadata.json) |
|---|---|---|---|
| south_atlantic_charleston | NOAA CO-OPS **8665530** (Charleston, SC) | NOAA Tides & Currents | `noaa_8665530_hourly.csv` |
| ny_bight | NOAA CO-OPS **8518750** (The Battery, NYC) | NOAA Tides & Currents | `noaa_8518750_hourly.csv` |
| us_gulf_coast | NOAA CO-OPS **8771450** (Galveston, TX) | NOAA Tides & Currents | `noaa_8771450_hourly.csv` |
| southeast_australia | BOM ABSLMP **Port Kembla** (station 68122) | Australian Bureau of Meteorology | `bom_abslmp_port_kembla_1991_2024` |
| thames_north_sea | IOC/UNESCO **SHEE** (Sheerness, UK) | IOC Sea Level Station Monitoring | `ioc_shee_history_raw.csv` |

## 2. Availability, licensing, datum, coverage (desk assessment; to verify
at acquisition time)

- **Public availability (expected)**: NOAA CO-OPS provides verified hourly
  water levels for 2025–2026 through its public API/export (US-government
  work, public domain). BOM ABSLMP hourly sea-level records are publicly
  downloadable (Australian government; attribution required, licence terms
  to be confirmed at download). IOC station monitor files for SHEE are
  public (UNESCO/IOC). All three sources have continuous operation through
  the present — no known discontinuation.
- **Licensing**: NOAA = US public domain; BOM/IOC = free for research with
  attribution (exact licence text to be captured at acquisition). No paid
  API involved. No licence change since the 2015–2024 build is known.
- **Vertical datum consistency**: the project target is
  `observed_total − deterministic_FES2022_tide` (non-tidal residual).
  For any future period the residual is reproducible by construction if
  (a) the same station datum is requested from the network (NOAA: station
  datum MLLW; BOM: AHD-relative local datum — must record the datum in the
  build metadata), and (b) the SAME FES2022 solution is used (deterministic
  model, valid for all dates; no re-fitting). Datum shifts (gauge
  maintenance) are a documented NOAA risk and must be checked via station
  datum history before ingestion.
- **Hourly coverage / missingness (expected)**: NOAA verified hourly series
  for the US stations historically ≈ complete (0 missing rows in this
  build); Port Kembla near-complete (31 rows missing in 10 y); Sheerness
  has substantial gaps (2,296 rows in 10 y, ~19% window loss — the window
  policy `exclude_any_window_with_a_missing_row; no_imputation` handles
  this and must be applied unchanged). Expected missingness in 2025–2026
  is of the same order; the protocol is robust to it by design.
- **Tide reconstruction compatibility**: FES2022 is deterministic and
  covers all future dates — fully compatible; no new tidal analysis
  needed.
- **Expected event counts**: 2024 POT cohorts (per-year retrospective q95,
  same declustering rule) contained 11–15 clusters per region; one to two
  additional years should provide roughly **10–30 POT events per region**,
  roughly doubling the event-level endpoint sample relative to the
  2024-only protocol (currently 6–15 units) — the single largest
  statistical gain available to this project.
- **Prior use — untouched status**: the project's entire data scope ends
  **2024-12-31T23:00Z** (all five `region_manifest_v1.json` records); no
  split, threshold, model, augmentation or analysis has ever accessed any
  2025/2026 observation. The period is genuinely untouched.

## 3. Proposed evaluation protocol (FROZEN DRAFT — freeze before any data
access; declared 2026-12-02)

1. Test period: 2025-01-01T00Z onward (through the latest date available
   at acquisition; 2026 partial data included if hourly coverage allows a
   clean chronological cut).
2. NO retraining, NO threshold re-derivation on future data for model
   inputs: all models and generators stay frozen at the Wave 3.2.1 / P2
   checkpoints; the future period is TEST-ONLY.
3. Window policy, 96 h history + 72 h target, no imputation, strict
   window containment — unchanged.
4. POT cohort for the future period: per-year q95 on that year's own
   residuals (the SAME retrospective cohort rule used for 2022–2024),
   168 h declustering — declared now, before data access.
5. Endpoints: EP-0/1A/1B/2/3/4/5 as frozen in
   `docs/audits/EVENT_ENDPOINT_AUDIT.md` §4, plus the P2.3 per-region
   selection policy evaluated out-of-time.
6. Inference: event-level paired bootstrap as in P1.2; group results by
   region; multiplicity handled per the P0 family corrections. All
   results are prospective-relative but still exploratory (single future
   period, no preregistered confirmatory hypothesis test).
7. Verification of untouched status at acquisition: confirm the source
   files' date ranges start after 2024-12-31; record SHA256 before any
   processing.

## 4. Owner authorization gate (required before any download)

- [ ] Approve acquisition of NOAA 8665530 / 8518750 / 8771450 verified
  hourly 2025–2026 water levels (public API, no cost).
- [ ] Approve acquisition of BOM ABSLMP Port Kembla 2025–2026 hourly.
- [ ] Approve acquisition of IOC SHEE 2025–2026 hourly.
- [ ] Confirm the frozen protocol in §3 (or amend before freeze).
- [ ] Approve storage footprint (≈ 3 × 10 MB CSV + derived arrays < 1 GB).

Without approval, the limitation is stated explicitly in the manuscript:
**the evaluation is retrospective on 2015–2024 data with chronological
splits; no genuinely untouched future period was available at submission
time.** The manuscript remains valid without this extension.
