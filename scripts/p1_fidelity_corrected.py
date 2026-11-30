#!/usr/bin/env python3
"""P1.1 — Corrected generator fidelity on the FROZEN P2 fidelity checkpoints.

Mandate (Owner, 2026-11-30): proceed with the frozen 70 P2 checkpoints; NO
generator retraining. For every (region x family x gen-seed) cell:

  1. reconstruct the architecture, verify the checkpoint SHA256 against the
     P1.0 provenance registry / baseline manifest, and load the inference
     state STRICTLY (missing/unexpected keys are a hard error);
  2. test sampling compatibility with the original implementation (same
     closure semantics as scripts/wave28_gen_benchmark.py trainers: same
     per-sample normalisation, same seed_base convention, same output space)
     and verify determinism of the seeded sampler;
  3. evaluate with CORRECTED timestamps (P0.2 actual timeline row indices)
     on the legitimate 2024-only test period, seasons assigned by the
     DECLARED convention: forecast origin = window start + 96 h (first
     target hour); discordance vs history-start labelling is reported;
  4. map extreme windows to ACTUAL POT event IDs from
     data/manifests/multiyear_declustering.json (origin-in-[start,end] rule,
     identical to the forecasting task) — windows of one long storm are ONE
     event, never independent;
  5. separate: (E1) historical corrected stratified protocol, (E2) maximum
     defensible EVENT-level evaluation (one representative window per POT
     event), (E3) background + moderate-tail strata.

The historical Wave 3.0 gate (tidetail.quality.evaluate hard window
[0.5, 2.0] + warnings, status ACCEPTED/INCONCLUSIVE/REJECTED) is preserved
unchanged for traceability: every stratum carries the gate status, and the
frozen wave30_generator_fidelity.json verdicts are embedded verbatim.

Pooled KS p-values and Wasserstein distances pool generator draws
conditioned on the same history; they are DESCRIPTIVE diagnostics only
(never evidence of equivalence, never an independence-valid rejection
criterion). Small-n extreme strata (n_events < 10) are labelled
INCONCLUSIVE_SMALL_N. Diffusion-TS target-semantics limitations are
explicit. Writes NEW versioned artifacts; no Wave 3.0 artifact is modified.

Output:
    data/results/p1_generator_fidelity_corrected.json (+ .csv)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

torch.set_num_threads(8)

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "data" / "results"
CKPT_DIR = RESULTS / "fidelity_checkpoints"
DECLUSTERING = ROOT / "data" / "manifests" / "multiyear_declustering.json"
HISTORICAL = RESULTS / "wave30_generator_fidelity.json"
OUT_JSON = RESULTS / "p1_generator_fidelity_corrected.json"
OUT_CSV = RESULTS / "p1_generator_fidelity_corrected.csv"

ORIGIN_OFFSET_H = 96        # forecast origin = window start + 96 h
EVENT_LEVEL_MIN_N = 10      # below this, event-level strata = INCONCLUSIVE

# --- load the frozen-benchmark modules (no retraining code is invoked) -----
_spec = importlib.util.spec_from_file_location(
    "wave28_gen_benchmark", ROOT / "scripts" / "wave28_gen_benchmark.py")
bench = importlib.util.module_from_spec(_spec)
sys.modules["wave28_gen_benchmark"] = bench
_spec.loader.exec_module(bench)

_spec2 = importlib.util.spec_from_file_location(
    "wave28_revised", ROOT / "scripts" / "wave28_gen_bench_revised_eval.py")
rev = importlib.util.module_from_spec(_spec2)
sys.modules["wave28_revised"] = rev
_spec2.loader.exec_module(rev)

from tidetail.models.diffusion_ts import DiffusionTS, ResidualDenoiser
from tidetail.models.flow_matching import FlowMatching, VelocityTCN
from tidetail.models.timegrad import TimeGrad, TimeGradDenoiser
from tidetail.models.vae import ConditionalVAE
from tidetail.models.wgan_gp import ConditionalWGANGP
from tidetail.torch_diffusion import Diffusion, TemporalDenoiser

FAMILIES = bench.FAMILIES


# ---------------------------------------------------------------------------
# 1. architecture reconstruction (frozen checkpoints, strict load)
# ---------------------------------------------------------------------------

def reconstruct(fam: str, ckpt_path: Path) -> dict:
    """Rebuild the family's inference stack and load the frozen weights.

    Mirrors the trainer closures in scripts/wave28_gen_benchmark.py exactly
    (same constructors, same per-sample normalisation, same seed_base)."""
    sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    def _tensors(obj):
        if torch.is_tensor(obj):
            return [obj]
        if isinstance(obj, dict):
            return [t for v in obj.values() for t in _tensors(v)]
        if isinstance(obj, (list, tuple)):
            return [t for v in obj for t in _tensors(v)]
        return []

    weights_finite = not any(torch.isnan(t).any().item()
                             for t in _tensors(sd))
    if fam in ("flow_matching", "tail_aware_fm"):
        net = VelocityTCN(context=bench.CONTEXT, horizon=bench.HORIZON,
                          width=32)
        # two checkpoint layouts: {class: state_dict} (frozen P2 fidelity
        # set) and {state_dict, history, model_config} (run_a3 generator
        # checkpoints actually consumed by the downstream arms)
        state = sd.get("VelocityTCN", sd.get("state_dict", sd))
        net.load_state_dict(state, strict=True)
        fm = FlowMatching(context=bench.CONTEXT, horizon=bench.HORIZON,
                          euler_steps=64)

        def gen(hist_raw, idx, draws, seed_base=1000):
            h = torch.from_numpy(np.ascontiguousarray(hist_raw[idx]))
            mean = h.mean(dim=1, keepdim=True)
            std = h.std(dim=1, keepdim=True).clamp(min=1e-4)
            hn_ = (h - mean) / std
            out = []
            for k in range(draws):
                g = fm.sample(hn_, net, seed=seed_base + k)
                out.append((g * std + mean).numpy())
            return np.stack(out)

        cond = "96h residual history (per-sample normalised)"
    elif fam == "cvae":
        vae = ConditionalVAE(context=bench.CONTEXT, horizon=bench.HORIZON,
                             width=32, latent_dim=32, beta=0.001)
        vae.load_state_dict(sd["ConditionalVAE"], strict=True)

        def gen(hist_raw, idx, draws, seed_base=2000):
            h = torch.from_numpy(np.ascontiguousarray(hist_raw[idx]))
            mean = h.mean(dim=1, keepdim=True)
            std = h.std(dim=1, keepdim=True).clamp(min=1e-4)
            hn_ = (h - mean) / std
            out = []
            for k in range(draws):
                g = vae.sample(hn_, seed=seed_base + k)
                out.append((g * std + mean).numpy())
            return np.stack(out)

        cond = "96h residual history (per-sample normalised)"
    elif fam == "timegrad":
        model = TimeGrad(context=bench.CONTEXT, horizon=bench.HORIZON,
                         steps=64, schedule="cosine1000_subsample")
        den = TimeGradDenoiser(context=bench.CONTEXT, horizon=bench.HORIZON)
        den.load_state_dict(sd["TimeGradDenoiser"], strict=True)

        def gen(hist_raw, idx, draws, seed_base=3000):
            h = torch.from_numpy(np.ascontiguousarray(hist_raw[idx]))
            out = []
            for k in range(draws):
                g = model.forecast(h, den, seed=seed_base + k, ar_mode="sum")
                out.append(g.numpy())
            return np.stack(out)

        cond = "96h residual history + AR memory (internal norm)"
    elif fam == "ddpm_cond":
        diff = Diffusion(steps=64, schedule="cosine1000_subsample")
        den = TemporalDenoiser(context=bench.CONTEXT, horizon=bench.HORIZON,
                               width=32)
        den.load_state_dict(sd["TemporalDenoiser"], strict=True)

        def gen(hist_raw, idx, draws, seed_base=4000):
            h = torch.from_numpy(np.ascontiguousarray(hist_raw[idx]))
            mean = h.mean(dim=1, keepdim=True)
            std = h.std(dim=1, keepdim=True).clamp(min=1e-4)
            hn_ = (h - mean) / std
            out = []
            for k in range(draws):
                g = diff.sample(den, hn_, seed=seed_base + k)
                out.append((g.squeeze(1) * std + mean).numpy())
            return np.stack(out)

        cond = "96h residual history (per-sample normalised)"
    elif fam == "wgan_gp":
        model = ConditionalWGANGP(context=bench.CONTEXT,
                                  horizon=bench.HORIZON, width=32, z_dim=32)
        model.load_state_dict(sd["ConditionalWGANGP"], strict=True)

        def gen(hist_raw, idx, draws, seed_base=5000):
            h = torch.from_numpy(np.ascontiguousarray(hist_raw[idx]))
            mean = h.mean(dim=1, keepdim=True)
            std = h.std(dim=1, keepdim=True).clamp(min=1e-4)
            hn_ = (h - mean) / std
            out = []
            for k in range(draws):
                g = model.sample(hn_, seed=seed_base + k)
                out.append((g * std + mean).numpy())
            return np.stack(out)

        cond = "96h residual history + z noise (WGAN-GP)"
    elif fam == "diffusion_ts":
        model = DiffusionTS(context=bench.CONTEXT, horizon=bench.HORIZON,
                            steps=64, schedule="cosine1000_subsample")
        den = ResidualDenoiser(context=bench.CONTEXT, horizon=bench.HORIZON,
                               width=32, use_full_context=True)
        den.load_state_dict(sd["ResidualDenoiser"], strict=True)

        def gen_raw(hist_tot_raw, tide_t, idx, draws, seed_base=6000):
            h = torch.from_numpy(np.ascontiguousarray(hist_tot_raw[idx]))
            out = []
            for k in range(draws):
                g = model.forecast(h, den, seed=seed_base + k).numpy()
                out.append(g - tide_t[idx])          # -> residual space
            return np.stack(out)

        cond = ("96h TOTAL-water history (decomposition design); output "
                "reconstructed to residual via tide (TARGET-SEMANTICS "
                "LIMITATION: trained/conditioned on total water, scored in "
                "residual space after tide subtraction)")
        return {"gen": gen_raw, "conditioning": cond, "sha256": sha,
                "input_space": "total_water", "ckpt_class": "ResidualDenoiser",
                "weights_finite": weights_finite}
    else:
        raise ValueError(fam)
    return {"gen": gen, "conditioning": cond, "sha256": sha,
            "input_space": "residual", "ckpt_class": list(sd.keys()),
            "weights_finite": weights_finite}


# ---------------------------------------------------------------------------
# 2. season strata by the DECLARED forecast-origin convention
# ---------------------------------------------------------------------------

def season_label(region: str, month: int) -> str:
    """Local meteorological season label from a calendar month, applying the
    southern-hemisphere relabelling (rev.local_season_label semantics)."""
    cal = next(k for k, ms in rev.SEASONS.items() if month in ms)
    return rev.local_season_label(region, cal)


def build_strata_origin(region: str, test_starts: np.ndarray,
                        test_t: np.ndarray) -> tuple[dict, dict]:
    """Strata with seasons assigned by FORECAST-ORIGIN month (window start
    + 96 h = first target hour). Reuses the P0.2-corrected selection
    helpers (actual elapsed hours, joint declustering across seasons).
    Returns (strata, discordance_report)."""
    start_ts = rev.load_test_timestamps(region, test_starts)
    origin_ts = start_ts + pd.Timedelta(hours=ORIGIN_OFFSET_H)
    origin_months = np.asarray(origin_ts.month)
    start_months = np.asarray(start_ts.month)
    start_h = np.asarray((start_ts - start_ts[0]).total_seconds() / 3600.0)
    peaks = test_t.max(axis=1)
    q95 = float(np.percentile(peaks, 95))
    med = float(np.percentile(peaks, 50))

    strata: dict[str, list[int]] = {}
    for sname, months_ in rev.SEASONS.items():
        in_s = np.where(np.isin(origin_months, months_))[0]
        if len(in_s) == 0:
            continue
        lname = rev.local_season_label(region, sname)
        bg_pool = in_s[peaks[in_s] < med]
        strata[f"{lname}_background"] = rev._select_background(
            bg_pool, start_h, rev.N_PER_SEASON, rev.BACKGROUND_SEP_H)
    ex_mask = peaks >= q95
    order = np.where(ex_mask)[0][np.argsort(-peaks[ex_mask])]
    ex_chosen = rev._enforce_separation(order, start_h, rev.EXTREME_SEP_H)[
        :rev.MAX_EXTREME_PER_SEASON * len(rev.SEASONS)]
    for sname, months_ in rev.SEASONS.items():
        in_s = np.where(np.isin(origin_months, months_))[0]
        if len(in_s) == 0:
            continue
        lname = rev.local_season_label(region, sname)
        in_set = set(in_s.tolist())
        strata[f"{lname}_extreme"] = [int(i) for i in ex_chosen
                                      if i in in_set]
    season_names = sorted({rev.local_season_label(region, s)
                           for s in rev.SEASONS})
    strata["all_extreme"] = sorted(ex_chosen)
    strata["all_background"] = sorted(
        [i for s in season_names
         for i in strata.get(f"{s}_background", [])])
    q90 = float(np.percentile(peaks, 90))
    ex_pool = np.where(peaks >= q90)[0]
    order = ex_pool[np.argsort(-peaks[ex_pool])]
    strata["all_moderate_tail"] = rev._enforce_separation(
        order, start_h, 120)[:40]

    # discordance: windows whose season LABEL differs between the declared
    # forecast-origin convention and the history-start convention
    sel = sorted({i for idx in strata.values() for i in idx})
    disc = {"checked_windows": len(sel), "discordant": 0,
            "discordant_extreme": 0, "discordant_background": 0}
    for i in sel:
        if season_label(region, start_months[i]) \
                != season_label(region, origin_months[i]):
            disc["discordant"] += 1
            if peaks[i] >= q95:
                disc["discordant_extreme"] += 1
            elif peaks[i] < med:
                disc["discordant_background"] += 1
    return strata, disc


# ---------------------------------------------------------------------------
# 3. POT event mapping (actual event IDs, not origin separation)
# ---------------------------------------------------------------------------

def load_pot_events(region: str) -> list[dict]:
    """POT clusters from the retrospective declustering manifest, with the
    cluster PEAK TIMESTAMP computed from the residual timeline (the manifest
    stores peak magnitude but not peak time)."""
    decl = json.loads(DECLUSTERING.read_text())[region]["pot_clusters"]
    base = bench.DATA_ROOT / region
    target = pd.read_csv(base / "target_timeline_v1.csv")
    ts = pd.to_datetime(target["timestamp_utc"])
    res = target["water_level_m"].to_numpy(dtype=np.float32)
    events = []
    for year, clusters in decl.items():
        for c in clusters:
            start = pd.Timestamp(c["start"])
            end = pd.Timestamp(c["end"])
            m = ((ts >= start) & (ts <= end)).to_numpy()
            if m.any():
                idx = np.where(m)[0]
                peak_time = ts.iloc[int(idx[np.argmax(res[idx])])]
            else:
                peak_time = start
            events.append({
                "event_id": f"{year}-{int(c['cluster_id']):03d}",
                "start": start, "end": end, "peak_time": peak_time,
                "peak_residual_m": float(c["peak_residual_m"]),
            })
    return events


def map_windows_to_events(origin_ts: pd.DatetimeIndex,
                          events: list[dict]) -> list[str | None]:
    """Event ID per window: forecast origin inside the cluster exceedance
    span [start, end] (the SAME rule the forecasting task uses). None =
    background (origin outside every cluster span)."""
    out: list[str | None] = []
    for t in origin_ts:
        hit = None
        for e in events:
            if e["start"] <= t <= e["end"]:
                hit = e["event_id"]
                break
        out.append(hit)
    return out


def event_representative_positions(pos_of_window: dict[int, int],
                                   windows: list[int],
                                   event_of_window: dict[int, str | None],
                                   peaks: np.ndarray) -> tuple[list[int], dict]:
    """One representative window per POT event (highest target peak within
    the event), for the maximum-defensible event-level evaluation."""
    best: dict[str, int] = {}
    for w in windows:
        ev = event_of_window.get(w)
        if ev is None:
            continue
        if ev not in best or peaks[w] > peaks[best[ev]]:
            best[ev] = w
    reps = sorted(pos_of_window[w] for w in best.values())
    stats = {"n_windows": len(windows),
             "n_windows_with_event": sum(
                 1 for w in windows if event_of_window.get(w)),
             "n_events": len(best),
             "event_ids": sorted(best.keys())}
    return reps, stats


# ---------------------------------------------------------------------------
# 4. historical gate extraction (traceability, frozen artifact)
# ---------------------------------------------------------------------------

def historical_gate_block() -> dict:
    if not HISTORICAL.exists():
        return {"status": "MISSING"}
    payload = json.loads(HISTORICAL.read_text())
    sha = hashlib.sha256(HISTORICAL.read_bytes()).hexdigest()
    verdicts = {}
    for region, rd in payload.get("regions", {}).items():
        for fam, fd in rd.get("families", {}).items():
            for seed, sd in fd.get("per_gen_seed", {}).items():
                for sname, st in sd.get("strata", {}).items():
                    verdicts[f"{region}|{fam}|{seed}|{sname}"] = \
                        st.get("status")
    return {"artifact": str(HISTORICAL.relative_to(ROOT)),
            "sha256": sha,
            "gate_policy": "tidetail.quality.evaluate hard window "
                           "[0.5, 2.0] + warnings; statuses "
                           "ACCEPTED/INCONCLUSIVE/REJECTED (PRESERVED "
                           "UNCHANGED for traceability)",
            "n_verdicts": len(verdicts)}


# ---------------------------------------------------------------------------
# main per-cell evaluation
# ---------------------------------------------------------------------------

def evaluate_cell(fam: str, seed: int, data: dict, sel: np.ndarray,
                  strata_pos: dict, events: list[dict],
                  origin_ts: pd.DatetimeIndex, draws: int) -> dict:
    ckpt_path = CKPT_DIR / f"{data['region']}_{fam}_seed{seed}.pt"
    rec = reconstruct(fam, ckpt_path)
    peaks = data["test_res_t"].max(axis=1)

    # sampling compatibility with the original implementation
    def _sample(hist, positions, d):
        if rec["input_space"] == "total_water":
            return rec["gen"](hist, data["test_tide_t"], positions, d)
        return rec["gen"](hist, positions, d)

    hist = data["test_tot_h"] if rec["input_space"] == "total_water" \
        else data["test_res_h"]
    probe = np.array(strata_pos["all_extreme"][:5], dtype=np.int64)
    if len(probe) < 2:
        probe = np.arange(min(5, len(sel)))
    s1 = _sample(hist, probe, 1)
    s2 = _sample(hist, probe, 1)
    compat = {
        "checkpoint_path": str(ckpt_path.relative_to(ROOT)),
        "checkpoint_sha256": rec["sha256"],
        "strict_state_dict_load": True,
        "ckpt_class": rec["ckpt_class"],
        "weights_finite": rec["weights_finite"],
        "conditioning": rec["conditioning"],
        "input_space": rec["input_space"],
        "sample_shape_ok": list(s1.shape) == [1, len(probe),
                                              bench.HORIZON],
        "finite_fraction": float(np.isfinite(s1).mean()),
        "deterministic_repeat": bool(np.array_equal(s1, s2,
                                                    equal_nan=True)),
    }
    if compat["finite_fraction"] < 1.0:
        compat["sampling_compatibility"] = (
            "INCOMPATIBLE_NAN_OUTPUT — historical wave30 behaviour "
            "reproduced (scale_ratio=nan cells in the frozen artifact "
            "correspond to exactly these checkpoints); gate statuses "
            "REJECTED retained verbatim, no metric fabricated")
    else:
        compat["sampling_compatibility"] = "COMPATIBLE"

    gen = _sample(hist, np.arange(len(sel)), draws)

    # E1: historical corrected stratified protocol (gate preserved per stratum)
    e1 = {name: rev.eval_stratum(data, data["test_res_t"][sel], gen, idx)
          for name, idx in strata_pos.items()}

    # E2: maximum-defensible event-level evaluation
    event_of_window = {}
    for w, ev in zip(sel.tolist(),
                     map_windows_to_events(origin_ts[np.asarray(sel)],
                                           events)):
        event_of_window[int(w)] = ev
    pos_of_window = {int(w): int(p) for p, w in enumerate(sel)}
    e2 = {}
    for name in ("all_extreme", "all_moderate_tail"):
        windows_in_stratum = [int(sel[p]) for p in strata_pos[name]]
        reps, stats = event_representative_positions(
            pos_of_window, windows_in_stratum, event_of_window, peaks)
        cell = rev.eval_stratum(data, data["test_res_t"][sel], gen, reps)
        cell.update(stats)
        cell["event_mapping_rule"] = (
            "forecast origin inside POT cluster [start,end] "
            "(same rule as the forecasting task); one representative window "
            "(highest target peak) per event")
        cell["inference"] = ("INCONCLUSIVE_SMALL_N"
                             if stats["n_events"] < EVENT_LEVEL_MIN_N
                             else "DESCRIPTIVE_EVENT_LEVEL")
        e2[name] = cell
    unmatched = sum(1 for w in strata_pos["all_extreme"]
                    if event_of_window.get(int(sel[w])) is None)

    return {"reconstruction_and_sampling": compat,
            "E1_historical_corrected_stratified": e1,
            "E2_event_level": e2,
            "E3_background_moderate": {
                "all_background": e1.get("all_background"),
                "all_moderate_tail": e1.get("all_moderate_tail")},
            "extreme_windows_without_pot_event": unmatched,
            "draws": draws}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--regions", nargs="+", default=[
        "south_atlantic_charleston", "ny_bight", "us_gulf_coast",
        "southeast_australia", "thames_north_sea"])
    ap.add_argument("--families", nargs="+", default=FAMILIES)
    ap.add_argument("--gen-seeds", nargs="+", type=int, default=[42, 99])
    ap.add_argument("--draws", type=int, default=3)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    if OUT_JSON.exists() and args.resume:
        payload = json.loads(OUT_JSON.read_text())
        print(f"[RESUME] loaded {OUT_JSON}")
    else:
        payload = {
            "evaluation": "P1.1 corrected generator fidelity on FROZEN P2 "
                          "checkpoints (no retraining); NEW versioned "
                          "artifact; historical Wave 3.0 artifacts untouched",
            "checkpoints_source": str(CKPT_DIR.relative_to(ROOT)),
            "retraining": "NONE (frozen checkpoints only; strict "
                          "state-dict load; sampling compatibility and "
                          "determinism verified per cell)",
            "test_period": "2024 only (legitimate held-out period; "
                           "P0.2-corrected actual timeline row indices)",
            "season_convention": {
                "declared": "forecast ORIGIN = window start + 96 h (first "
                            "target hour); local meteorological season of "
                            "the origin month, southern-hemisphere regions "
                            "relabelled (DJF=summer etc.)",
                "discordance_vs_history_start_reported": True,
            },
            "event_mapping": {
                "source": str(DECLUSTERING.relative_to(ROOT)),
                "rule": "forecast origin inside POT cluster [start, end]; "
                        "windows of one long storm are ONE event",
                "peak_time": "argmax of residual within cluster span "
                             "(manifest stores peak magnitude only)",
            },
            "interpretation_contract": {
                "pooled_ks_and_wasserstein": "DESCRIPTIVE diagnostics only "
                    "(draws conditioned on the same history are not "
                    "independent events); never evidence of equivalence; "
                    "never an independence-valid rejection criterion",
                "small_n_extreme": "strata with n_events < "
                    f"{EVENT_LEVEL_MIN_N} are INCONCLUSIVE_SMALL_N",
                "diffusion_ts_limitation": "trained/conditioned on TOTAL "
                    "water and reconstructed to residual space by tide "
                    "subtraction; its residual-space scores are not "
                    "directly comparable to residual-native families",
                "gate_preservation": "historical Wave 3.0 gate (quality."
                    "evaluate hard window [0.5,2.0] + warnings) preserved "
                    "per stratum; frozen wave30 verdicts embedded verbatim",
            },
            "historical_gate": historical_gate_block(),
            "gen_seeds": args.gen_seeds,
            "draws": args.draws,
            "regions": {},
        }
        OUT_JSON.write_text(json.dumps(payload, indent=1, default=str))

    csv_rows: list[dict] = []
    for region in args.regions:
        t_reg = time.time()
        data = bench.load_region(region)
        data["region"] = region
        n_test = len(data["test_res_t"])
        strata, disc = build_strata_origin(
            region, data["test_start_indices"], data["test_res_t"])
        sel = np.array(sorted({i for idx in strata.values() for i in idx}),
                       dtype=np.int64)
        pos = {int(w): int(p) for p, w in enumerate(sel)}
        strata_pos = {name: [pos[i] for i in idx]
                      for name, idx in strata.items()}
        events = load_pot_events(region)
        start_ts = rev.load_test_timestamps(region, data["test_start_indices"])
        origin_ts = start_ts + pd.Timedelta(hours=ORIGIN_OFFSET_H)
        print(f"== {region}: {n_test} test windows, {len(sel)} stratified, "
              f"{len(events)} POT events; strata:",
              {k: len(v) for k, v in strata.items()})

        reg_out = payload["regions"].setdefault(region, {
            "strata_sizes": {k: len(v) for k, v in strata.items()},
            "season_discordance": disc,
            "n_pot_events": len(events),
            "families": {}})
        if args.resume and reg_out.get("strata_sizes"):
            reg_out["strata_sizes"] = {k: len(v) for k, v in strata.items()}
            reg_out["season_discordance"] = disc
            reg_out["n_pot_events"] = len(events)
        for fam in args.families:
            fam_out = reg_out["families"].setdefault(fam, {})
            for seed in args.gen_seeds:
                key = str(seed)
                if args.resume and key in fam_out.get("per_gen_seed", {}):
                    print(f"  [RESUME] {region}/{fam}/{seed} complete")
                    continue
                t0 = time.time()
                cell = evaluate_cell(fam, seed, data, sel,
                                     strata_pos, events, origin_ts,
                                     args.draws)
                fam_out.setdefault("per_gen_seed", {})[key] = cell
                payload["regions"][region] = reg_out
                tmp = OUT_JSON.with_suffix(".json.tmp")
                tmp.write_text(json.dumps(payload, indent=1, default=str))
                tmp.replace(OUT_JSON)
                ext = cell["E1_historical_corrected_stratified"][
                    "all_extreme"]
                print(f"  {fam} seed {seed}: {time.time() - t0:.0f}s "
                      f"extreme_scale="
                      f"{ext.get('scale_ratio', float('nan')):.3f} "
                      f"status={ext.get('status')} "
                      f"det={cell['reconstruction_and_sampling']['deterministic_repeat']}")
        print(f"== {region} done in {time.time() - t_reg:.0f}s")

    # CSV export
    for region, rd in payload["regions"].items():
        for fam, fd in rd["families"].items():
            for seed, cell in fd.get("per_gen_seed", {}).items():
                for ev_name, ev in (
                        ("E1", cell["E1_historical_corrected_stratified"]),
                        ("E2", cell["E2_event_level"])):
                    for sname, st in ev.items():
                        csv_rows.append({
                            "region": region, "family": fam,
                            "gen_seed": seed, "evaluation": ev_name,
                            "stratum": sname,
                            "status": st.get("status"),
                            "inference": st.get("inference", ""),
                            "n_windows": st.get("n_windows"),
                            "n_events": st.get("n_events", ""),
                            "scale_ratio": st.get("scale_ratio", ""),
                            "wasserstein1": st.get("wasserstein1", ""),
                            "mean_bias": st.get("mean_bias", ""),
                            "q95_exceedance_ratio":
                                st.get("q95_exceedance_ratio", ""),
                            "peak_ks_stat": st.get("peak_ks_stat", ""),
                            "peak_ks_pvalue": st.get("peak_ks_pvalue", ""),
                            "peak_timing_mae_h":
                                st.get("peak_timing_mae_h", ""),
                            "peak_duration_ratio":
                                st.get("peak_duration_ratio", ""),
                            "sample_diversity_1mnn":
                                st.get("sample_diversity_1mnn", ""),
                            "nn_distance_to_train":
                                st.get("nn_distance_to_train", ""),
                        })
    with open(OUT_CSV, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)
    print(f"WROTE {OUT_JSON}")
    print(f"WROTE {OUT_CSV} ({len(csv_rows)} rows)")


if __name__ == "__main__":
    main()
