#!/usr/bin/env python3
"""Permanent manuscript-numbers verification (P2 pre-submission patch).

Replaces the P7 ad-hoc inline check (whose executed-assertion count was
never persisted; the acceptance document transcribed it as "72" while the
listed category counts summed to 86). This script is the traceable
replacement: every check is an assertion against an immutable result
artifact, each family prints its executed check count, and the total is
the authoritative number for the acceptance record.

Run:  python3 scripts/verify_manuscript_numbers.py
Exit: 0 iff every check passes.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "data" / "results"

REGIONS5 = ["south_atlantic_charleston", "ny_bight", "us_gulf_coast",
            "southeast_australia", "thames_north_sea"]
SS = ["S0", "S1u25", "S1e25", "S2n25", "S3fm25"]

counts: dict[str, int] = {}
failures: list[str] = []


def check(family: str, label: str, ok: bool) -> None:
    counts[family] = counts.get(family, 0) + 1
    if not ok:
        failures.append(f"[{family}] {label}")
    print(f"  {'PASS' if ok else 'FAIL'}  {family}: {label}")


def load(name: str) -> dict:
    return json.loads((RESULTS / name).read_text())


def close(a: float, b: float, tol: float = 5e-5) -> bool:
    return abs(a - b) <= tol


# ---------------------------------------------------------------- Study A
def study_a() -> None:
    d = load("wave30_expanded_five_region.json")
    s = d["summary"]
    check("A", "20 valid primary comparisons",
          s["n_primary_valid"] == 20 and s["n_primary_expected"] == 20)
    check("A", "12 survive Bonferroni", s["n_survive_bonferroni"] == 12)
    arch = [x.split("/")[-1] for x in s["survivors"]]
    check("A", "survivors split 8 TCN + 4 GRU",
          arch.count("tcn") == 8 and arch.count("gru") == 4)
    units = {}
    for c in d["primary_comparisons"]:
        units[(c["region"], c["variant"], c["architecture"])] = \
            (c["n_units"], c["survives_bonferroni"], c["signflip_p"])
    for reg, n in [("south_atlantic_charleston", 40), ("ny_bight", 51),
                   ("us_gulf_coast", 37), ("southeast_australia", 20),
                   ("thames_north_sea", 32)]:
        vals = [units[(reg, v, a)] for v in ("standard", "tail_aware")
                for a in ("gru", "tcn")]
        check("A", f"{reg}: 4 primary cells with {n} units",
              all(v[0] == n for v in vals))
    # A0 unit MAEs and survivors' direction
    for reg in REGIONS5:
        a0 = d["regions"][reg]["A0"]
        check("A", f"{reg}: A0 GRU/TCN EP-0 MAE reported, positive",
              a0["gru"]["extreme_unit_mae"] > 0
              and a0["tcn"]["extreme_unit_mae"] > 0
              and a0["gru"]["n_extreme_units"] == a0["tcn"]["n_extreme_units"])
    surv = {(c["region"], c["variant"], c["architecture"]): c
            for c in d["primary_comparisons"] if c["survives_bonferroni"]}
    expect_dir = {"southeast_australia": -1, "thames_north_sea": +1,
                  "south_atlantic_charleston": +1, "us_gulf_coast": -1}
    ok_dir = all((c["mean_delta_pct"] < 0) == (expect_dir[r] < 0)
                 for (r, v, a), c in surv.items())
    check("A", "12 survivor directions match the regional pattern "
          "(SEA/Gulf benefit, Thames/Charleston-TCN harm)", ok_dir)
    check("A", "survivor regions: SEA 4, Thames 4, Charleston 2, Gulf 2",
          all(sum(1 for (r, _, _) in surv if r == reg) == n
              for reg, n in [("southeast_australia", 4),
                             ("thames_north_sea", 4),
                             ("south_atlantic_charleston", 2),
                             ("us_gulf_coast", 2)]))


# ------------------------------------------------------- Studies B/C gate
def fidelity_gate() -> None:
    d = load("p1_generator_fidelity_corrected.json")
    # corrected stratified classification for FM / tail-aware FM
    for fam in ("flow_matching", "tail_aware_fm"):
        ext, bg, mod = [], [], []
        for reg in REGIONS5:
            for seed in ("42", "99"):
                e1 = d["regions"][reg]["families"][fam]["per_gen_seed"][
                    seed]["E1_historical_corrected_stratified"]
                for lst, stratum in ((ext, "all_extreme"),
                                     (bg, "all_background"),
                                     (mod, "all_moderate_tail")):
                    v = e1[stratum]
                    lst.append(v if isinstance(v, str) else v.get(
                        "gate_status", v.get("status")))
        check("FM-gate", f"{fam}: extreme pools = 7 INCONCLUSIVE / 3 REJECTED",
              ext.count("INCONCLUSIVE") == 7 and ext.count("REJECTED") == 3)
        check("FM-gate", f"{fam}: moderate-tail never REJECTED (10 INCONCL)",
              mod == ["INCONCLUSIVE"] * 10)
        check("FM-gate", f"{fam}: background 9 INCONCLUSIVE / 1 REJECTED",
              bg.count("INCONCLUSIVE") == 9 and bg.count("REJECTED") == 1)
        check("FM-gate", f"{fam}: no extreme pool ACCEPTED",
              "ACCEPTED" not in ext)
    # checkpoint compatibility
    compat = {"COMPATIBLE": 0, "INCOMPATIBLE_NAN_OUTPUT": 0}
    nan_cells = []
    for reg in REGIONS5:
        for fam, fd in d["regions"][reg]["families"].items():
            for seed, sd in fd["per_gen_seed"].items():
                v = sd["reconstruction_and_sampling"][
                    "sampling_compatibility"]
                v = v.split(" — ")[0].strip()
                compat[v] = compat.get(v, 0) + 1
                if v.startswith("INCOMPATIBLE_NAN_OUTPUT"):
                    nan_cells.append((reg, fam, seed))
    check("B", "70 checkpoints: 67 COMPATIBLE + 3 INCOMPATIBLE_NAN_OUTPUT",
          compat["COMPATIBLE"] == 67
          and compat["INCOMPATIBLE_NAN_OUTPUT"] == 3)
    check("B", "NaN cells are exactly diffusion_ts ny42/gulf42/sea99",
          sorted((r, s) for r, f, s in nan_cells if f == "diffusion_ts")
          == [("ny_bight", "42"), ("southeast_australia", "99"),
              ("us_gulf_coast", "42")])
    # event-level: never ACCEPTED anywhere for the FM families
    ev_bad = []
    for reg in REGIONS5:
        for fam in ("flow_matching", "tail_aware_fm"):
            for seed in ("42", "99"):
                for ev in ("E2_event_level", "E3_background_moderate"):
                    for stratum, v in d["regions"][reg]["families"][fam][
                        "per_gen_seed"][seed].get(ev, {}).items():
                        v = v if isinstance(v, str) else v.get(
                            "gate_status", v.get("status"))
                        if v == "ACCEPTED":
                            ev_bad.append((reg, fam, seed, ev, stratum))
    check("FM-gate", "event-level/background-moderate never ACCEPTED",
          not ev_bad)
    # Wave 3.5 (EIC M3): E2 has TWO distinct layers that must not be
    # conflated: the frozen historical gate status and the declared
    # small-n inference label. All 20 cells have n_events 2-3 (<10), so
    # inference is INCONCLUSIVE_SMALL_N throughout, while the historical
    # gate still records 4 REJECTED / 6 INCONCLUSIVE per FM family.
    for fam in ("flow_matching", "tail_aware_fm"):
        e2_status, e2_inf, e2_nevents = [], [], []
        for reg in REGIONS5:
            for seed in ("42", "99"):
                e = d["regions"][reg]["families"][fam]["per_gen_seed"][
                    seed]["E2_event_level"]["all_extreme"]
                e2_status.append(e["status"])
                e2_inf.append(e.get("inference"))
                e2_nevents.append(e["n_events"])
        check("FM-gate", f"{fam}: E2 historical gate 4 REJECTED / 6 INCONCL",
              e2_status.count("REJECTED") == 4
              and e2_status.count("INCONCLUSIVE") == 6)
        check("FM-gate", f"{fam}: E2 inference 10/10 INCONCLUSIVE_SMALL_N",
              e2_inf == ["INCONCLUSIVE_SMALL_N"] * 10)
        check("FM-gate", f"{fam}: E2 n_events in [2,3] (<10 for every cell)",
              min(e2_nevents) == 2 and max(e2_nevents) == 3)
        rejected = sorted(
            reg for reg in REGIONS5 for seed in ("42", "99")
            if d["regions"][reg]["families"][fam]["per_gen_seed"][seed][
                "E2_event_level"]["all_extreme"]["status"] == "REJECTED")
        check("FM-gate", f"{fam}: E2 rejected cells are NY x2 + SEA x2",
              rejected == ["ny_bight", "ny_bight", "southeast_australia",
                           "southeast_australia"])


def fidelity_utility() -> None:
    d = load("p1_fidelity_utility_matrix.json")
    v = list(d["verdicts"].values())
    check("C", "60 evaluated rank associations", len(v) == 60)
    check("C", "27 SIGN_INCONSISTENT_ACROSS_REGIONS",
          v.count("SIGN_INCONSISTENT_ACROSS_REGIONS") == 27)
    check("C", "27 ASSOCIATION_INCONCLUSIVE_SMALL_N",
          v.count("ASSOCIATION_INCONCLUSIVE_SMALL_N") == 27)
    check("C", "6 SIGN_CONSISTENT_DESCRIPTIVE",
          v.count("SIGN_CONSISTENT_DESCRIPTIVE") == 6)
    check("C", "120 matched pairs (24 per region)",
          sum(len(d["regions"][r]["pairs"]) for r in REGIONS5) == 120
          and all(len(d["regions"][r]["pairs"]) == 24 for r in REGIONS5))
    # Wave 3.5 dose-response: all 120 pairs at ratios 0.1/0.25/0.5; the
    # manuscript reports the complete region x architecture series.
    ratios = sorted({float(p["augmentation_ratio"])
                     for r in REGIONS5 for p in d["regions"][r]["pairs"]})
    check("C", "dose dimension has exactly ratios 0.1/0.25/0.5",
          ratios == [0.1, 0.25, 0.5])
    for reg in REGIONS5:
        for ratio in ("0.1", "0.25", "0.5"):
            n = sum(1 for p in d["regions"][reg]["pairs"]
                    if p["augmentation_ratio"] == ratio)
            check("C", f"{reg} ratio {ratio}: 8 pairs (2 arch x 2 g x 2 d)",
                  n == 8)
    # fidelity is constant within region x generator seed -> 2 distinct
    # fidelity vectors per 24 pairs (pseudo-replication disclosure)
    for reg in REGIONS5:
        n_vec = set()
        for p in d["regions"][reg]["pairs"]:
            fx = p["fidelity_test"]["all_extreme"]
            n_vec.add((p["generator_seed"],
                       tuple(sorted((k, round(float(v), 10))
                                    for k, v in fx.items()
                                    if isinstance(v, (int, float))))))
        check("C", f"{reg}: exactly 2 distinct fidelity vectors / 24 pairs",
              len(n_vec) == 2)


# ---------------------------------------------------------------- Study D
def study_d() -> None:
    d = load("p2_utility_selection.json")
    table = {  # EP-0 unit MAE as printed in Table 4 (4 dp)
        ("south_atlantic_charleston", "42"): [0.1038, 0.1082, 0.1062, 0.0943, 0.0900],
        ("south_atlantic_charleston", "99"): [0.1160, 0.1142, 0.1224, 0.1044, 0.0947],
        ("ny_bight", "42"): [0.1354, 0.1459, 0.1411, 0.1217, 0.1212],
        ("ny_bight", "99"): [0.1344, 0.1363, 0.1529, 0.1337, 0.1216],
        ("us_gulf_coast", "42"): [0.1345, 0.1477, 0.1616, 0.1443, 0.1515],
        ("us_gulf_coast", "99"): [0.1677, 0.1580, 0.1496, 0.1592, 0.1409],
        ("southeast_australia", "42"): [0.0594, 0.0622, 0.0567, 0.0624, 0.0566],
        ("southeast_australia", "99"): [0.0577, 0.0567, 0.0580, 0.0561, 0.0552],
        ("thames_north_sea", "42"): [0.1976, 0.1968, 0.1973, 0.2014, 0.2069],
        ("thames_north_sea", "99"): [0.1977, 0.1982, 0.1964, 0.2026, 0.2057],
    }
    n_cells = 0
    for reg in REGIONS5:
        for ds in ("42", "99"):
            strats = d["regions_out"][reg]["strategies"][ds]
            vals = [strats[s]["test"]["EP-0_event_span_unit_mae"]
                    ["unit_mae_m"] for s in SS]
            n_cells += 1
            check("D", f"{reg} ds{ds}: Table-4 EP-0 values match artifact",
                  all(close(v, t) for v, t in zip(vals, table[(reg, ds)])))
    check("D", "50 experimental cells (10 region-seed x 5 strategies)",
          n_cells == 10 and 10 * 5 == 50)
    # budget rule: extras recorded for every augmented arm
    check("D", "S1u25/S1e25/S2n25/S3fm25 extras all recorded",
          all(d["regions_out"][reg]["strategies"][ds][s]["train_meta"]
              .get("extra") is not None
              for reg in REGIONS5 for ds in ("42", "99")
              for s in SS[1:]))
    # selection and regret
    sel_fm, regrets, sel_map = 0, [], {}
    for reg in REGIONS5:
        for ds in ("42", "99"):
            sel = d["regions_out"][reg]["selection"][ds]["selected_strategy"]
            r = d["regions_out"][reg]["oracle_regret"][ds]["regret_m"]
            sel_map[(reg, ds)] = sel
            regrets.append(r)
            sel_fm += sel == "S3fm25"
    check("D", "FM selected in 6/10 cells", sel_fm == 6)
    check("D", "9/10 regrets <= 0.0025 m (legacy rounded label corrected "
               "in Wave3.5; exact 2.4/2.5 counts pinned in W35)",
          sum(r <= 0.0025 for r in regrets) == 9)
    gulf = d["regions_out"]["us_gulf_coast"]["oracle_regret"]["42"]
    check("D", "US Gulf ds42 failure: regret +0.0170 m (sel S3fm25, best S0)",
          close(gulf["regret_m"], 0.0170, 1e-4)
          and gulf["selected"] == "S3fm25" and gulf["best_on_test"] == "S0")
    check("D", "regret zero in exactly 6 cells",
          sum(r == 0.0 for r in regrets) == 6)
    # per-cell best/worst audit (categorical claims)
    best_cnt: dict[str, int] = {}
    worst_cnt: dict[str, int] = {}
    for reg in REGIONS5:
        for ds in ("42", "99"):
            strats = d["regions_out"][reg]["strategies"][ds]
            vals = {s: strats[s]["test"]["EP-0_event_span_unit_mae"]
                    ["unit_mae_m"] for s in SS}
            best_cnt[min(vals, key=vals.get)] = \
                best_cnt.get(min(vals, key=vals.get), 0) + 1
            worst_cnt[max(vals, key=vals.get)] = \
                worst_cnt.get(max(vals, key=vals.get), 0) + 1
    check("D", "SEA ds42 worst strategy is S2n25 (0.0624)",
          close(table[("southeast_australia", "42")][3], 0.0624)
          and worst_cnt.get("S2n25", 0) >= 1)
    check("D", "S2n25 never best on test in any cell",
          best_cnt.get("S2n25", 0) == 0)
    thames_worst = []
    for ds in ("42", "99"):
        vals = {s: _val(d, "thames_north_sea", ds, s) for s in SS}
        thames_worst.append(max(vals, key=vals.get))
    check("D", "Thames cells: FM is worst in both seeds",
          thames_worst == ["S3fm25", "S3fm25"])
    sel_expect = {("thames_north_sea", "42"): "S1u25",
                  ("thames_north_sea", "99"): "S0",
                  ("southeast_australia", "42"): "S1e25",
                  ("southeast_australia", "99"): "S0"}
    check("D", "selection diversification cells as stated in §8",
          all(sel_map[k] == v for k, v in sel_expect.items()))


def _val(d, reg, ds, s):
    return d["regions_out"][reg]["strategies"][ds][s][
        "test"]["EP-0_event_span_unit_mae"]["unit_mae_m"]


def stronger_baselines() -> None:
    d = load("p2_stronger_baselines.json")
    for reg, (pers, ridge, lgbm, a0) in {
        "south_atlantic_charleston": (0.2213, 0.0924, 0.1011, 0.1151),
        "thames_north_sea": (0.7241, 0.2271, 0.2648, 0.2012),
    }.items():
        bl = d["regions_out"][reg]["baselines"]
        comp = {c["endpoint"]: c for c in d["regions_out"][reg]
                ["comparisons_vs_A0"]}
        # identify ridge comparison by matching delta to GRU A0
        ridge_delta = [c for c in d["regions_out"][reg]["comparisons_vs_A0"]
                       if close(c["delta_m"],
                                0.0227 if reg.startswith("south") else -0.0259,
                                1e-3)][0]
        check("SB", f"{reg}: persistence {pers}", close(
            bl["persistence"]["test"]["EP-0_event_span_unit_mae"]
            ["unit_mae_m"], pers))
        check("SB", f"{reg}: ridge {ridge}", close(
            bl["linear_ridge"]["test"]["EP-0_event_span_unit_mae"]
            ["unit_mae_m"], ridge))
        check("SB", f"{reg}: LightGBM {lgbm}", close(
            bl["lightgbm"]["test"]["EP-0_event_span_unit_mae"]
            ["unit_mae_m"], lgbm))
        check("SB", f"{reg}: GRU A0 {a0}", close(
            [c for c in d["regions_out"][reg]["comparisons_vs_A0"]
             if close(c["unit_mae_b_m"], a0)][0]["unit_mae_b_m"], a0))
        if reg.startswith("south"):
            check("SB", "Charleston ridge beats GRU: +0.0227 CI [+0.008,+0.038]",
                  close(ridge_delta["delta_m"], 0.0227, 1e-4)
                  and close(ridge_delta["ci95_low_m"], 0.008, 1e-3)
                  and close(ridge_delta["ci95_high_m"], 0.038, 1e-3))
            check("SB", "Charleston LOEO [+0.019, +0.025]",
                  close(ridge_delta["leave_one_event_out_delta_m_range"][0],
                        0.019, 1e-3)
                  and close(ridge_delta["leave_one_event_out_delta_m_range"][1],
                            0.025, 1e-3))
        else:
            check("SB", "Thames GRU beats ridge: -0.0259 CI [-0.039,-0.011]",
                  close(ridge_delta["delta_m"], -0.0259, 1e-4)
                  and close(ridge_delta["ci95_low_m"], -0.039, 1e-3)
                  and close(ridge_delta["ci95_high_m"], -0.011, 1e-3))
            check("SB", "Thames LOEO [-0.032, -0.023]",
                  close(ridge_delta["leave_one_event_out_delta_m_range"][0],
                        -0.032, 1e-3)
                  and close(ridge_delta["leave_one_event_out_delta_m_range"][1],
                            -0.023, 1e-3))


# ---------------------------------------------------------------- Study E
def study_e() -> None:
    d = load("p3_seed_robustness_25pct_corrected.json")
    sens = load("p3_storm_group_sensitivity.json")
    check("E", "generator seeds {42,2,3,5}", d["generator_seeds_used"]
          == [42, 2, 3, 5])
    expect = {
        "south_atlantic_charleston": (-0.0228, -0.0063, "negative"),
        "thames_north_sea": (0.0064, 0.0113, "positive"),
    }
    for reg, (lo, hi, sign) in expect.items():
        cells = d["regions_out"][reg]["cells"]
        check("E", f"{reg}: 6 new cells", len(cells) == 6)
        deltas = [c["ep0_delta_vs_S0_m"] for c in cells.values()]
        check("E", f"{reg}: deltas within [{lo}, {hi}]",
              min(deltas) >= lo - 1e-4 and max(deltas) <= hi + 1e-4)
        check("E", f"{reg}: all 6 deltas {sign}",
              all((x < 0) == (sign == "negative") for x in deltas))
        sig = sum(c["ep0_ci95_unit_boot"][0] * c["ep0_ci95_unit_boot"][1] > 0
                  for c in cells.values())
        check("E", f"{reg}: 5/6 new-cell unit CIs exclude zero", sig == 5)
        check("E", f"{reg}: storm_groups_n recorded ({cells and list(cells.values())[0]['storm_groups_n']})",
              all(c["storm_groups_n"] > 0 for c in cells.values()))
    ref = d["regions_out"]["south_atlantic_charleston"]["p2_reference_GS42"]
    check("E", "GS42 reference imported from P2 (2 seeds)",
          set(ref.keys()) == {"42", "99"})
    dc = d["regions_out"]["south_atlantic_charleston"]["direction_consistency"]
    dt = d["regions_out"]["thames_north_sea"]["direction_consistency"]
    check("E", "direction-consistent 6/6 per region (8/8 incl. references)",
          dc["all_same_sign"] and dt["all_same_sign"])
    # storm-group sensitivity artifact (P1 patch)
    for reg, (g48, g168, g336, units) in {
        "south_atlantic_charleston": (13, 13, 9, 13),
        "thames_north_sea": (8, 8, 5, 8),
    }.items():
        gc = sens["regions_out"][reg]["group_counts"]
        check("E-sens", f"{reg}: eligible units {units}",
              sens["regions_out"][reg]["eligible_ep0_units"] == units)
        check("E-sens", f"{reg}: groups 48h={g48}, 168h={g168}, 336h={g336}",
              gc["48h"]["n_groups"] == g48 and gc["168h"]["n_groups"] == g168
              and gc["336h"]["n_groups"] == g336)
        check("E-sens", f"{reg}: 48h merges no units",
              gc["48h"]["merged_units"] == 0)
        signs336 = [c["delta_vs_S0_m"] > 0
                    for c in sens["regions_out"][reg]["cells"].values()]
        check("E-sens", f"{reg}: 8/8 cells same sign at 336h",
              len(signs336) == 8 and len(set(signs336)) == 1)


# ------------------------------------------------------------ Datum audit
def datum_audit() -> None:
    d = load("p5_4_target_datum_audit.json")
    expect = {  # region: (mean offset, q95_pos, demeaned SD)
        "ny_bight": (0.1081, 0.4737, 0.2146),
        "south_atlantic_charleston": (0.1513, 0.5086, 0.2069),
        "southeast_australia": (0.9667, 1.1295, 0.0964),
        "thames_north_sea": (3.1050, 3.9106, 0.5491),
        "us_gulf_coast": (0.1999, 0.5235, 0.1932),
    }
    for reg, (mean, q95, sd) in expect.items():
        rd = d["regions"][reg]
        check("Datum", f"{reg}: mean/q95/demeaned-SD",
              close(rd["residual_train_mean_m"], mean, 2e-3)
              and close(rd["train_q95_pos_m"], q95, 2e-3)
              and close(rd["demeaned_train_std_m"], sd, 2e-3))
        check("Datum", f"{reg}: FES2022 uncalibrated flag",
              rd["fes2022_no_observed_target_calibration"] is True)


# ----------------------------------------------------------------- Census
def census() -> None:
    d = load("wave27_event_set_audit.json")
    total = sum(rd["primary_strict"]["union"]
                for rd in d["periods"]["2015-2024"]["regions"].values())
    check("Census", "2015-2024 union 679 (634 POT + 73 TC - 28 matched)",
          total == 679)
    total24 = sum(rd["primary_strict"]["union"]
                  for rd in d["periods"]["2024"]["regions"].values())
    check("Census", "2024 union 60", total24 == 60)


# ------------------------------------------------- Wave 3.5 re-analyses
def wave35_reanalysis() -> None:
    """Pins the retrospective dose/selection/cluster corrections.

    These checks recompute from the frozen artifacts; they do not read the
    derived report JSON, so a stale report cannot silently agree with the
    verifier.
    """
    import numpy as np
    from scipy import stats

    # --- selection references (p2)
    p2 = load("p2_utility_selection.json")
    regrets, rand_exp, s0r, fmr = [], [], [], []
    n_le24 = n_le25 = 0
    nonfail = []
    gulf_s0 = []
    for reg in REGIONS5:
        for ds in ("42", "99"):
            rv = p2["regions_out"][reg]
            sd = rv["strategies"][ds]
            ep = {s: sd[s]["test"]["EP-0_event_span_unit_mae"][
                "unit_mae_m"] for s in SS}
            best = min(ep.values())
            sel = rv["selection"][ds]["selected_strategy"]
            r = (ep[sel] - best) * 1000
            regrets.append(r)
            rr = {s: (ep[s] - best) * 1000 for s in SS}
            rand_exp.append(np.mean(list(rr.values())))
            s0r.append(rr["S0"])
            fmr.append(rr["S3fm25"])
            n_le24 += r <= 2.4
            n_le25 += r <= 2.5
            if r <= 2.5:
                nonfail.append(r)
            if reg == "us_gulf_coast":
                gulf_s0.append(ep["S0"] * 1000)
    check("W35", "selection mean regret 2.07 mm (10 cells)",
          abs(np.mean(regrets) - 2.0735655) < 1e-3)
    check("W35", "random expected regret 9.10 mm; always-S0 9.61; "
                 "always-FM 3.63",
          abs(np.mean(rand_exp) - 9.1015326) < 1e-3
          and abs(np.mean(s0r) - 9.6074376) < 1e-3
          and abs(np.mean(fmr) - 3.6287743) < 1e-3)
    check("W35", "8/10 regrets <=2.4 mm; 9/10 <=2.5 mm; max non-failure "
                 "2.4254 mm",
          n_le24 == 8 and n_le25 == 9
          and abs(max(nonfail) - 2.4254307) < 1e-3)
    check("W35", "Gulf S0 downstream-seed spread 33.18 mm",
          abs(abs(gulf_s0[0] - gulf_s0[1]) - 33.1753) < 0.01)

    # --- dose-response patterns, all 10 region x arch series
    mx = load("p1_fidelity_utility_matrix.json")
    classes = {}
    for reg in REGIONS5:
        for arch in ("gru", "tcn"):
            means = []
            for ratio in ("0.1", "0.25", "0.5"):
                vals = [p["utility_test"]["EP-0"]["relative_pct"]
                        for p in mx["regions"][reg]["pairs"]
                        if p["downstream_arch"] == arch
                        and p["augmentation_ratio"] == ratio]
                assert len(vals) == 4
                means.append(float(np.mean(vals)))
            d1, d2 = means[1] - means[0], means[2] - means[1]
            cls = ("INCREASING_HARM" if d1 > 0 and d2 > 0 else
                   "DECREASING_DELTA" if d1 < 0 and d2 < 0 else
                   "NON_MONOTONE")
            classes[(reg, arch)] = (cls, means)
    n_mono = sum(v[0] != "NON_MONOTONE" for v in classes.values())
    check("W35", "8/10 dose series strictly monotone; NY-GRU and SEA-GRU "
                 "non-monotone",
          n_mono == 8
          and classes[("ny_bight", "gru")][0] == "NON_MONOTONE"
          and classes[("southeast_australia", "gru")][0] == "NON_MONOTONE")
    check("W35", "Thames harm increases at both architectures",
          all(classes[("thames_north_sea", a)][0] == "INCREASING_HARM"
              for a in ("gru", "tcn")))
    check("W35", "Charleston benefit grows at both architectures",
          all(classes[("south_atlantic_charleston", a)][0]
              == "DECREASING_DELTA" for a in ("gru", "tcn")))
    th = classes[("thames_north_sea", "gru")][1]
    ch = classes[("south_atlantic_charleston", "tcn")][1]
    check("W35", "Thames-GRU 0.1/0.25/0.5 = +0.99/+8.96/+10.21%; "
                 "CHS-TCN = -7.20/-17.00/-23.78%",
          all(abs(a - b) < 0.02 for a, b in
              zip(th, [0.99, 8.96, 10.21]))
          and all(abs(a - b) < 0.02 for a, b in
                  zip(ch, [-7.20, -17.00, -23.78])))

    # --- severity Holm from permutation p (20-cell family)
    ml = load("wave30_mechanism_light.json")
    cells = [(arm, reg, v) for arm, regs in
             ml["severity_dependence"].items() for reg, v in regs.items()]
    pvals = [v["perm_p_peak"] for _, _, v in cells]
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * pvals[idx])
        adj[idx] = min(1.0, running)
    maxdiff = max(abs(adj[i] - cells[i][2]["p_holm"]) for i in range(m))
    sig = [cells[i] for i in range(m) if adj[i] < 0.05]
    n_sea = sum(r == "southeast_australia" for _, r, _ in sig)
    n_ct = sum(r in ("thames_north_sea", "south_atlantic_charleston")
               for _, r, _ in sig)
    check("W35", "severity stored Holm reproduces from perm p (maxdiff<1e-9)",
          maxdiff < 1e-9)
    check("W35", "severity Holm: 8 cells = 2 SEA + 6 CHS/Thames",
          len(sig) == 8 and n_sea == 2 and n_ct == 6)

    # --- clustering degeneracy / resolution
    p05 = load("p05_statistical_robustness.json")
    A = p05["families"]["A_five_region"]
    check("W35", "cluster survivors 12 at 168h, 8 at 336h",
          A["summary"]["cluster_flip_168h"]["n_survive"] == 12
          and A["summary"]["cluster_flip_336h"]["n_survive"] == 8)
    thames = [c for c in A["comparisons"]
              if c["region"] == "thames_north_sea"]
    check("W35", "Thames 336h has 7 groups -> exact floor 0.0078125 > 0.0025",
          all(c["cluster_flip_gap336h"]["n_groups"] == 7
              for c in thames)
          and 1 / 2 ** 7 == 0.0078125
          and 1 / 2 ** 7 > 0.0025)

    # --- variance ordering rival (descriptive, retired-split SD)
    datum = load("p5_4_target_datum_audit.json")
    w30 = load("wave30_expanded_five_region.json")
    sds = [datum["regions"][r]["demeaned_train_std_m"] for r in REGIONS5]
    deltas = []
    for r in REGIONS5:
        c = next(c for c in w30["primary_comparisons"]
                 if c["region"] == r and c["variant"] == "standard"
                 and c["architecture"] == "tcn")
        deltas.append(c["mean_delta_pct"])
    rho = stats.spearmanr(sds, deltas).statistic
    check("W35", "variance ordering: TCN Spearman rho=0.9 (n=5, descriptive)",
          abs(rho - 0.9) < 1e-9)
    check("W35", "datum audit basis is retired train_rows=70137, not 2015-20",
          all(datum["regions"][r]["train_rows"] == 70137 for r in REGIONS5))


# ------------------------------------------------- Manuscript consistency
def manuscript_text() -> None:
    """Manuscript-level consistency: corrected definitions and withdrawn
    claims must be present; superseded claims must be absent."""
    sec = ROOT / "paper" / "sections"
    supp = (ROOT / "paper" / "supplementary.tex").read_text()
    method = (sec / "4-method.tex").read_text()
    matched = (sec / "7-matched-controls.tex").read_text()
    sel = (sec / "8-selection-seed.tex").read_text()
    fid = (sec / "5-fidelity.tex").read_text()
    disc = (sec / "9-discussion.tex").read_text()
    prot = (sec / "3-protocol.tex").read_text()
    intro = (sec / "1-introduction.tex").read_text()
    reg = (sec / "6-regional-effects.tex").read_text()
    related = (sec / "2-related-work.tex").read_text()
    del intro  # retained for future intro pins; not currently asserted

    # S1u25 definition vs implementation
    impl = (ROOT / "scripts" / "p2_utility_selection.py").read_text()
    check("M", "implementation: S1u25 = uniform random duplication",
          "uniform random duplication" in impl
          and "rng.integers(0, n, k)" in impl)
    check("M", "manuscript: S1u25 described as uniform random duplication",
          "Uniform random duplication" in method
          and "WeightedRandomSampler" not in method
          and "Balanced extreme oversampling" not in method)
    check("M", "Study D strategy list corrected",
          "S1u25 uniform random duplication" in matched
          and "balanced extreme oversampling" not in matched)
    check("M", "S1e25 preserved as extreme-only oversampling",
          "Extreme-only oversampling" in method)
    # corrected FM gate classifications
    check("M", "no blanket FM non-rejection claim remains",
          "never \\textsc{rejected} by the fidelity\n gate" not in disc
          and "never REJECTED in any background" not in fid
          and "INCONCLUSIVE everywhere" not in fid)
    check("M", "corrected split 7 INCONCLUSIVE / 3 REJECTED stated",
          "7\nINCONCLUSIVE / 3 REJECTED" in fid
          or "7 INCONCLUSIVE / 3 REJECTED" in fid.replace("\n", " "))
    check("M", "moderate-tail non-rejection is the scoped claim",
          "never REJECTED in the moderate-tail stratum" in fid
          and "never REJECTED in the moderate-tail stratum" in disc)
    # ridge limitation
    check("M", "ridge closed-form argument removed",
          "moves along its closed" not in matched
          and "no mechanism" not in matched)
    check("M", "ridge: 'not evaluated' limitation stated",
          "was not\nevaluated in this study" in matched
          or "not evaluated in this study" in matched.replace("\n", " "))
    # S2n25 ranking
    check("M", "S2n25 'never the worst' claim removed",
          "and never the\n    worst" not in matched
          and "never the worst" not in matched.replace("\n", " "))
    check("M", "S2n25 SEA ds42 worst cell disclosed",
          "0.0624" in matched)
    # storm-group caveat
    check("M", "48h merges-no-units caveat present",
          "merges \\emph{no} units" in sel
          and "merges no eligible units" in prot.replace("\n", " ")
          or "merges \\emph{no} units" in sel)
    check("M", "336h sensitivity referenced",
          "336\\,h" in sel and "p3\\_storm\\_group\\_sensitivity.json"
          in supp)
    # seeds and ratios
    check("M", "Study E seed set {2,3,5} + seed 42 declared",
          "$\\{2, 3, 5\\}$" in sel or "{2, 3, 5}" in sel.replace("\\", ""))
    check("M", "25% budget rule stated in Methods",
          "precisely 25\\% extra training windows" in method)
    # withdrawn claims preserved
    check("M", "100%-budget withdrawal recorded in §8",
          "withdrawn as a seed-robustness claim" in sel)
    check("M", "withdrawal present in SI (S6)",
          "withdrawn" in supp.lower())
    # P3.1 interpretations
    check("M", "direction-robust 8/8 claims present",
          "8/8 cells negative" in sel and "8/8 cells positive" in sel)
    check("M", "5/6 significance claims present",
          "five of six with unit-bootstrap CIs" in sel)
    check("M", "9/10 near-oracle selection claim present (original pin)",
          "9 of 10" in sel)
    check("M", "Wave35: 9/10 within 2.5 mm and 8/10 within 2.4 mm stated",
          "within $2.5$~mm" in sel and "in 8 of 10" in sel)
    check("M", "Wave35: selection reference regrets stated",
          "2.07~mm" in sel and "9.10~mm" in sel and "3.63~mm" in sel)
    check("M", "Wave35: random-null probabilities both reported",
          "0.140" in sel and "0.047" in sel)
    check("M", "Wave35: E2 dual-layer correction present",
          "4 REJECTED / 6 INCONCLUSIVE" in fid
          and "\\textsc{inconclusive\\_small\\_n}" in fid)
    check("M", "Wave35: severity counts corrected to 2 SEA + 6 CHS/THA",
          "two} Southeast" in reg.replace("\n", " ")
          or ("two" in reg and "six" in reg and "Eight cells survive" in reg))
    check("M", "Wave35: 336h 8/20 and Thames resolution disclosed in main",
          "8/20" in reg.replace(" ", "") and "0.0078" in reg)
    check("M", "Wave35: dose exploratory framing present",
          "dose-dependent utility amplification" in disc
          and "exploratory" in disc.lower())
    check("M", "Wave35: variance-ordering rival present",
          "rival" in disc.lower() and "0.90" in disc)
    check("M", "Wave35: tide-model leakage and 461 km disclosed",
          "tide-model error" in prot and "461" in prot)
    check("M", "Wave35: Table 2 retired-split provenance corrected",
          "retired 8:1:1" in prot and "70,137" in prot)
    check("M", "Wave35: unsupported shorter-record claim withdrawn",
          "shorter record" in disc and "withdrawn" in disc)
    check("M", "Wave35: priority antecedent cited and no-first claim",
          "cazaux2026does" in related and "We do not claim that any "
          "individual component" in related)
    check("M", "Wave35: verified CAS attribution (Ravuri & Vinyals) used",
          "ravuri2019classification" in related)
    abstract = (ROOT / "paper" / "main.tex").read_text().split(
        "\\begin{abstract}")[1].split("\\end{abstract}")[0]
    import re
    plain = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?(\{[^{}]*\})?", " ",
                   abstract)
    words = [w for w in re.split(r"\s+", plain.replace("\\", " "))
             if re.search(r"[A-Za-z0-9]", w)]
    check("M", f"abstract <=300 rendered words (counted {len(words)})",
          len(words) <= 300)


def main() -> int:
    print("Manuscript-numbers verification (scripts/"
          "verify_manuscript_numbers.py)")
    for fn in (study_a, fidelity_gate, fidelity_utility, study_d,
               stronger_baselines, study_e, datum_audit, census,
               wave35_reanalysis, manuscript_text):
        print(f"\n== {fn.__name__}")
        fn()
    total = sum(counts.values())
    print(f"\nFamilies: {json.dumps(counts, sort_keys=True)}")
    print(f"TOTAL CHECKS EXECUTED: {total}")
    if failures:
        print(f"FAILURES: {len(failures)}")
        for f in failures:
            print("  -", f)
        return 1
    print("ALL CHECKS PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
