#!/usr/bin/env python3
"""P1.0 — Artifact provenance registry for the science-upgrade programme.

Builds docs/audits/P1_ARTIFACT_PROVENANCE.csv (one row per artifact) and
docs/audits/P1_ARTIFACT_PROVENANCE_SUMMARY.json (availability verdicts for
categories A-D of the Owner mandate).

Sources of truth:
  * docs/audits/SCIENCE_UPGRADE_BASELINE_MANIFEST.json (authoritative SHA256
    of the frozen Wave 3.2.1 baseline); every on-disk artifact is re-hashed
    and cross-checked against it.
  * meta_json embedded in the primary-2024 prediction arrays (v2 benchmark).
  * on-disk scan of data/predictions, data/checkpoints,
    data/results/fidelity_checkpoints and data/results/*_samples*.npz.

Availability categories (Owner mandate P1.0):
  A  original 2024-only seven-configuration benchmark
  B  expanded 2022-2024 five-region FM experiments (downstream arrays)
  C  physics ablation
  D  tail calibration
Legacy/historical-backup prediction copies are NEVER substituted for
expanded-split predictions; they are labelled backup_status=historical_backup.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "docs" / "audits" / "SCIENCE_UPGRADE_BASELINE_MANIFEST.json"
OUT_CSV = ROOT / "docs" / "audits" / "P1_ARTIFACT_PROVENANCE.csv"
OUT_SUMMARY = ROOT / "docs" / "audits" / "P1_ARTIFACT_PROVENANCE_SUMMARY.json"

REGIONS = [
    "south_atlantic_charleston",
    "ny_bight",
    "us_gulf_coast",
    "southeast_australia",
    "thames_north_sea",
]

TRAIN_DATES = "2015-01-01/2020-12-31"
VAL_DATES = "2021-01-01/2021-12-31"
TEST_DATES_PRIMARY = "2024-01-01/2024-12-31"
TEST_DATES_EXPANDED = "2022-01-01/2024-12-31"

RESIDUAL_SEMANTICS = (
    "truth=obs_residual (storm-surge residual, m, MLLW datum); "
    "target=72h hourly residual forecast; total water = residual + future_tide"
)
BASELINE_SEMANTICS = (
    "truth=true_res/true_tw; prediction=pred_res/pred_tw "
    "(persistence or seasonal climatology baseline, residual and total water)"
)
SAMPLE_SEMANTICS = (
    "generated residual windows (72h) drawn from a generator checkpoint, "
    "with real_test reference windows; NOT independent observed events"
)

# downstream v2 prediction naming: {region}_{group}_{arch}_seed{n}.npz
PRED_RE = re.compile(
    r"^(?P<region>" + "|".join(REGIONS) + r")_"
    r"(?P<group>A0_real_only|A1_oversampling|A2_history_noise|"
    r"A3_fm_s(?P<fmseed>\d+)_ratio_(?P<ratio>[0-9.]+))_"
    r"(?P<arch>gru|tcn|lstm|transformer)_seed(?P<seed>\d+)$"
)
# baseline predictions: {region}_{kind}_v2.npz (baselines_v2 dir) and the
# wave17-era {region}_{kind}.npz / {region}_{kind}_24h.npz copies inside v2/
BASE_RE = re.compile(
    r"^(?P<region>" + "|".join(REGIONS) + r")_"
    r"(?P<kind>persistence|seasonal|seasonal_24h)(_v2)?$"
)
# data/checkpoints generator checkpoints: {config}_{region}_seed{n}.pt
CKPT_CONFIGS = ["diffusion_ts", "flow_matching_tailaware", "flow_matching",
                "timegrad", "vae"]
# fidelity checkpoints (frozen P2 set): {region}_{config}_seed{n}.pt
FID_CONFIGS = ["cvae", "ddpm_cond", "diffusion_ts", "flow_matching",
               "tail_aware_fm", "timegrad", "wgan_gp"]
# generator sample draws in data/results: {config}_{region}_seed{n}_samples.npz
SAMPLE_CONFIGS = ["diffusion_ts", "timegrad", "vae"]


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_v2_name(name: str) -> dict | None:
    m = PRED_RE.match(name)
    if not m:
        return None
    d = m.groupdict()
    group = d["group"]
    if group.startswith("A3_fm"):
        gen_cfg, gen_seed = "flow_matching", d["fmseed"]
        ratio = d["ratio"]
        arm = group
        gen_ckpt = f"data/checkpoints/flow_matching_{d['region']}_seed{d['fmseed']}.pt"
    else:
        gen_cfg, gen_seed, ratio = "none (real-data-only arm)", "", "0.0"
        arm = group
        gen_ckpt = ""
    return {
        "region": d["region"], "arm": arm, "generator_config": gen_cfg,
        "generator_seed": gen_seed, "augmentation_ratio": ratio,
        "downstream_arch": d["arch"], "downstream_seed": d["seed"],
        "generator_checkpoint": gen_ckpt,
    }


def backup_status(path: str) -> str:
    parts = Path(path).parts
    if any(p.startswith(("v2_before_", "v2_backup_")) for p in parts):
        return "historical_backup"
    return "original"


def base_row(path: str, kind: str) -> dict:
    return {
        "artifact_path": path, "artifact_type": kind, "sha256": "", "bytes": "",
        "in_baseline_manifest": "no", "sha_matches_manifest": "n/a",
        "experiment_id": "", "protocol": "", "region": "", "arm": "",
        "generator_config": "", "generator_seed": "",
        "generator_checkpoint": "",
        "augmentation_ratio": "", "downstream_arch": "",
        "downstream_seed": "",
        "train_dates": "", "val_dates": "", "test_dates": "",
        "prediction_timestamp_min_utc": "",
        "prediction_timestamp_max_utc": "",
        "n_windows": "", "truth_semantics": "", "target_semantics": "",
        "checkpoint_provenance": "", "backup_status": "",
        "availability_category": "",
        "availability_status": "", "notes": "",
    }


def row_from_pred(path_str: str, sha: str, nbytes: int, in_manifest: bool,
                  sha_ok: str, parsed: dict | None, meta: dict | None,
                  ts_min: str, ts_max: str, n_windows: int,
                  is_baseline: bool) -> dict:
    r = base_row(path_str, "baseline_prediction" if is_baseline
                 else "downstream_prediction")
    r.update(sha256=sha, bytes=nbytes,
             in_baseline_manifest="yes" if in_manifest else "no",
             sha_matches_manifest=sha_ok)
    r["backup_status"] = backup_status(path_str)
    if is_baseline:
        r["experiment_id"] = "primary2024_benchmark"
        r["protocol"] = "primary_2024"
        r["test_dates"] = TEST_DATES_PRIMARY
        r["truth_semantics"] = BASELINE_SEMANTICS
        r["availability_category"] = "A"
        r["availability_status"] = "AVAILABLE"
        return r
    r["experiment_id"] = "primary2024_benchmark"
    r["protocol"] = "primary_2024"
    r["train_dates"] = TRAIN_DATES
    r["val_dates"] = VAL_DATES
    r["test_dates"] = TEST_DATES_PRIMARY
    r["truth_semantics"] = RESIDUAL_SEMANTICS
    r["target_semantics"] = RESIDUAL_SEMANTICS
    r["availability_category"] = "A"
    r["availability_status"] = "AVAILABLE"
    if parsed:
        r.update(region=parsed["region"], arm=parsed["arm"],
                 generator_config=parsed["generator_config"],
                 generator_seed=parsed["generator_seed"],
                 generator_checkpoint=parsed["generator_checkpoint"],
                 augmentation_ratio=parsed["augmentation_ratio"],
                 downstream_arch=parsed["downstream_arch"],
                 downstream_seed=parsed["downstream_seed"])
    if meta:
        keep = ("git_sha", "data_pipeline_version", "declustering_method",
                "pot_clusters_2024")
        r["checkpoint_provenance"] = json.dumps(
            {k: meta[k] for k in keep if k in meta}, sort_keys=True)
    if ts_min:
        r["prediction_timestamp_min_utc"] = ts_min
        r["prediction_timestamp_max_utc"] = ts_max
        r["n_windows"] = n_windows
    else:
        r["availability_status"] = "PROVENANCE_UNVERIFIED"
        r["notes"] = "no timestamps array inside npz"
    # historical backup copies must never stand in for expanded-split preds
    if r["backup_status"] == "historical_backup":
        r["notes"] = (r["notes"] + "; " if r["notes"] else "") + \
            "historical backup copy of the primary-2024 protocol; NOT an " \
            "expanded 2022-2024 split artifact"
        r["availability_category"] = "A-backup"
    return r


def row_from_checkpoint(path_str: str, sha: str, nbytes: int,
                        in_manifest: bool, sha_ok: str, region: str,
                        config: str, seed: str, fid: bool) -> dict:
    r = base_row(path_str, "generator_checkpoint")
    r.update(sha256=sha, bytes=nbytes,
             in_baseline_manifest="yes" if in_manifest else "no",
             sha_matches_manifest=sha_ok, region=region,
             generator_config=config, generator_seed=seed,
             train_dates=TRAIN_DATES, val_dates=VAL_DATES,
             backup_status="original",
             truth_semantics="n/a (model weights)", target_semantics="n/a")
    if fid:
        r["experiment_id"] = "wave30_generator_fidelity_p2_frozen"
        r["protocol"] = "generator_fidelity"
        r["availability_category"] = "A"
        r["availability_status"] = "AVAILABLE"
        r["checkpoint_provenance"] = (
            "frozen P2 fidelity checkpoint (7 configs x 5 regions x 2 seeds); "
            "trained on the 2015-2020 train split per the stratified "
            "protocol; creator training script and per-config hyper-params "
            "recorded in data/results/wave30_generator_fidelity.json")
    else:
        r["experiment_id"] = "primary2024_benchmark"
        r["protocol"] = "primary_2024"
        r["availability_category"] = "A"
        r["availability_status"] = "AVAILABLE"
        r["checkpoint_provenance"] = (
            "generator checkpoint trained on the 2015-2020 train split "
            "(wave17 protocol); consumed by run_a3_flowmatching_augment.py "
            "and the gen-benchmark/eval scripts")
    return r


def row_from_samples(path_str: str, sha: str, nbytes: int, in_manifest: bool,
                     sha_ok: str, region: str, config: str, seed: str,
                     physics: bool, n_draws: int) -> dict:
    r = base_row(path_str,
                 "fm_generated_samples" if physics else "generator_samples")
    r.update(sha256=sha, bytes=nbytes,
             in_baseline_manifest="yes" if in_manifest else "no",
             sha_matches_manifest=sha_ok, region=region, n_windows=n_draws,
             backup_status="original",
             truth_semantics=SAMPLE_SEMANTICS, target_semantics=SAMPLE_SEMANTICS)
    if physics:
        r["experiment_id"] = "wave28_physics_ablation"
        r["protocol"] = "physics_ablation"
        r["generator_config"] = "flow_matching (physics-conditioned arms)"
        r["availability_category"] = "C"
        r["availability_status"] = "AVAILABLE"
        r["notes"] = ("FM sample draws for the physics ablation; stored for "
                      "2/5 regions only (ny_bight, south_atlantic_charleston)")
    else:
        r["experiment_id"] = "primary2024_generator_samples"
        r["protocol"] = "primary_2024"
        r["generator_config"] = config
        r["generator_seed"] = seed
        r["availability_category"] = "A"
        r["availability_status"] = "AVAILABLE"
        r["notes"] = ("generator sample draws; draws from one fitted "
                      "history are NOT independent events")
    return r


def scan_npz(path: Path):
    """Return (ts_min_iso, ts_max_iso, n_windows, meta_json_dict, n_first_dim)."""
    import numpy as np
    z = np.load(path, allow_pickle=True)
    ts_min = ts_max = ""
    n_windows = ""
    meta = None
    n0 = ""
    if "timestamps" in z.files:
        ts = z["timestamps"].astype("int64")
        n_windows = int(ts.size)
        ts_min = datetime.fromtimestamp(int(ts.min()) / 1e9,
                                        tz=timezone.utc).strftime("%Y-%m-%dT%H:%MZ")
        ts_max = datetime.fromtimestamp(int(ts.max()) / 1e9,
                                        tz=timezone.utc).strftime("%Y-%m-%dT%H:%MZ")
    if "meta_json" in z.files:
        try:
            meta = json.loads(str(z["meta_json"].ravel()[0]))
        except (json.JSONDecodeError, TypeError, ValueError):
            meta = None
    for k in z.files:
        a = z[k]
        if a.ndim >= 2:
            n0 = int(a.shape[0])
            break
    if n_windows == "" and n0 != "":
        n_windows = n0
    return ts_min, ts_max, n_windows, meta, n0


def build_rows(verify: bool) -> tuple[list[dict], list[str]]:
    manifest = json.loads(MANIFEST.read_text())
    manifest_sha = {e["path"]: (e["sha256"], e.get("bytes"))
                    for section in ("prediction_arrays", "checkpoints",
                                    "experiment_results",
                                    "dataset_and_split_manifests")
                    for e in manifest.get(section, [])}
    rows: list[dict] = []
    problems: list[str] = []

    def check(path_str: str) -> tuple[str, int, bool, str]:
        p = ROOT / path_str
        if not p.exists():
            problems.append(f"MISSING on disk: {path_str}")
            return "", 0, path_str in manifest_sha, "FILE_MISSING"
        sha = sha256_of(p)
        nbytes = p.stat().st_size
        in_m = path_str in manifest_sha
        if in_m and manifest_sha[path_str][0] != sha:
            problems.append(f"SHA256 MISMATCH vs baseline manifest: {path_str}")
            return sha, nbytes, in_m, "MISMATCH"
        return sha, nbytes, in_m, "ok" if in_m else "not_in_manifest"

    # 1) prediction arrays (all on-disk, incl. historical backups)
    pred_files = sorted(
        str(p.relative_to(ROOT))
        for p in (ROOT / "data" / "predictions").rglob("*.npz"))
    for path_str in pred_files:
        sha, nbytes, in_m, sha_ok = check(path_str)
        name = Path(path_str).stem
        parsed = parse_v2_name(name)
        mb = BASE_RE.match(name)
        is_baseline = mb is not None
        if parsed is None and not is_baseline:
            problems.append(f"UNPARSED prediction name: {path_str}")
        if (ROOT / path_str).exists() and sha_ok != "FILE_MISSING":
            ts_min, ts_max, n_windows, meta, _ = scan_npz(ROOT / path_str)
        else:
            ts_min = ts_max = n_windows = ""
            meta = None
        rows.append(row_from_pred(path_str, sha, nbytes, in_m, sha_ok,
                                  parsed, meta, ts_min, ts_max, n_windows,
                                  is_baseline))

    # 2) generator checkpoints (data/checkpoints)
    for p in sorted((ROOT / "data" / "checkpoints").glob("*.pt")):
        path_str = str(p.relative_to(ROOT))
        sha, nbytes, in_m, sha_ok = check(path_str)
        stem = p.stem  # {config}_{region}_seed{n}
        seed = stem.rsplit("_seed", 1)[1]
        head = stem[: -len(f"_seed{seed}")]
        config = next((c for c in sorted(CKPT_CONFIGS, key=len, reverse=True)
                       if head.startswith(c + "_")), None)
        region = head[len(config) + 1:] if config else ""
        if not config or region not in REGIONS:
            problems.append(f"UNPARSED checkpoint name: {path_str}")
            config = config or head
            region = region or ""
        rows.append(row_from_checkpoint(path_str, sha, nbytes, in_m, sha_ok,
                                        region, config, seed, fid=False))

    # 3) frozen P2 fidelity checkpoints
    for p in sorted((ROOT / "data" / "results" / "fidelity_checkpoints")
                    .glob("*.pt")):
        path_str = str(p.relative_to(ROOT))
        sha, nbytes, in_m, sha_ok = check(path_str)
        stem = p.stem  # {region}_{config}_seed{n}
        seed = stem.rsplit("_seed", 1)[1]
        head = stem[: -len(f"_seed{seed}")]
        config = next((c for c in sorted(FID_CONFIGS, key=len, reverse=True)
                       if head.endswith("_" + c)), None)
        region = head[: -len(config) - 1] if config else ""
        if not config or region not in REGIONS:
            problems.append(f"UNPARSED fidelity checkpoint name: {path_str}")
            config = config or head
            region = region or ""
        rows.append(row_from_checkpoint(path_str, sha, nbytes, in_m, sha_ok,
                                        region, config, seed, fid=True))

    # 4) physics-ablation FM sample draws (data/results/wave28_physics_samples_*)
    for p in sorted(ROOT.glob("data/results/wave28_physics_samples_*.npz")):
        path_str = str(p.relative_to(ROOT))
        sha, nbytes, in_m, sha_ok = check(path_str)
        region = p.stem.replace("wave28_physics_samples_", "")
        ts_min, ts_max, n_windows, meta, _ = scan_npz(p)
        n_draws = n_windows
        rows.append(row_from_samples(path_str, sha, nbytes, in_m, sha_ok,
                                     region, "", "", physics=True,
                                     n_draws=n_draws))

    # 5) other generator sample draws ({config}_{region}_seed{n}_samples.npz)
    for p in sorted(ROOT.glob("data/results/*_samples.npz")):
        if p.name.startswith("wave28_physics_samples_"):
            continue
        path_str = str(p.relative_to(ROOT))
        sha, nbytes, in_m, sha_ok = check(path_str)
        stem = p.stem.replace("_samples", "")
        seed = stem.rsplit("_seed", 1)[1]
        head = stem[: -len(f"_seed{seed}")]
        config = next((c for c in sorted(SAMPLE_CONFIGS, key=len, reverse=True)
                       if head.startswith(c + "_")), None)
        region = head[len(config) + 1:] if config else ""
        if not config or region not in REGIONS:
            problems.append(f"UNPARSED sample-draw name: {path_str}")
            config = config or head
            region = region or ""
        _, _, n_draws, _, _ = scan_npz(p)
        rows.append(row_from_samples(path_str, sha, nbytes, in_m, sha_ok,
                                     region, config, seed, physics=False,
                                     n_draws=n_draws))
    return rows, problems


def summarise(rows: list[dict], problems: list[str]) -> dict:
    def count(pred):
        sel = [r for r in rows if pred(r)]
        return {"artifacts": len(sel),
                "available": sum(r["availability_status"] == "AVAILABLE"
                                 for r in sel),
                "missing": sum(r["availability_status"] == "FILE_MISSING"
                               for r in sel),
                "unverified": sum(r["availability_status"]
                                  == "PROVENANCE_UNVERIFIED" for r in sel)}

    v2_orig = [r for r in rows if r["artifact_type"] == "downstream_prediction"
               and r["backup_status"] == "original"]
    arms = sorted({r["arm"] for r in v2_orig})
    a_cfgs = sorted({r["generator_config"] for r in rows
                     if r["artifact_type"] == "generator_checkpoint"
                     and r["experiment_id"] == "wave30_generator_fidelity_p2_frozen"})
    return {
        "registry_version": "p1_artifact_provenance_v1",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ"),
        "baseline_manifest": str(MANIFEST.relative_to(ROOT)),
        "integrity_problems": problems,
        "counts": {
            "prediction_arrays_total": count(
                lambda r: r["artifact_type"] == "downstream_prediction"),
            "baseline_predictions": count(
                lambda r: r["artifact_type"] == "baseline_prediction"),
            "generator_checkpoints": count(
                lambda r: r["artifact_type"] == "generator_checkpoint"),
            "sample_draw_sets": count(
                lambda r: r["artifact_type"].endswith("samples")),
        },
        "availability": {
            "A_original_2024_only_seven_config_benchmark": {
                "status": "AVAILABLE",
                "downstream_prediction_arrays_original": len(v2_orig),
                "arms": arms,
                "baseline_prediction_arrays": 10,
                "fidelity_checkpoints": 70,
                "fidelity_configs": a_cfgs,
                "note": ("2024-only test protocol arrays carry timestamps, "
                         "event_ids and embedded provenance meta_json "
                         "(data_pipeline_version=wave17_v2)."),
            },
            "B_expanded_2022_2024_five_region_fm": {
                "status": "MISSING_ARRAYS_RESULTS_ONLY",
                "stored_downstream_prediction_arrays": 0,
                "results_json_present": [
                    "data/results/wave30_expanded_five_region.json",
                    "data/results/wave28_expanded_eval.json",
                    "data/results/wave30_expanded_event_metrics.csv"],
                "note": ("No expanded-split (2022-2024) downstream "
                         "prediction arrays were ever persisted: "
                         "wave28_expanded_eval.py and wave30 scripts "
                         "compute metrics in-memory and store only "
                         "aggregated JSON/CSV. Historical-backup copies of "
                         "the primary-2024 arrays are NOT a substitute. "
                         "P1.2 therefore completes the valid historical "
                         "(2024-only) endpoint analyses and prepares a "
                         "minimal reproduction plan within the authorized "
                         "P2 budget."),
            },
            "C_physics_ablation": {
                "status": "PARTIAL",
                "results_json_regions": ["ny_bight",
                                         "south_atlantic_charleston"],
                "fm_sample_draw_regions": ["ny_bight",
                                           "south_atlantic_charleston"],
                "note": ("wave28 physics ablation results and FM sample "
                         "draws exist for 2/5 regions; the other three "
                         "regions were never run under the physics arm. "
                         "wave27_physics_fm.json is the historical "
                         "single-batch predecessor."),
            },
            "D_tail_calibration": {
                "status": "PARTIAL",
                "results_json_regions": ["southeast_australia",
                                         "thames_north_sea"],
                "stored_prediction_arrays": 0,
                "note": ("wave32 tail calibration results exist for 2/5 "
                         "regions; no prediction arrays were stored."),
            },
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--no-verify", action="store_true",
                    help="trust baseline-manifest SHA256 without re-hashing")
    args = ap.parse_args()
    if args.no_verify:
        raise SystemExit("re-hashing is mandatory for the registry")
    rows, problems = build_rows(verify=True)
    fields = list(rows[0].keys())
    with open(OUT_CSV, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    summary = summarise(rows, problems)
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"rows={len(rows)}  problems={len(problems)}")
    for p in problems:
        print("  !", p)
    print(f"CSV -> {OUT_CSV.relative_to(ROOT)}")
    print(f"summary -> {OUT_SUMMARY.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
