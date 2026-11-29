#!/usr/bin/env python3
"""Science Upgrade P0.1 — freeze the Wave 3.2.1 research version.

Produces docs/audits/SCIENCE_UPGRADE_BASELINE_MANIFEST.json with SHA256 of
every artifact needed to reproduce or audit the baseline: manuscript PDF,
dataset/split manifests, all result JSON/CSV, all checkpoints, all
prediction arrays, plus runner/resource state.

Run: python3 scripts/make_science_upgrade_manifest.py [--quick]
(--quick skips 5 GB prediction-array hashing, recording sizes only.)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import socket
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "audits" / "SCIENCE_UPGRADE_BASELINE_MANIFEST.json"


def sha256(path: Path, buf: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(buf):
            h.update(chunk)
    return h.hexdigest()


def hash_dir(root: Path, pattern: str, quick: bool = False) -> list[dict]:
    items = []
    for p in sorted(root.glob(pattern)):
        if not p.is_file():
            continue
        entry = {"path": str(p.relative_to(ROOT)),
                 "bytes": p.stat().st_size}
        if not quick or p.stat().st_size < 50_000_000:
            entry["sha256"] = sha256(p)
        else:
            entry["sha256"] = None  # too large for quick mode
        items.append(entry)
    return items


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    git_sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
        text=True, check=True).stdout.strip()
    git_dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT,
                               capture_output=True, text=True,
                               check=True).stdout.strip()

    pdf = ROOT / "paper" / "main.pdf"
    manifest = {
        "manifest_version": "science_upgrade_baseline_v1",
        "purpose": "P0.1 freeze of Wave 3.2.1 as immutable reference "
                   "(owner mandate: Scientific Strengthening & AI for Science "
                   "Submission Upgrade)",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_head": git_sha,
        "git_dirty": git_dirty or "CLEAN",
        "paper_pdf": {"path": "paper/main.pdf", "sha256": sha256(pdf),
                      "bytes": pdf.stat().st_size},
        "dataset_and_split_manifests": hash_dir(
            ROOT / "data" / "manifests", "**/*", args.quick),
        "experiment_results": hash_dir(ROOT / "data" / "results", "**/*.json",
                                       args.quick)
        + hash_dir(ROOT / "data" / "results", "**/*.csv", args.quick),
        "checkpoints": (hash_dir(ROOT / "data" / "checkpoints", "**/*",
                                 args.quick)
                        + hash_dir(ROOT / "data" / "results",
                                   "fidelity_checkpoints/**/*", args.quick)),
        "prediction_arrays": hash_dir(ROOT / "data" / "predictions", "**/*.npz",
                                      args.quick),
        "runner_state": {
            "hostname": socket.gethostname(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "cpu_count": os.cpu_count(),
            "loadavg": os.getloadavg(),
            "gpu0_prohibited": True,
        },
        "elapsed_s": None,
    }
    try:
        import torch  # runner torch version for reproducibility
        manifest["runner_state"]["torch"] = torch.__version__
    except ImportError:
        manifest["runner_state"]["torch"] = None
    manifest["elapsed_s"] = round(time.time() - t0, 1)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(manifest, indent=2))
    n = (len(manifest["dataset_and_split_manifests"])
         + len(manifest["experiment_results"])
         + len(manifest["checkpoints"])
         + len(manifest["prediction_arrays"]))
    print(f"[OK] {OUT} — {n} artifacts hashed "
          f"({manifest['elapsed_s']}s, quick={args.quick})")


if __name__ == "__main__":
    main()
