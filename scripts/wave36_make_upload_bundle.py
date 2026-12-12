#!/usr/bin/env python3
"""Create the small (<50 MB) anonymous MLST supplementary review bundle.

The full 108 MB reproducibility ZIP remains available as the complete audit
archive. This bundle contains the anonymous SI PDF, the 7 main + 2 new
scientific figure PDFs, all 45 frozen result JSONs and the code/tests needed
to rerun the numerical verifier. Prediction arrays, checkpoints, geo data,
SVG/PNG sources and build products are omitted.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SUB = ROOT / "paper" / "submission"
PKG = SUB / "packages"
STAGE = PKG / "review_bundle"

# Minimal code set for verify_manuscript_numbers.py + its test.
CODE = [
    "scripts/verify_manuscript_numbers.py",
    "scripts/wave35_targeted_reanalysis.py",
    "scripts/p2_utility_selection.py",
    "scripts/wave30_analysis.py",
    "scripts/p05_statistical_robustness.py",
]


def main() -> None:
    if STAGE.exists():
        shutil.rmtree(STAGE)
    STAGE.mkdir(parents=True)

    shutil.copy2(SUB / "supplementary_anonymous.pdf",
                 STAGE / "supplementary_anonymous.pdf")

    figdir = STAGE / "paper" / "figures"
    figdir.mkdir(parents=True)
    for p in sorted((ROOT / "paper" / "figures").glob("*.pdf")):
        shutil.copy2(p, figdir / p.name)

    for rel in CODE:
        src = ROOT / rel
        if src.exists():
            dst = STAGE / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

    for src in sorted((ROOT / "data" / "results").iterdir()):
        if src.is_file() and src.suffix in {".json", ".csv"}:
            dst = STAGE / "data" / "results" / src.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

    # The verifier reads the manuscript source for wording pins.
    for rel in ["paper/main.tex", "paper/supplementary.tex",
                "paper/sections/1-introduction.tex",
                "paper/sections/2-related-work.tex",
                "paper/sections/4-method.tex",
                "paper/sections/10-conclusion.tex",
                "paper/sections/3-protocol.tex",
                "paper/sections/5-fidelity.tex",
                "paper/sections/6-regional-effects.tex",
                "paper/sections/7-matched-controls.tex",
                "paper/sections/8-selection-seed.tex",
                "paper/sections/9-discussion.tex"]:
        dst = STAGE / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, dst)

    # Neutralise local absolute paths in the two legacy JSONs that carry
    # them; all numeric content is unchanged (same rule as full package).
    for name in ["timegrad_96_72.json", "diffusion_ts_96_72.json"]:
        p = STAGE / "data" / "results" / name
        if p.exists():
            p.write_text(p.read_text().replace("/data/yingda/TideTail", ".")
                         .replace("/home/yingda/TideTail", "."))
    # Sanitise identity tokens in ALL copied text sources. The verifier needs
    # the scientific sections, not the identified conditional author/URL
    # branches; replacing these tokens keeps every numerical pin intact.
    replacements = [
        ("/data/yingda/TideTail", "."),
        ("/home/yingda/TideTail", "."),
        ("/data/yingda", "./data_external"),
        ("/home/yingda", "./home"),
        ("Yingda-Yu/TideTail", "anonymous-review/TideTail"),
        ("Yingda Yu", "Anonymous Author"),
        ("Tong Mengxue", "Anonymous Coauthor"),
        ("Rong Jia", "Anonymous Coauthor"),
        ("yingda", "anonymous-user"),
    ]
    for p in STAGE.rglob("*"):
        if p.is_file() and p.suffix in {".py", ".tex", ".json", ".md"}:
            s = p.read_text(errors="ignore")
            new = s
            for old, rep in replacements:
                new = new.replace(old, rep)
            if new != s:
                p.write_text(new)

    (STAGE / "BUNDLE_CONTENTS.md").write_text(
        "# MLST anonymous supplementary review bundle\n\n"
        "- `supplementary_anonymous.pdf`: complete 23-page SI for reviewers.\n"
        "- `paper/figures/`: vector figure PDFs.\n"
        "- `data/results/`: all 45 frozen result JSONs plus CSV audits.\n"
        "- `scripts/`: numerical verification and Wave3.5 re-analysis.\n"
        "- `paper/sections/`: wording-pin sources for the verifier.\n\n"
        "This is a verification bundle, not a complete retraining "
        "environment: prediction arrays, checkpoints, geo base data and raw "
        "licensed observations are omitted. The full reproducibility archive "
        "is delivered separately. Run `python3 "
        "scripts/verify_manuscript_numbers.py` from this directory.\n")

    out = PKG / "MLST_SUPPLEMENTARY_BUNDLE.zip"
    if out.exists():
        out.unlink()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in sorted(STAGE.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(STAGE))
    size = out.stat().st_size
    print(json.dumps({"bundle": str(out), "bytes": size,
                      "MB": round(size / 1e6, 2),
                      "under_50MB": size < 50_000_000}, indent=1))


if __name__ == "__main__":
    main()
