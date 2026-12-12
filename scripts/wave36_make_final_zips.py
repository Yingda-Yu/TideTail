#!/usr/bin/env python3
"""Assemble EDITOR_ONLY_PACKAGE.zip and ANONYMOUS_REVIEW_PACKAGE.zip.

Hard rule: the anonymous zip must not contain any file whose name/path says
identified, title page, author declarations, cover letter (identified),
owner checklist, policy report with repository URLs, or any review history.
Its member list is verified after writing and the result is appended to the
scan JSON.
"""
from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SUB = ROOT / "paper" / "submission"
PKG = SUB / "packages"
W36 = ROOT / "paper" / "review" / "wave36"


def add(z: zipfile.ZipFile, src: Path, arc: str) -> None:
    z.write(src, arc)


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def build_editor() -> Path:
    out = PKG / "EDITOR_ONLY_PACKAGE.zip"
    if out.exists():
        out.unlink()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for name in ["main_identified.pdf", "supplementary_identified.pdf",
                     "main_anonymous.pdf", "supplementary_anonymous.pdf",
                     "TITLE_PAGE_DRAFT.md", "AUTHOR_DECLARATIONS_DRAFT.md",
                     "COVER_LETTER_FINAL_DRAFT.md",
                     "JOURNAL_POLICY_VERIFICATION.md",
                     "SUBMISSION_CHECKLIST.md"]:
            p = SUB / name
            if p.exists():
                add(z, p, name)
        add(z, W36 / "FINAL_INTEGRITY_REPORT.md",
            "integrity/FINAL_INTEGRITY_REPORT.md")
        add(z, W36 / "ANONYMIZATION_AUDIT.md",
            "integrity/ANONYMIZATION_AUDIT.md")
        add(z, W36 / "CITATION_INTEGRITY_AUDIT.md",
            "integrity/CITATION_INTEGRITY_AUDIT.md") if \
            (W36 / "CITATION_INTEGRITY_AUDIT.md").exists() else None
        add(z, PKG / "ANONYMOUS_REPRODUCIBILITY_PACKAGE.zip",
            "ANONYMOUS_REPRODUCIBILITY_PACKAGE.zip")
    return out


def build_anonymous() -> tuple[Path, list[str]]:
    out = PKG / "ANONYMOUS_REVIEW_PACKAGE.zip"
    if out.exists():
        out.unlink()
    forbidden = ("identified", "TITLE_PAGE", "AUTHOR_DECLARATIONS",
                 "COVER_LETTER", "OWNER", "review/wave", "JOURNAL_POLICY",
                 "FINAL_INTEGRITY", "ANONYMIZATION_AUDIT")
    members = []
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for name in ["main_anonymous.pdf", "supplementary_anonymous.pdf"]:
            add(z, SUB / name, name)
            members.append(name)
        add(z, PKG / "MLST_SUPPLEMENTARY_BUNDLE.zip",
            "MLST_SUPPLEMENTARY_BUNDLE.zip")
        members.append("MLST_SUPPLEMENTARY_BUNDLE.zip")
        # A short reviewer-facing readme only; no identity/policy history.
        readme = SUB / "ANONYMOUS_REVIEW_README.txt"
        readme.write_text(
            "Anonymous review package\n"
            "========================\n"
            "main_anonymous.pdf: complete manuscript for review.\n"
            "supplementary_anonymous.pdf: complete supplementary information.\n"
            "MLST_SUPPLEMENTARY_BUNDLE.zip: SI + vector figures + frozen\n"
            "result tables and a numerical verifier (7.7 MB). Unzip and run\n"
            "python3 scripts/verify_manuscript_numbers.py.\n\n"
            "A full reproducibility archive (code, tests, tracked prediction\n"
            "arrays and checkpoints) can be supplied through the editor if\n"
            "requested; repository-access mechanics during anonymous review\n"
            "are subject to journal guidance.\n")
        add(z, readme, readme.name)
        members.append(readme.name)

    with zipfile.ZipFile(out) as z:
        names = z.namelist()
    bad = [n for n in names if any(f.lower() in n.lower() for f in forbidden)]
    assert not bad, f"forbidden anonymous members: {bad}"
    return out, names


def main() -> None:
    PKG.mkdir(exist_ok=True)
    ed = build_editor()
    an, names = build_anonymous()
    hashes = {p.name: {"bytes": p.stat().st_size, "sha256": sha(p)}
              for p in [ed, an, PKG / "ANONYMOUS_REPRODUCIBILITY_PACKAGE.zip",
                        PKG / "MLST_SUPPLEMENTARY_BUNDLE.zip"] if p.exists()}
    (PKG / "PACKAGE_SHA256.json").write_text(json.dumps(hashes, indent=2) + "\n")
    print(json.dumps({"editor_only_mb": round(ed.stat().st_size / 1e6, 1),
                      "anonymous_mb": round(an.stat().st_size / 1e6, 2),
                      "anonymous_members": names,
                      "hashes": hashes}, indent=1))


if __name__ == "__main__":
    main()
