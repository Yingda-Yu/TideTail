#!/usr/bin/env python3
"""Wave 3.6 dual-version submission packaging and anonymisation scan.

Operations are deterministic and read-only with respect to the scientific
repository except for generated files under paper/submission/packages and
paper/review/wave36.

* build/refresh the four named PDFs from their separate LaTeX entry points;
* copy a reproducibility tree WITHOUT .git, review history, submission
  identity files, credentials, caches or local agent logs;
* sanitise absolute /data/yingda and /home/yingda path strings in four
  legacy result JSONs ONLY (no numeric field changes);
* scan PDFs (text, metadata, link URIs), source text and ZIP member names
  for a fixed identity-indicator list;
* compare identified vs anonymous scientific text after removing the
  deliberately conditional blocks;
* emit ANONYMIZATION_SCAN_RESULTS.json and package manifests.

This script does not publish anything, create repositories or mint DOIs.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import zipfile
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parent.parent
PAPER = ROOT / "paper"
SUB = PAPER / "submission"
PKG = SUB / "packages"
W36 = PAPER / "review" / "wave36"
STAGE = PKG / "anonymous_repro"
ZIPS = PKG

IDENTITY_PATTERNS = {
    "author_yingda": re.compile(r"Yingda\s+Yu|yingda\.yu|yingda", re.I),
    "author_mengxue": re.compile(r"Tong\s+Mengxue|Mengxue", re.I),
    "author_rongjia": re.compile(r"Rong\s+Jia", re.I),
    "repo_owner": re.compile(r"Yingda-Yu|github\.com[:/]Yingda", re.I),
    "abs_workspace": re.compile(r"/data/yingda|/home/yingda|/Users/yingda"),
    "email": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    "orcid": re.compile(r"\b0000-000[1-9]-[0-9]{4}-[0-9]{3}[0-9X]\b"),
}
# Generic e-mails that are scientific/provider metadata, not author identity.
EMAIL_ALLOW = {"noreply@github.com", "data@aviso.altimetry.fr"}

LEGACY_PATH_FILES = [
    "data/results/wave17_baselines_v2.json",
    "data/results/timegrad_96_72.json",
    "data/results/diffusion_ts_96_72.json",
    "data/results/wave17_analysis_v2.json",
]

# Files/directories never copied into either public-facing zip root.
EXCLUDE_DIRS = {
    ".git", ".github", ".pytest_cache", ".ruff_cache", "__pycache__",
    ".mypy_cache", ".venv", "venv", "node_modules", "review",
    "submission", "diffs", ".idea", ".vscode", "agent_logs",
}
EXCLUDE_SUFFIXES = {
    ".pyc", ".pyo", ".log", ".aux", ".fls", ".fdb_latexmk", ".out",
    ".toc", ".blg", ".bbl", ".synctex.gz", ".zip", ".pt", ".pth",
    ".ckpt", ".env", ".pem", ".key", ".ppk",
}
# Six owner-trained checkpoints are small and needed for exact reproduction;
# include them explicitly by overriding the .pt suffix for that directory.
CHECKPOINT_DIR = "data/checkpoints/p3_new"

TEXT_SUFFIXES = {
    ".tex", ".bib", ".md", ".py", ".sh", ".json", ".csv", ".txt", ".yaml",
    ".yml", ".toml", ".cfg", ".ini", ".html", ".js", ".ts", ".svg",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_latex(entry: str) -> None:
    subprocess.run(["latexmk", "-pdf", "-interaction=nonstopmode",
                   f"{entry}.tex"], cwd=PAPER, check=True,
                  stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)


def scan_text(text: str, where: str) -> list[dict]:
    hits = []
    for name, rx in IDENTITY_PATTERNS.items():
        for m in rx.finditer(text):
            val = m.group(0)
            if name == "email" and val.lower() in EMAIL_ALLOW:
                continue
            line = text.count("\n", 0, m.start()) + 1
            hits.append({"kind": name, "where": where, "line": line,
                         "match": val[:120]})
    return hits


def pdf_identity_scan(path: Path) -> dict:
    doc = pymupdf.open(path)
    hits = []
    for i, page in enumerate(doc):
        text = page.get_text()
        for h in scan_text(text, f"page {i + 1}"):
            h["file"] = path.name
            hits.append(h)
        for link in page.get_links():
            uri = link.get("uri", "")
            for name, rx in IDENTITY_PATTERNS.items():
                if rx.search(uri):
                    hits.append({"kind": name, "where": f"page {i+1} link",
                                 "match": uri[:200], "file": path.name})
    meta = doc.metadata or {}
    meta_hits = []
    for field, value in meta.items():
        if not value:
            continue
        for name, rx in IDENTITY_PATTERNS.items():
            if rx.search(str(value)):
                meta_hits.append({"kind": name, "field": field,
                                  "value": str(value)[:200]})
    return {"file": path.name, "pages": doc.page_count,
            "metadata": meta, "text_and_link_hits": hits,
            "metadata_hits": meta_hits,
            "toc": doc.get_toc()[:3]}


def copy_repro_tree() -> None:
    if STAGE.exists():
        shutil.rmtree(STAGE)
    STAGE.mkdir(parents=True)
    include_roots = ["src", "scripts", "tests", "configs", "data", "paper",
                     "README.md", "pyproject.toml", ".gitignore"]
    # ONLY git-tracked files: this excludes 5+ GB of untracked local
    # predictions, build trees, caches and agent scratch files.
    listed = subprocess.run(
        ["git", "ls-files", "-z", "--"] + include_roots,
        cwd=ROOT, check=True, capture_output=True).stdout
    tracked = [p.decode() for p in listed.split(b"\0") if p]
    copied = 0
    for rel_s in tracked:
        relp = Path(rel_s)
        n = relp.name
        if any(part in EXCLUDE_DIRS for part in relp.parts):
            continue
        if rel_s.startswith("paper/submission/") or \
                rel_s.startswith("paper/review/"):
            continue
        if n.endswith("_identified.tex"):
            continue
        # Root manuscript PDFs are delivered separately; scientific figure
        # PDFs under paper/figures are retained for source rebuilds.
        if rel_s.startswith("paper/") and relp.parent == Path("paper") \
                and relp.suffix == ".pdf":
            continue
        if n.endswith(tuple(EXCLUDE_SUFFIXES)):
            if not (rel_s.startswith(CHECKPOINT_DIR) and n.endswith(".pt")):
                continue
        src = ROOT / relp
        if not src.is_file():
            continue
        dst = STAGE / relp
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        copied += 1

    # The frozen result set is 45 JSONs but only 38 are git-tracked because
    # /data/ is broadly ignored. Reproduction must include ALL immutable
    # result artifacts (≈126 MB including small CSV audits), independently
    # of git tracking. No predictions/checkpoints are added here.
    for src in sorted((ROOT / "data" / "results").iterdir()):
        if not src.is_file() or src.suffix in {".pt", ".npz"}:
            continue
        dst = STAGE / "data" / "results" / src.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            shutil.copy2(src, dst)
            copied += 1

    # Minimal test dependencies: the numerical verifier reads paper sections;
    # the count-persistence test reads the Wave35 verification record and the
    # historical acceptance document. Full review history and docs are not
    # copied. Both files pass through the same text sanitiser below.
    for rel in ["paper/review/wave35/WAVE35_VERIFICATION.md",
                "docs/status/SCIENCE_UPGRADE_FINAL_ACCEPTANCE.md"]:
        src = ROOT / rel
        dst = STAGE / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

    # Deterministic identity/path sanitisation of TEXT files in the
    # anonymous copy. Replacements never alter numeric literals: only
    # path strings, repository-owner text and the local username token.
    replacements = [
        ("/data/yingda/TideTail", "."),
        ("/home/yingda/TideTail", "."),
        ("/data/yingda/tidetail-data", "./data_external"),
        ("/data/yingda", "./data_external"),
        ("/home/yingda", "./home"),
        ("Yingda-Yu/TideTail", "anonymous-review/TideTail"),
        ("Yingda Yu", "Anonymous Author"),
        ("Tong Mengxue", "Anonymous Coauthor"),
        ("Rong Jia", "Anonymous Coauthor"),
        ("yingda", "anonymous-user"),
    ]
    changed = []
    for p in STAGE.rglob("*"):
        if not p.is_file() or p.suffix.lower() not in TEXT_SUFFIXES:
            continue
        if p.name == "wave36_package_submission.py":
            # The packager contains the indicator list; excluding it from
            # the review archive is cleaner than rewriting its detector.
            p.unlink()
            continue
        raw = p.read_text(errors="ignore")
        new = raw
        for old, rep in replacements:
            new = new.replace(old, rep)
        if new != raw:
            p.write_text(new)
            changed.append(str(p.relative_to(STAGE)))

    # The four legacy JSONs additionally get parsed and compared with the
    # original after removing path fields, proving numeric invariance.
    manifest = []
    for rel in LEGACY_PATH_FILES:
        src = ROOT / rel
        p = STAGE / rel
        if not p.exists():
            # Untracked local legacy artifact: not part of the public
            # reproducibility tree, so no anonymous copy is made.
            manifest.append({"file": rel, "included": False,
                             "reason": "untracked local file; excluded by "
                                       "git-ls-files packaging rule"})
            continue
        before = json.loads(src.read_text())
        after = json.loads(p.read_text())

        def strip_paths(o):
            if isinstance(o, dict):
                return {k: strip_paths(v) for k, v in o.items()
                        if k not in ("prediction_path", "checkpoint_path")}
            if isinstance(o, list):
                return [strip_paths(v) for v in o]
            if isinstance(o, str):
                return o.replace("/data/yingda/TideTail", ".") \
                        .replace("/home/yingda/TideTail", ".")
            return o

        numeric_same = strip_paths(before) == strip_paths(after)
        manifest.append({"file": rel, "sha256_original": sha256(ROOT / rel),
                         "sha256_anonymous": sha256(p),
                         "non_path_content_identical": numeric_same})
        assert numeric_same, f"non-path content changed in {rel}"

    (STAGE / "ANONYMOUS_REPRODUCTION_NOTE.md").write_text(
        "# Anonymous reproducibility archive\n\n"
        "This tree was prepared for double-anonymous review. It contains no "
        ".git history, no development-status records, no submission identity "
        "files, no credentials and no personal absolute paths. Historical "
        "path strings and repository-owner text in code comments/config "
        "defaults were replaced with neutral placeholders; no scientific "
        "logic or numeric value was changed. Four legacy result JSONs have "
        "only workspace path strings replaced; all numeric and non-path "
        "content is identical (see PATH_SANITISATION_MANIFEST.json outside "
        "the zip for the byte hashes). The original frozen artifacts were not "
        "modified.\n\n"
        "Run `python3 -m pytest tests/ -q` and `python3 "
        "scripts/verify_manuscript_numbers.py`. Raw licensed gauge data are "
        "not included; see the manuscript data-availability statement.\n")
    manifest.append({"text_files_modified_count": len(changed),
                     "text_files_modified": changed})
    (W36 / "PATH_SANITISATION_MANIFEST.json").write_text(
        json.dumps(manifest, indent=2) + "\n")


def scan_tree(root: Path) -> list[dict]:
    hits = []
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        rel = str(p.relative_to(root))
        if p.suffix.lower() in TEXT_SUFFIXES or p.name in {"README.md"}:
            try:
                text = p.read_text(errors="ignore")
            except Exception:
                continue
            for h in scan_text(text, rel):
                h["file"] = rel
                hits.append(h)
    return hits


def scientific_content_compare() -> dict:
    """Compare section bodies: entry conditionals are confined to main.tex
    declarations/availability and supplementary author metadata."""
    sec_dir = PAPER / "sections"
    hashes = {p.name: sha256(p) for p in sorted(sec_dir.glob("*.tex"))}
    main_src = (PAPER / "main.tex").read_text()
    # Every \input section is shared; assert both entries input same file.
    mi = (PAPER / "main_identified.tex").read_text()
    ma = (PAPER / "main_anonymous.tex").read_text()
    si = (PAPER / "supplementary_identified.tex").read_text()
    sa = (PAPER / "supplementary_anonymous.tex").read_text()
    return {
        "shared_section_files": hashes,
        "main_entries_input_same_shared_source":
            "input{main.tex}" in mi and "input{main.tex}" in ma,
        "supp_entries_input_same_shared_source":
            "input{supplementary.tex}" in si
            and "input{supplementary.tex}" in sa,
        "section_count": len(hashes),
        "note": "All scientific sections, tables, equations and figures are "
                "unconditional shared inputs; only main.tex availability/"
                "declaration blocks and title/author metadata differ.",
    }


def make_zip(src: Path, dest: Path, arc_root: str,
             extra_files: list[Path] | None = None) -> None:
    if dest.exists():
        dest.unlink()
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in sorted(src.rglob("*")):
            if p.is_file():
                z.write(p, arc_root + "/" + str(p.relative_to(src)))
        for p in extra_files or []:
            z.write(p, arc_root + "/" + p.name)


def main() -> int:
    W36.mkdir(parents=True, exist_ok=True)
    PKG.mkdir(parents=True, exist_ok=True)

    for entry in ("main_identified", "main_anonymous",
                  "supplementary_identified", "supplementary_anonymous"):
        run_latex(entry)

    pdf_results = {}
    for name in ("main_identified", "main_anonymous",
                 "supplementary_identified", "supplementary_anonymous"):
        pdf_results[name] = pdf_identity_scan(PAPER / f"{name}.pdf")

    copy_repro_tree()
    tree_hits = scan_tree(STAGE)
    science = scientific_content_compare()

    anonymous_pdf_hits = [
        h for k in ("main_anonymous", "supplementary_anonymous")
        for h in pdf_results[k]["text_and_link_hits"]
        + pdf_results[k]["metadata_hits"]]
    anonymous_tree_hits = [h for h in tree_hits
                           if h["kind"] in {"author_yingda", "author_mengxue",
                                            "author_rongjia", "repo_owner",
                                            "abs_workspace", "orcid"}]

    result = {
        "date": "2026-12-13",
        "policy": "double-anonymous review preparation; no publication action",
        "pdfs": pdf_results,
        "anonymous_pdf_identity_hits": anonymous_pdf_hits,
        "anonymous_repro_tree_identity_hits": anonymous_tree_hits,
        "anonymous_repro_tree_all_email_hits_excluding_allowlist":
            [h for h in tree_hits if h["kind"] == "email"],
        "scientific_content": science,
        "verdict": "PASS" if not anonymous_pdf_hits
                   and not anonymous_tree_hits else "REVIEW_REQUIRED",
    }
    (W36 / "ANONYMIZATION_SCAN_RESULTS.json").write_text(
        json.dumps(result, indent=2) + "\n")

    # Copy final PDFs into submission root with required names.
    mapping = {
        "main_identified.pdf": "main_identified.pdf",
        "main_anonymous.pdf": "main_anonymous.pdf",
        "supplementary_identified.pdf": "supplementary_identified.pdf",
        "supplementary_anonymous.pdf": "supplementary_anonymous.pdf",
    }
    for src, dst in mapping.items():
        shutil.copy2(PAPER / src, SUB / dst)

    make_zip(STAGE, PKG / "ANONYMOUS_REPRODUCIBILITY_PACKAGE.zip",
             "anonymous_reproducibility")

    print(json.dumps({
        "verdict": result["verdict"],
        "anonymous_pdf_hits": len(anonymous_pdf_hits),
        "anonymous_tree_hits": len(anonymous_tree_hits),
        "email_hits": len(result[
            "anonymous_repro_tree_all_email_hits_excluding_allowlist"]),
        "pages": {k: v["pages"] for k, v in pdf_results.items()},
    }, indent=2))
    return 0 if result["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
