# BASELINE_VERIFICATION.md — Wave 3.4 P0

Date: 2026-12-09 · Auditor: independent review round (read-only)

| Item | Verified state |
|---|---|
| Git HEAD (local) | `d1948f1` — "Wave 3.3 follow-up: post-ChatGPT re-render fixes (Fig 1/7) + restored scoped fidelity claim" |
| Git HEAD (origin/trae/global-data-generative-research-20261031) | `d1948f1` — local and remote in sync after `git fetch`; nothing to pull |
| Working tree | clean (no unstaged/untracked changes) |
| PR #23 | OPEN + DRAFT on Yingda-Yu/TideTail; branch `trae/global-data-generative-research-20261031`; not merged to main |
| Baseline lineage | `18c8185` (MLST package) → `ab988f0` (Wave 3.3 redesign + rewrite) → `6142bfc` (BEFORE/AFTER sheets) → `7e1f43f`/`9aa498e` (ChatGPT editorial commits) → `d1948f1` (re-render fixes + restored scoped claim) |
| `paper/main.pdf` | present, rebuilt at HEAD (32 pages), newer than all `paper/sections/*.tex` and `paper/main.tex` mtimes |
| `paper/supplementary.pdf` | present, rebuilt at HEAD (20 pages), consistent with `paper/supplementary.tex` |
| `paper/FIGURE_REGISTRY.md` | current; maps 7 main figures (caption numbers 1–7) and SI Fig. S1–S9 to generation scripts and immutable artifacts |
| `paper/review/FIGURE_VISUAL_AUDIT.md` | current; Parts 1–4 pre-redesign audit, Part 5 post-`ab988f0` verification, Part 6 post-`9aa498e` re-render audit |
| Contact sheets | `FIGURE_CONTACT_SHEET_BEFORE.{pdf,png}` (14 legacy figures), `FIGURE_CONTACT_SHEET_AFTER.{png,pdf}` (16 redesigned figures), `BEFORE_AFTER_COMPARISON.{png,pdf}` (7 pairs) — regenerated from the renders at `d1948f1` |
| Verification records carried forward | 427/427 tests PASS, 116/116 manuscript-number assertions PASS, ruff clean (re-run gate at `d1948f1`) |

## Read-only review baseline established

Wave 3.4 reviews operate against **exactly this tree**: manuscript text in
`paper/sections/*.tex` + `paper/main.tex` + `paper/supplementary.tex`,
figures in `paper/figures/W33_*`, immutable artifacts in
`data/results/*.json` (+ `data/predictions/`, `data/geo/`), figure scripts
in `scripts/`, and the verification tooling
(`scripts/verify_manuscript_numbers.py`, `tests/`).

Reviewers must not modify manuscript text, figure scripts, or artifacts.
Reviewer deliverables go only to `paper/review/wave34/`.
