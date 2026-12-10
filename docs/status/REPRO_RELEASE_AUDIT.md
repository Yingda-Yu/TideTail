# MLST Submission — Data and Code Availability Audit (P1)

Date: 2026-12-06. Baseline commit: `23da694` (branch
`trae/global-data-generative-research-20261031`, PR #23 OPEN + DRAFT).
Scope: public-release candidate audit for credentials, private data and
restricted material; data-access table; Zenodo/DOI workflow (prepared,
NOT published — owner approval required).

## 1. Credentials and secrets audit — PASS

- Full `git log -p --all` scan for API keys, tokens, passwords, private
  key blocks, cloud key patterns (AKIA…, ghp_…, sk-…): **no secret values
  found**. All matches are documentation *mentions* (e.g. "~/.cdsapirc —
  NEVER prints token", "CDS credentials missing") describing that
  credentials live outside the repository.
- Worktree scan (scripts/config/notebooks): no hardcoded credentials.
- No `.env`, `.cdsapirc`, or key files are tracked in git.
- ERA5/CDS access requires a user-supplied `~/.cdsapirc` (owner-side
  credential), by design.

## 2. Private-data disclosure (minor, flagged for owner decision)

- 57 tracked files (historical audit reports and CI logs under
  `docs/audits/`, `data/logs/`, some `docs/status/`) contain local
  absolute paths (`/data/yingda/...`, `/home/yingda/...`). These disclose
  the machine username only; no credentials, no raw observations. Options:
  leave as-is (historical provenance evidence) or scrub in the release
  snapshot. **OWNER DECISION** — not required for correctness.

## 3. Repository contents vs "no raw data / no third-party checkpoints"

- Tracked size: 450 files, ~103 MB. No raw gauge observations, no ERA5/GEBCO
  downloads, no third-party model checkpoints.
- `data/results/` and `data/predictions/`: derived result statistics and
  frozen model prediction arrays (owner-generated) — redistributable.
- `data/checkpoints/p3_new/*.pt` (6 files, 132 KB each): **owner-trained**
  Flow Matching generator checkpoints (Study E seeds 2/3/5, Charleston and
  Thames), committed deliberately for exact Study E reproduction. These are
  NOT third-party checkpoints; no external licence constrains them. The
  manuscript sentence "checkpoints are never committed" must be corrected to
  reflect this (done in this patch).
- `data/logs/`: CI run logs (paths disclosure noted above).

## 4. Data-access table

| Source | Role in paper | Licence / terms | Redistributable here? | Reproduction alternative |
|---|---|---|---|---|
| Regional gauge water-level records (prime-formal-2015-2024 archive, 5 admitted regions) | Primary observations; residual target | Provider licensing terms; owner-held authorised copy | **NO** — not redistributable | Obtain directly from original providers under their licences; all derived artifacts (window mappings, event census, unit tables) are in-repo |
| Hong Kong gauge records (`pearl_river_hong_kong`) | Excluded from programme | Licence confirmation pending | **NO** (excluded) | Not needed for any reported result |
| FES2022 tidal solution | Deterministic tide component; uncalibrated grid-to-gauge transfer | AVISO licence (free for research with registration) | **NO** (obtain from AVISO) | Tide predictions reproducible from FES2022 once obtained; `tide_level_m` semantics documented in-repo |
| ERA5 reanalysis (supplementary physics studies only) | Meteorological conditioning / physics-prior arms | Copernicus CDS licence (free, registration + `~/.cdsapirc`) | **NO** (obtain from CDS) | CDS request specs recorded in supplementary §S1 |
| Owner-trained generator checkpoints (`data/checkpoints/p3_new/`, 6 files) | Exact Study E reproduction | Owner-generated; no third-party IP | **YES** (committed) | — |
| Derived result artifacts (`data/results/` JSON/CSV), frozen predictions (`data/predictions/`), event census & window/unit mappings | All numbers in the paper | Owner-generated | **YES** (committed, SHA256-referenced) | — |
| Natural Earth 1:10m Admin 0 Countries (`data/geo/ne_10m_admin_0_countries/`, v5.1.1, source passport committed) | Coastline context in the study-region figure (Fig. 2) | Public domain (Natural Earth Terms of Use; passport JSON in the same directory) | **YES** (committed with provenance passport) | — |
| Source code, tests, experiment configs, figure scripts | Reproduction pipeline | Owner-generated | **YES** (committed) | `python3 -m pytest tests/`; supplementary §S8 commands |

## 5. Zenodo / DOI workflow (PREPARED — DO NOT PUBLISH without owner approval)

1. Owner creates/logs into Zenodo account (or via GitHub–Zenodo link on
   `Yingda-Yu/TideTail`).
2. Reserve DOI (Zenodo "Reserve DOI" produces a DOI in draft concept page).
3. Snapshot contents (recommended): create a git tag (e.g. `mlst-submission-v1`)
   at the submission commit; the GitHub–Zenodo integration will archive the
   tagged release automatically, or upload `git archive --format=zip -o
   tidetail-mlst-submission.zip <tag>` manually.
4. Recommended metadata: title = manuscript title; creators = author list
   (OWNER CONFIRMATION REQUIRED — see OWNER_SUBMISSION_CHECKLIST.md);
   license = CC-BY-4.0 for metadata/docs, code under repository licence
   (OWNER CONFIRMATION REQUIRED); description = abstract; related identifiers
   = GitHub repo + journal DOI (upon acceptance).
5. Access rights: **open** — repository contains no restricted material
   (verified above); raw licensed datasets are NOT included, so no
   restricted-access tier is needed.
6. Publish only after: (a) owner approves author metadata; (b) paper is
   accepted or owner elects to DOI the preprint version.

## 6. Verdict

- Credentials/secrets: **CLEAN**.
- Restricted material in repo: **NONE** (raw datasets absent; checkpoints
  are owner-trained).
- Public release candidate: **READY** (repo already public at
  github.com/Yingda-Yu/TideTail). Local-path scrubbing and Zenodo deposit
  are owner decisions.
