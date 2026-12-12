# Anonymous Reproducibility Manifest — Wave 3.6

## Archive

- **File:** `ANONYMOUS_REPRODUCIBILITY_PACKAGE.zip`
- **Size:** 108 MB (385 files before the final exclusion of the review-count
  record; see final build log for exact count/hash in `PACKAGE_SHA256.txt`).
- **Purpose:** complete offline reproduction and numerical verification for
  editors/reviewers who can accept a large review archive. It is **not** the
  recommended single IOP supplementary upload because IOP limits each
  supplementary/data file to 50 MB and the combined article+SI/data total to
  150 MB (verified 2026-12-13; `JOURNAL_POLICY_VERIFICATION.md` §8).
- **Review-friendly alternative:** `MLST_SUPPLEMENTARY_BUNDLE.zip` contains
  the anonymous SI PDF, figure PDFs and the small (<10 MB) frozen result
  tables needed by the verifier, without the 85 MB local prediction arrays
  or checkpoint binaries. See its own manifest.

## Included

- `src/tidetail/`, `scripts/`, `tests/`, `configs/` — code and test suite.
- All **45 frozen result JSONs** plus small result CSVs/manifests under
  `data/results/`, `data/manifests/`.
- Git-tracked prediction arrays under `data/predictions/` (~85 MB) and the
  six small owner-trained seed checkpoints under `data/checkpoints/p3_new/`
  (~0.8 MB), where tracked and needed for exact chain verification.
- `paper/sections/`, shared `main.tex`/`supplementary.tex`, **anonymous
  entry points only**, `paper/references.bib`, and scientific figures.
- Minimal Wave 3.5 verification record and historical acceptance note
  required by the count-persistence test.

## Excluded

- `.git/`, `.github/`, all development history and commit metadata.
- `docs/status/` except the single historical count file required by tests;
  `paper/review/` except the single Wave 3.5 count record; all Wave 3.4/3.5
  reviewer reports, response letters and owner checklists.
- `paper/submission/` entirely — no title page, declarations, cover letter,
  policy report, ZIP files or identified PDFs.
- `*_identified.tex`, identified manuscript PDFs, local LaTeX build trees,
  caches, agent logs and scratch files.
- Credentials, `.env*`, SSH/API keys, private configuration.
- Untracked local prediction arrays outside the Git-tracked set (~5 GB
  remained outside the package); raw licensed gauge data, FES2022 and ERA5.
- The Wave 3.6 packager itself, because its indicator list necessarily
  contains the identity strings used for scanning.

## Path/identity sanitisation

- Historical `/data/yingda/TideTail` and `/home/yingda/TideTail` strings in
  code comments/defaults were replaced with neutral `./data_external` or
  relative `.` placeholders; repository-owner and author-name tokens were
  replaced with neutral text.
- Four legacy JSONs were checked for absolute workspace fields. Two tracked
  files (`timegrad_96_72.json`, `diffusion_ts_96_72.json`) were sanitised and
  proven numerically unchanged; two additional untracked local files were
  not part of the packaging set. See `PATH_SANITISATION_MANIFEST.json`.
- No numerical literal, statistical result, experimental configuration or
  scientific section was changed by sanitisation.

## Executed inside the unpacked anonymous tree

```
python3 scripts/verify_manuscript_numbers.py   # 173/173 PASS
python3 -m pytest tests/ -q                    # 430 passed in 67.50 s
```

The same tree also rebuilt the numerical report tables used by the paper.
No network, raw dataset, GPU or model training was used.

## Residual access issue (OWNER + EDITOR)

IOP's current data policy asks for a DOI/pre-registered DOI/hyperlink or
persistent identifier at submission and a reviewer access URL if a
pre-registered DOI is used. It does **not** explicitly state whether an
anonymous repository is accepted for double-anonymous review. This ZIP is a
self-contained fallback, not proof of policy compliance for the repository
identifier field. Owner must ask the editor / consult the submission form;
no public repository, anonymous hosting or DOI was created by this wave.
