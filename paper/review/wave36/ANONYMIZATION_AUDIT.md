# ANONYMIZATION_AUDIT.md — Wave 3.6

Date: 2026-12-13 · Method: source scan + PDF text/link/metadata extraction +
ZIP member scan + actual page rendering inspection. Machine-readable raw
results: `ANONYMIZATION_SCAN_RESULTS.json`.

## 1. Build architecture

- `main.tex` and `supplementary.tex` remain the **single scientific sources**.
- Four thin entry files set `\tidetailreviewmode`:
  `main_identified.tex`, `main_anonymous.tex`,
  `supplementary_identified.tex`, `supplementary_anonymous.tex`.
- `\ifanonymousreview` changes only: author line, PDF author metadata,
  data/code availability wording, and funding/CRediT/ORCID declaration block.
  The non-identifying AI-use disclosure remains in both versions, consistent
  with IOP's current AI policy. All ten scientific `sections/*.tex` files,
  equations, tables, figures and references are unconditional shared input.

## 2. PDF scan results

| PDF | Pages | Text/link identity hits | Metadata hits |
|---|---:|---:|---:|
| `main_anonymous.pdf` | 34 | **0** | **0** |
| `supplementary_anonymous.pdf` | 23 | **0** | **0** |
| `main_identified.pdf` | 34 | expected author identity present | identified |
| `supplementary_identified.pdf` | 23 | expected author identity present | identified |

Indicators searched: all three recorded author names, `Yingda`, `Mengxue`,
`Rong Jia`, `Yingda-Yu`, personal `/data/yingda` and `/home/yingda` paths,
e-mail addresses (with provider/no-reply allowlist), ORCID patterns.

PDF metadata verified directly:

- anonymous main author = `Anonymous review manuscript`;
- anonymous SI author = `Anonymous review manuscript`;
- titles contain only the paper title;
- no identifying subject/keywords; bookmarks are section headings only;
- 176 main / 34 SI links were inspected for identifying URIs; scientific
  DOI/internal links remain. No personal repository URL remains.

All **55 scientific figure PDFs** and their SVG/PNG metadata were also
scanned: no author/repository/path text or metadata hit.

## 3. Scientific-content equivalence

- Main: extracted text from **Abstract through immediately before Data
  availability**, whitespace-normalised: **exact string equality** between
  identified and anonymous (75,841 characters).
- SI: full extracted text differs at **only one opcode**, the first-page
  author line (`Yingda Yu / Tong Mengxue / Rong Jia` ↔ `Anonymous review
  manuscript`). Repository-state wording is shared.
- Source: all section file hashes identical by construction
  (`SCIENTIFIC_CONTENT_COMPARE.json`).

Therefore anonymisation changed **no scientific content, number, formula,
table or figure**.

## 4. Reproducibility archive scan

`ANONYMOUS_REPRODUCIBILITY_PACKAGE.zip` and its unpacked staging tree:

- **0** author/repository-owner/absolute-path/ORCID hits;
- **0** e-mail hits after the provider allowlist;
- no `.git`, `.github`, `paper/submission`, `paper/review` history, title
  page, declarations, cover letter, identified entry points or identified
  root PDFs;
- no credentials, `.env`, SSH/API keys or private config;
- ZIP member names contain no author names;
- only one review-history path remains by necessity:
  `paper/review/wave35/WAVE35_VERIFICATION.md`, required by an existing
  count-persistence test; it contains no author identity. (The ZIP path
  itself is not an identity leak; a future test refactor could remove the
  `review/` directory name.)

Text sanitisation touched 41 files (legacy absolute paths/local username in
comments and config defaults). Two tracked legacy JSONs had path strings
replaced and were proven numerically unchanged; two untracked local legacy
JSONs were excluded from the package. The original frozen artifacts were not
modified (45/45 SHA-256 unchanged).

## 5. Visual page inspection

- Anonymous main first page: title + “Anonymous review manuscript”, no
  affiliation/email/footnote; abstract and body layout intact.
- Anonymous main declaration pages: no funding identifiers, grant numbers,
  named CRediT table or ORCID; AI disclosure present without identity.
- Anonymous SI first page and TOC: anonymous author line; no repository
  owner; figure numbering S1–S11 intact.
- All pages were rendered by the packaging pipeline for text extraction;
  representative first/declaration/SI pages were visually inspected at
  100–150 dpi, and the complete final figure set had passed the Wave 3.5
  rendered visual audit with only text additions since.

## 6. Residual identifiability that scanning cannot remove

1. **Published self-citations** remain in third-person scientific form; the
   reference list itself contains author names of cited works, as required.
   IOP does not require deleting all self-citations; whether a particular
   citation uniquely identifies the team is an editorial judgement.
2. The public project may already be findable from the paper title or prior
   preprint. No search-engine/title reverse lookup can prove anonymity in
   that sense. Owner should disclose any preprint to the editor.
3. Raw-data provider station IDs and region names are scientifically
   necessary and are not personal identifiers.
4. Git commit SHAs in historical artifact fields are random content
   identifiers, but the archive has no `.git` history with which to resolve
   them. If a reader independently finds the public repository by SHA,
   anonymity could be broken; removing those fields would alter provenance
   and was not done. Editor guidance may be requested.

**Anonymisation verdict: PASS for the supplied files under the stated
indicator set; residual external findability and preprint disclosure are
Owner/editor matters, not file leaks.**

## 7. Post-audit correction: nested verification bundle

The first generated `MLST_SUPPLEMENTARY_BUNDLE.zip` copied the identified
`main.tex` conditional source, exposing author/repository tokens even though
the compiled anonymous PDF was clean. This was caught by scanning **all text
inside nested ZIPs**, not just member names. The bundler now sanitises every
copied `.tex/.py/.json/.md`; the rebuilt bundle has **0 identity hits**, its
unpacked verifier still passes **173/173**, and both outer anonymous ZIPs pass
the nested content scan. No scientific wording pin was weakened.
