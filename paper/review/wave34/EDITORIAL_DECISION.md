# EDITORIAL_DECISION.md — Wave 3.4 P4 (simulated editorial decision)

Date: 2026-12-09 · Manuscript at `d1948f1` · Journal: MLST
**This is an internal simulated peer review. It is NOT a journal decision.**

## Decision: **MAJOR REVISION**

Accept is prohibited under the owner's rule because at least one CRITICAL
issue exists. No reviewer recommended REJECT; all five found the core
numbers reproducible from the frozen artifacts and the scientific
integrity mechanisms (withdrawals, NaN-checkpoint retention, retrospective
disclosures) survived adversarial attack.

## Per-reviewer verdicts

| Reviewer | Verdict | CRITICAL | MAJOR | MINOR | OPTIONAL | Headline finding |
|---|---|---|---|---|---|---|
| EIC (journal fit) | MAJOR REVISION | 1 | 3 | 6 | 3 | Double-blind anonymization conflict; abstract over limit; missing acknowledgements; E2 event-level fidelity sentence conflicts with artifact |
| R1 (statistics) | MINOR REVISION (statistically sound) | 0 | 5 | 7 | 5 | 168 h clustering degenerates to unit-level inference; 336 h only 8/20 survive; Thames exact-test resolution floor; 23/23 spot-checks reproduced |
| R2 (ocean science) | MAJOR REVISION | 0 | 5 | 7 | 3 | Tide-model-error leakage into target under-disclosed; node–gauge distance spans 2 orders of magnitude; Table 2 provenance contradiction; rival variance-ordering hypothesis omitted |
| R3 (novelty) | PARTIALLY NOVEL core | 0 | 1 (priority risk) | 10 (missing citations) | — | Core differentiator = event-resolved, physically-structured, region-paired evaluation layer; 0 fabricated citations found; 10 verifiable missing citations incl. one priority-risk arXiv |
| R4 (adversarial) | MAJOR REVISION (no REJECT-grade attack) | 0 | 3 | — | — | Unreported dose–response dimension in the frozen fidelity–utility artifact; pre-specification is a same-day internal freeze; weak-metric confound; validation-selection skill is REAL (2.07 mm vs 9.10 mm random) |

Consolidated unique counts after de-duplication across reviewers:
**CRITICAL 1 · MAJOR 11 · MINOR 17 · OPTIONAL 10** (per-claim severity in
`CLAIM_EVIDENCE_MATRIX.md`; full lists in the five reviewer files).

## Consolidated decision list

### CRITICAL (must fix before any submission)

- **D1 (EIC)** Anonymization conflict: real author names
  (`main.tex:21`, `supplementary.tex:16`) and the public repo URL
  (`main.tex:82,105`) violate MLST double-anonymized review **if the
  double-blind option is chosen** (MLST currently lets authors pick
  single- or double-anonymous). Fix = owner decision on review mode +
  strip/anonymize accordingly (anonymous repository snapshot for review).

### MAJOR

- **D2 (EIC, confirmed against artifact)** Abstract/§6 sentence
  "event-level fidelity remains inconclusive" overstates: frozen artifact
  shows 4/10 REJECTED per FM family at event level. Correct the claim;
  add an E2 pin to the verification suite.
- **D3 (EIC)** Abstract is 307–311 words by journal-style counting —
  exceeds the 300 limit. Trim to ≤300.
- **D4 (EIC)** Missing Acknowledgements (funding "must", competing
  interests) — owner inputs; links to
  `docs/status/OWNER_SUBMISSION_CHECKLIST.md` placeholders.
- **D5 (R1)** Clustering-degeneracy framing: 12/20 headline rests on
  unit-level inference; 336 h grouping (only true merging) yields 8/20;
  Thames exact-test resolution ≈ 0.0078 > 0.0025 threshold. Reframe
  abstract/§5 emphasis, elevate the SI disclosure.
- **D6 (R2)** Target-semantics disclosure: FES2022 tide-model error leaks
  into the residual (artifact secondary caveat not in main text);
  node–gauge distance heterogeneity (up to ~450 km in the Gulf);
  **Table 2 provenance contradiction** (train_rows = 70,137 = 80 % of the
  retired 8:1:1 split, conflicting with the "2015–2020" label; producing
  script uncommitted).
- **D7 (R2)** Rival hypothesis omitted: effect sign orders perfectly with
  de-meaned target variance across regions (SEA 0.096 m all-improve →
  Thames 0.549 m all-harm). Address in §9 as alternative explanation or
  covariate (existing artifacts suffice).
- **D8 (R4)** Report the already-frozen dose–response dimension
  (ratios 0.1/0.25/0.5, monotone in both directions) in §7/SI — no new
  experiments; materially strengthens the utility analysis.
- **D9 (R4)** Pre-specification provenance: disclose the same-day internal
  freeze and the earlier exploratory Gulf TCN signal; soften "pre-
  specified" to "protocol-frozen" where appropriate.
- **D10 (R4/R1)** Fidelity–utility design limits (legacy metric family,
  truncated fidelity range, single-family dominance): keep scoping
  language, add explicit limitation paragraph.
- **D11 (R3)** Priority-risk citation (arXiv:2605.06032 — augmentation
  harmful in 67 % of generic forecast settings, architecture-conditional
  heterogeneity) + 10 missing verifiable citations: add and reposition
  §2 novelty claims.
- **D12 (P2 visual)** Fig 4(b) 4.6 pt cell values below reviewer
  readability; bump to ≥5.5 pt effective (plus MINOR font bumps in
  Fig 2/Fig 7(sel)/S6/S8).

### MINOR (17) — see reviewer files; representative items

Fig 3(forest) region-label collisions; Fig 2 coordinate-note font;
SI S6/S8 fonts; Fig 3 caption mm-formula relocation; skew-surge phase
limitation acknowledgment; SE Australia "gauge anchor" is actually a
FES2022 node — verify or relabel; R1's CI-generation documentation;
EIC's reference-style consistency points; R3's remaining citation
additions.

### OPTIONAL (10) — see reviewer files.

## Are supplementary experiments needed?

**No new training, no new data acquisition.** Every MAJOR above is
resolvable from already-frozen artifacts and text revision:
dose–response (D8) and variance-ordering (D7) are pure re-analyses of
committed JSONs; the E2 correction (D2) re-reads the frozen fidelity
artifact. The only Owner-blocking items are decisions, not experiments:
review-mode choice (D1), funding/competing-interests text (D4), and
approval of the claim corrections (D2, C7 in the claim matrix).

## Register of claim-status changes vs Wave 3.3 acceptance

- C2 SUPPORTED → **PARTIALLY SUPPORTED** (framing).
- C7 SUPPORTED → **PARTIALLY SUPPORTED** (event-level sentence).
- C8 SUPPORTED → **PARTIALLY SUPPORTED** (design limits + dose–response).
- All other claims (C1, C3–C6, C9–C14) remain SUPPORTED after spot-checks.
