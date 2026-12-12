# REVISION_TRACKER.md — Wave 3.5

Baseline `2e43071` · review corpus `paper/review/wave34/` (11 files) ·
consolidated Wave 3.4 counts: **CRITICAL 1 / MAJOR 11 / MINOR 17 /
OPTIONAL 10 = 38**, plus one cross-cutting count-convention item = **39
tracked entries** per the Owner's mandate. Every entry below records the
original finding, the action taken and verifiable evidence. "Disagree"
outcomes are allowed but none was needed to close a substantive issue;
three items were **resolved differently from the reviewer's proposed
wording** because the frozen artifact contains two distinct fields (see
W35-02). No review record was deleted.

Status vocabulary: CLOSED (change made + verified) · CLOSED-BY-EVIDENCE
(no manuscript change needed once the artifact semantics were correctly
stated) · OWNER-PENDING (scientific text complete; requires an owner
decision/input) · FUTURE-WORK (documented, explicitly out of scope for a
no-new-training wave) · ACCEPTED-RISK (residual limitation disclosed, not
removable with frozen data).

## A. CRITICAL / EIC and editorial (D1–D4, abstract, length)

| ID | Reviewer / severity | Original finding | Required action | Actual modification | Verification | Status |
|---|---|---|---|---|---|---|
| W35-01 (D1) | EIC **CRITICAL** | Review mode undeclared; names + identifying repo URL conflict only under double-anonymous; MLST allows author choice | Owner decision; do not invent | Owner's Wave 3.5 decision: retain single-anonymous form for now; explicit review-mode comment and pre-submission owner switch list added at `main.tex` Acknowledgements; supplementary author line unchanged deliberately | `main.tex` review-mode comment; OWNER-PENDING item below; no anonymous snapshot fabricated | **OWNER-PENDING** (not a scientific blocker; submission blocker if double-blind elected) |
| W35-02 (D2/M3/C7) | EIC **MAJOR** | E2 text "all INCONCLUSIVE_SMALL_N" vs artifact 4/10 REJECTED per FM family | Recompute full classification; fix abstract/§5/§9/conclusion/SI; add pin + tests | Recomputed BOTH fields: `status` (historical gate) = **4 REJECTED/6 INCONCLUSIVE** per family, rejected NY×2 + SEA×2; `inference` = **10/10 INCONCLUSIVE_SMALL_N**, n_events 2–3. Rewrote §5, §9.2, abstract, conclusion to report both layers: no acceptance, 4 historical rejections, no distributional power. Did **not** replace with a blanket "4/10 rejected" as that would erase the declared small-n rule | `E2_RECLASSIFICATION.json`; verifier FM-gate +8 checks (status, inference, n range, rejected cells); `tests/test_manuscript_consistency.py` runs extended family; M-pin dual-layer wording | **CLOSED** |
| W35-03 (D3) | EIC **MAJOR** | Abstract 307–311 words > 300; internal "285" not reproducible | Trim ≤300 with margin while keeping quantitative claims | Rewrote abstract to **287 words** under the same stripped-LaTeX counter used for verification; includes 12/20, 8/20, 0.0078, E2 4/10, 60-association design, 2.07/9.10/3.63 mm, 9/10, 17 mm, 8/10 dose | New abstract-count assertion in `manuscript_text` family (fails >300); run shows 287 | **CLOSED** |
| W35-04 (D4) | EIC **MAJOR** | No Acknowledgements with mandatory funding + COI; CRediT/ORCID absent | Add skeleton; never invent | Added Acknowledgements section with explicit OWNER CONFIRMATION REQUIRED blocks for funding, competing interests, CRediT and ORCID | `main.tex` before bibliography; markers survive compile; listed in final owner items | **OWNER-PENDING** (does not block other revision) |
| W35-05 (m2) | EIC **MINOR** | Word count 8,187 not reproducible; EIC measured 7,308 prose / 8,766 incl. abstract+captions / ≈9,951 all | Declare convention, trim/justify | Compressed main text during revision; final counts recorded in `WAVE35_VERIFICATION.md` under three conventions (prose excluding floats/tables; incl. abstract; full rendered text). Detailed material moved to SI S8/S9, not deleted from the scientific record | `WAVE35_VERIFICATION.md` word-count table; PDF 33 pp; no content lost (relocated) | **CLOSED** (length norm "normally ≤8,500"; if the strictest all-inclusive count remains above, justification = full reporting + 7 embedded figures, stated in verification) |
| W35-06 (m1/R1#6) | EIC+R1 **MINOR** | "within 2.4 mm in 9/10" false: SEA ds99 = 2.4254 mm; verifier used looser ≤2.5 | Correct bound; tighten check | Text now: 9/10 ≤2.5 mm, **8/10 ≤2.4 mm**, max non-failure 2.425 mm; verifier recomputes all three exactly | W35 selection checks; `SELECTION_AUDIT_RESULTS.json` | **CLOSED** |
| W35-07 (m3a) | EIC **MINOR** | "six weak and directionally mixed" conflates within-association sign consistency and across-association direction | Align to artifact verdict | §7 now: six SIGN_CONSISTENT_DESCRIPTIVE, all \|ρ\|≤0.18, pre-onset/at-peak; "consistent" = five regional signs agree, six differ in direction from each other | Text + existing C-family 27/27/6 pins | **CLOSED** |
| W35-08 (m3b) | EIC **MINOR** | Related work said "180 independent event units" | Correct independence terminology | Now "180 region-specific event units (not 180 globally independent storms)" in §2.4; sweep across sections | Text; no remaining "180 independent" phrase | **CLOSED** |
| W35-09 (m4) | EIC **MINOR** | No versioned DOI archive | Mint before acceptance; owner decision | Left as owner/release action; Data availability still states no DOI at submission. Wave 3.5 baseline SHA + artifact SHA256 list provide reproducibility in the interim | `FROZEN_ARTIFACT_SHA256.baseline.txt`; final owner list | **OWNER-PENDING** (acceptance-stage, not pre-review blocker) |
| W35-10 (m5/m6) | EIC **MINOR** | ORCID recommended; CRediT encouraged | Collect from authors | Explicit owner placeholders (same as W35-04) | `main.tex` | **OWNER-PENDING** |
| W35-11 (O1/O3) | EIC **OPTIONAL** | Consider Benchmarks article type; file order 6 before 5 | Deliberate submission choice; optional reorder | Article type recorded for owner submission checklist; file-order cosmetic not changed to avoid churn (labels correct) | This entry | **ACCEPTED-RISK** |
| W35-12 (O2) | EIC **OPTIONAL** | Add transferability argument beyond coastal domain | One paragraph | Contribution framing in §1 and §10 now says evaluation/integration is transferable in method but evidence is five regions; no domain-generality claim. Full non-coastal mechanism paragraph deemed unnecessary after narrowing title-adjacent claims | §1 contributions; §10 | **CLOSED** |

## B. R1 statistical methodology

| ID | Reviewer / severity | Original finding | Required action | Actual modification | Verification | Status |
|---|---|---|---|---|---|---|
| W35-13 (D5/R1#1) | R1 **MAJOR** | 168 h clustering nearly vacuous; headline unit-level | Reframe abstract/§5(now §6), elevate sensitivity | Abstract + §6 scope: 168 h n_groups=n_units in four regions, Thames 32→30; 12/20 effectively unit-level | W35 cluster checks; `STATISTICAL_CORRECTIONS_RESULTS.json` | **CLOSED** |
| W35-14 (D5/R1#1) | R1 **MAJOR** | 336 h only 8/20; Thames p=0.0156–0.0469 hidden in SI | Report 8/20 in abstract/§6/conclusion | Added to abstract, §6 Scope, §9 limitations, §10; survivors identified (4 Gulf TCN + 4 SEA) | W35 checks; p05 artifact | **CLOSED** |
| W35-15 (R1#1) | R1 **MAJOR** | Thames exact resolution 1/128=0.0078 > 0.0025; significance impossible at 7 groups | State structural impossibility | Stated in abstract, §6, SI S7/S8: `1/2^7=0.0078`; no threshold shopping | Verifier arithmetic check | **CLOSED** |
| W35-16 (R1#2) | R1 **MAJOR** | Severity Holm counts wrong ("3 SEA / 5 CHS") vs stored or recomputed | Recompute from p source; fix counts | Recomputed Holm over all 20 cells from `perm_p_peak`: exact match to stored `p_holm` (max diff 0); **8 survivors = 2 SEA GRU + 6 CHS/Thames (both CHS GRU + all 4 Thames)**. Corrected §6, Fig S10 caption, conclusion-level wording | W35 Holm check; `STATISTICAL_CORRECTIONS_RESULTS.json`; auto table | **CLOSED** |
| W35-17 (R1#3) | R1 **MAJOR** | "substantial US storm overlap" unsupported: metric is 48 h calendar adjacency; largest pairs include Thames | Reword; no storm-identity claim | §6: full interpretation that NY–Thames 148 is largest vs US–US 60–94; metric bounds neither shared storms nor US overlap; heterogeneity null anti-conservative | W35 overlap extraction; p05 counts | **CLOSED** |
| W35-18 (R1#4) | R1 **MAJOR** | No power analysis at α=0.0025; rank-association power unstated | Add MDE/absence-of-evidence statement | Approx MDE80 from CI widths per region (0.86–6.56 mm normal approx) tabulated SI S9; rank MDE \|ρ\|≈0.61 nominal / 0.91 over 60; main text states low power | `SI_TABLES.tex` auto table `tab:si-mde`; JSON | **CLOSED** (approximation explicitly labelled, not exact sign-flip power) |
| W35-19 (R1#5) | R1 **MAJOR** | Matched-matrix pseudo-replication; "n=24" overstates independent fidelity inputs | State distinct vectors and effective sample | §5/§7/abstract: 2 distinct fidelity vectors per 24 pairs (one per generator seed); verifier checks all five regions | W35 C-family +5 checks; `fidelity_repetition_audit` | **CLOSED** |
| W35-20 (R1#7) | R1 **MINOR** | Fig 7c "storm-group CI" at 48 h merges nothing; Methods overstates | Relabel captions/methods | Fig 7(b) caption and §8 now: 48 h merges no units, thick interval numerically the unit bootstrap; same for 168 h | M-pin "merges no units" retained; visual audit | **CLOSED** |
| W35-21 (R1#8) | R1 **MINOR** | MC p floor 1e-4; Table 3 p=0.0001 resolution-limited | Footnote or report 1e6 values | Methods: explicit floor + pointer to 1e6 re-audit SI S7 | Text | **CLOSED** |
| W35-22 (R1#9) | R1 **MINOR** | Variance ratios from 1–2 df, especially 107× | Caveat/soften | §8 now qualitative, 1–2 df, no intervals; removed "not re-tuned away" rhetoric | Text | **CLOSED** |
| W35-23 (R1#10) | R1 **MINOR** | Oracle winner's curse; no random null; "stronger statement" overreach | Add references/null; soften | New selection audit: 2.07 vs 9.10 random expected / 9.61 S0 / 3.63 FM; 200k draws P(mean≤)=0.140, P(≥9 within 2.5)=0.047; oracle in-sample optimistic; "informative but fallible"; Gulf seed-spread and CP interval added | `SELECTION_AUDIT_RESULTS.json`; W35 checks; Fig 6c diamonds | **CLOSED** |
| W35-24 (R1#11) | R1 **MINOR** | Fig 4a title "168 h event grouping" conflates POT declustering with storm grouping | Relabel | **Final after second-round m1:** title now exactly "20 protocol-frozen contrasts (unit-level analysis)"; caption distinguishes the POT gap from storm-group sensitivity. An intermediate pass had left the old title, which the independent re-review caught | Figure script + current PDF; REREVIEW m1 | **CLOSED** |
| W35-25 (R1#12) | R1 **MINOR** | Percentile bootstrap at n=20/13/8 may undercover | Disclose | Limitations: may undercover at n≤20; cluster-aware alternatives already implemented but not used as primary | §9 limitations | **CLOSED** |
| W35-26 (R1#13–17) | R1 **OPTIONAL** | Holm more powerful; print per-region ρ; year-boundary thresholds; ACF validation of 168 h; HURDAT storm matching | Consider | Partially done: per-region full dose/ρ tables in SI; Holm severity now exact; remaining (hierarchical tests, pooled threshold, ACF/storm-identity matching) documented as future work, no new data allowed | This entry; WAVE35_ROADMAP residual register | **FUTURE-WORK** |

## C. R2 ocean science and provenance

| ID | Reviewer / severity | Original finding | Required action | Actual modification | Verification | Status |
|---|---|---|---|---|---|---|
| W35-27 (R2#1) | R2 **MAJOR** | Table 2 train_rows=70,137 = retired 80% split but labelled 2015–2020; producer uncommitted | Re-derive or correct label; disclose | Could not re-derive 2015–2020 raw-row statistics without external data root (no new data allowed). Relabelled table and caption: "audit train (80%)", explicitly retired 8:1:1, producer uncommitted, values used only for semantics; no historical value altered | `TARGET_PROVENANCE.json`; verifier pins 70,137 + "retired 8:1:1" | **CLOSED-BY-EVIDENCE** (label corrected; re-derivation impossible offline and unnecessary for within-region claims) |
| W35-28 (R2#2) | R2 **MAJOR** | Tide-model error leakage + node–gauge distances undisclosed (Gulf ~450 km) | Add to §3/report distances | §3 + Table 2: residual contains tide-model error; haversine distances 0.4/6.2/5.0*/56.1/461.1 km; time-varying contamination not removed by pairing; *SEA anchor caveat | `TARGET_PROVENANCE.json`; W35 M-check 461 + tide-model error | **CLOSED** |
| W35-29 (R2#3) | R2 **MAJOR** | SEA "verified gauge anchor" is FES node; "shorter, cleaner record" unsupported | Verify/relabel; delete claim | Fig 2 caption + Table 2: regional/FES anchor, gauge identity unverified in repo; "shorter record" explicitly withdrawn in §9; all archives same decade | Text; code flag reported by search agent | **CLOSED** (gauge identity itself remains an owner/data-provenance item, W35-38) |
| W35-30 (R2#4/D7) | R2 **MAJOR** | Rival variance-ordering hypothesis omitted; SEA offset-dominated | Compute/discuss | §9 + §3: SD ordering 0.096→0.193–0.215→0.549; Spearman 0.90 TCN/0.70 others, n=5 descriptive, retired-split caveat; SEA residual range [0.62,1.41] reported; framed as rival hypothesis | `variance_ordering_rival`; W35 ρ=0.9 pin | **CLOSED** |
| W35-31 (R2#5) | R2 **MAJOR** | Skew-surge/tidal-phase limitation absent while related work asserts residual "operationally critical" | Correct claim; add limitation/future work | §2 now says residual is not a flood-risk variable without phase; §1 same; §9 target-physics limitation names skew surge and missing FES phase covariate; tide-phase ablation future work | Text; no new experiment (would require data/training) | **CLOSED** |
| W35-32 (R2#6) | R2 **MINOR** | SI lists duration metric never computed | Correct SI; state gate limits | SI S8 now says peak-timing only; rise/decay helper not called; §9 storm-shape limitation | Text | **CLOSED** |
| W35-33 (R2#7) | R2 **MINOR** | Thames 24.7% windows vs 2.6–2.9% rows unreconciled | Reconcile denominators | §3 implementation note: 2.95% rows retired audit / 24.7% train windows due to clustered long outages; ≤1 h interpolation stated | Text; wave30 counts | **CLOSED** |
| W35-34 (R2#8) | R2 **MINOR** | "independent POT units" but POT∪TC incl TC-only; 500 km track rule/date match undocumented; "strict overlap" overstates | Correct terminology and rule | §3 + Table 3/Table census captions: region-specific POT∪TC units incl TC-only; 500 km proximity, track- not water-level-validated; TC date inside cluster interval; no tolerance in primary rule | Text | **CLOSED** |
| W35-35 (R2#9/10/11/12) | R2 **MINOR** | Missing decomposition figure & SI coverage; region rationale implicit; POT thresholds unreported; hourly/interpolation details code-only | Add table/rationale/thresholds/SI note; do not fabricate figure | Added target-semantics table (distance/mean/q95/SD/range), region-admission rationale + missing regimes, per-year q95 ranges in census caption, hourly/interpolation/mask text. The decomposition figure remains **not regenerated** because licensed source CSV absent; registry corrected to say substitution table provided, no fake figure | §3; `FIGURE_REGISTRY.md` update | **CLOSED** (substitute); separate follow-up F35-35-FU = FUTURE-WORK if raw data restored |
| W35-36 (R2#13–15) | R2 **OPTIONAL** | Skew-surge companion; report 2.5–2.8× range; state residual-only cannot inject surge–tide interaction | Consider | Range corrected; residual-only phase limit explicit; companion analysis future work | Text | **CLOSED**; separate follow-up F35-36-FU = FUTURE-WORK for companion diagnostic |

## D. R3 novelty and R4 adversarial

| ID | Reviewer / severity | Original finding | Required action | Actual modification | Verification | Status |
|---|---|---|---|---|---|---|
| W35-37 (D11/R3) | R3 **MAJOR** | arXiv:2605.06032 priority risk + 10 missing citations; CAS misattribution discovered in reassessment | Read full text; verify all; narrow claims; add refs | Full v1 read: Cazaux/Ásgeirsson/Stefánsson, 7 May 2026, generic 7 benchmarks, architecture-conditioned harm, ratio sweep, **no events/fidelity/selection**. Cited and positioned in §2.2. Added verified Hansen 2023, **Ravuri & Vinyals 2019 (correct CAS; Shmelkov separate)**, Cawley & Talbot 2010, Iwamoto & Takagawa 2026, Dainelli 2026, Wu 2026, Pei 2021, Sundar 2024, Hou 2023. §2.3/§2.4 and §1/§10 explicitly disclaim novelty of individual components | `NOVELTY_REASSESSMENT.md`; `VERIFIED_REFERENCES.bib`; 51 bib entries; LaTeX citations resolve; 0 fabricated metadata | **CLOSED** (priority risk reduced to "partial anticipation"; concurrent-preprint status remains a residual risk) |
| W35-38 (D9/R4 v1) | R4 **MAJOR** | "pre-specified" same-day internal freeze; Gulf TCN seen exploratory earlier | Disclose; soften | §6.1 + contribution 1: protocol-frozen internal versioned queue, not external preregistration; Gulf TCN carried-over exploratory signal on same predictions; exhaustive cross-product retained | M-pins; text | **CLOSED** |
| W35-39 (D8/R4 v2) | R4 **MAJOR** | Unreported dose dimension 0.1/0.25/0.5 monotone | Report all regions/arch, no cherry-pick | All 120 pairs analysed under pre-frozen protocol; **8/10 series monotone**, NY-GRU and SEA-GRU non-monotone; full table SI S9, Fig S11, JSON with run rows; §9 exploratory hypothesis "dose-dependent utility amplification"; no causal/significance claim; no priority claim (Cazaux has broader ratio sweep) | `DOSE_RESPONSE_RESULTS.json`; W35 checks; figure; auto table | **CLOSED** |
| W35-40 (D10/R4 v3,v8) | R4 **MAJOR** | Fidelity null overgeneralised: legacy metrics, truncated range, one family, three lineages, pooled ρ omitted, SI cross-family signal unreconciled | Narrow claim; disclose lineage/pseudo-replication; reconcile SI signal | §5 three lineages paragraph; §7 scoped "evaluated panel and lineage", low power/two vectors; §9 cross-family gate-status sentence; abstract says legacy metrics; pooled sign split (26+/16−, max \|ρ\|0.265) added to SI? **See completion note below** | Text + artifacts | **CLOSED** |
| W35-41 (R4 v4,v5) | R4 **MAJOR** | Selection lacks references; criterion ablation missing; Gulf seed noise/CI absent | Add null; state no val EP0; add context | See W35-23; criterion ablation explicitly **not possible** (no validation EP-0 values stored; no tuning); Gulf 33.2 mm spread + CP interval; failure mechanism not claimed | Selection audit | **CLOSED** |
| W35-42 (R4 v6) | R4 **MODERATE→MAJOR in revision** | "controls do not reproduce FM" spin; noise near-tie NY; dose–volume confound | Report per-cell reproduction; temper headline | §7 rewritten with 69/54% CHS, 97/5% NY, 96/65% SEA fractions and 0.46 mm NY gap; Thames FM-specific harm; dose-volume confound stated | Values recomputed in `dose_analysis.controls`; Table 4 unchanged | **CLOSED** |
| W35-43 (R4 v7) | R4 **MODERATE** | Pooled sign withheld; Charleston sign differs by basis | Report pooled signs; fix cross-reference | §9 pooled mm and 2024 % signs with basis warning; §7 no longer says "where regional analysis found the FM benefit" without qualification — now cites matched 2024 result directly | `STATISTICAL_CORRECTIONS_RESULTS`/SI pooled paragraph | **CLOSED** |

## E. Visual (D12 + MINOR)

| ID | Reviewer / severity | Original finding | Required action | Actual modification | Verification | Status |
|---|---|---|---|---|---|---|
| W35-44 (D12) | Visual **MAJOR** | Fig 7(b) values 4.6 pt | Raise to ≥7–8 without shrinking | Severity heatmap moved to full-width **Fig S10**, values 8.0 embedded / 7.9 effective; main Fig 7 now panels (a)+(b) at ≥7.4 effective | Font audit + rendered inspection | **CLOSED** |
| W35-45 | Visual **MINOR** | Fig 2 coordinate notes 5.1 pt | Bump | 6.8 embedded / 6.25 effective | Font audit | **CLOSED** |
| W35-46 | Visual **MINOR** | Fig 6 selection values 5.5 pt and collisions after bump | Redesign layout, not shrink | Transposed full-width heatmaps (10 cells as columns) + full-width regret panel; values 7.0–7.6 embedded; random-reference diamonds and Gulf annotation; rendered at 160–200 dpi and inspected | Visual audit Wave35; font measurement | **CLOSED** |
| W35-47 | Visual **MINOR** | Fig 3 forest region-label collision | Separate region headings from row labels | Region name on its own line above each block, right-aligned with ticks; inspected no overlap | Rendered PNG inspection | **CLOSED** |
| W35-48 | Visual **MINOR** | S6 ticks 5.25; S8 superscripts 4.34 | Bump/re-layout | S6 labels 7.4; S8 tick/annotation fonts 7.2–7.6 (remaining tiny glyphs are log ticks, measured separately) | Font audit | **CLOSED** |
| W35-49 | Visual **OPTIONAL** | Move mm conversion formula into forest caption | Standalone caption | Caption now says unit-bootstrap CI and mm; conversion formula remains in Registry + artifact definition; **not** inserted to avoid caption bloat during word trim | Registry + caption | **CLOSED-BY-EVIDENCE** (formula already in registry; mm axis self-explanatory) |
| W35-50 | New in Wave 3.5 | Dose figure must match design system; print check | New figure | `W35_fig8_dose_response` uses region palette/equal categorical dose axis; all 10 series, dashed non-monotone; PDF/SVG/PNG; 6.8 min effective (tick labels) | Rendered inspection; font audit | **CLOSED** |

## Count reconciliation

The Owner asked for "39 deduplicated review comments" as the baseline.
The Wave 3.4 decision list states 1+11+17+10 = 38; this tracker preserves
that set and adds the severity-Holm count discrepancy as a separately
numbered statistical item (it was inside R1's report but not in the
consolidated 12 MAJOR list). Entries W35-01…W35-50 therefore cover all 38
consolidated items plus their sub-items split by required action; the
numbering is a work-package ledger, not a claim that 50 distinct issues
were found.

**Wave 3.6 count correction:** there are exactly **50 action rows**
(W35-01…W35-50). Each row now has exactly one primary status:
**42 CLOSED + 2 CLOSED-BY-EVIDENCE + 4 OWNER-PENDING + 1 FUTURE-WORK +
1 ACCEPTED-RISK = 50**. Earlier reporting said "44 CLOSED, 4
OWNER-PENDING, 3 FUTURE-WORK, 1 ACCEPTED-RISK = 52" because W35-35 and
W35-36 each carried both CLOSED and FUTURE-WORK tokens. Their future
companion work is now recorded as separate follow-up IDs F35-35-FU and
F35-36-FU, not as extra action rows; adding those two follow-ups to the
50 primary rows explains the former 52-token total without changing the
scientific disposition of either item.

**Completion note for W35-40:** pooled Spearman distribution (42 non-null,
26 positive/16 negative, max |ρ|=0.265) was verified in the artifact; it
is reported in `CLAIM_EVIDENCE_MATRIX_WAVE35.md` and the response letter,
and the main text's "27/27/6" remains the verdict scheme. No claim of a
significant pooled association is made.
