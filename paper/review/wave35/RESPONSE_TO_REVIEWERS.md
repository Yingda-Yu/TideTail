# Point-by-point response — Wave 3.5 targeted re-review

Internal simulated response. Status meanings: **CLOSED** = change/evidence
verified within this review's scope; **PARTIAL** = substantive residue remains;
**OWNER-PENDING** = author decision or input required; **FUTURE** = explicitly
out of scope for this no-new-training revision.

## Wave 3.4 consolidated decisions D1–D12

| ID | Response and evidence | Status |
|---|---|---|
| D1 | The build is explicitly single-anonymous, with a pre-submission switch list at `main.tex:107-113`. Final mode is not yet locked; double-anonymous election requires anonymizing authors, supplementary authorship and repository URLs and supplying an anonymous snapshot. | **OWNER-PENDING** |
| D2 | E2 corrected to two layers: per FM family, historical status = 4 rejected/6 inconclusive; inference = 10/10 `INCONCLUSIVE_SMALL_N`, n=2–3. Independently recomputed; abstract, §5 and §9 aligned. Regression added. | **CLOSED** |
| D3 | Abstract is ≤300 by all three counts encountered: 287 tracker, 290 verifier, 297 independent regex. No limit breach; exact counting convention remains m2. | **CLOSED** |
| D4 | Acknowledgements now contains explicit blocks for funding, competing interests, CRediT and ORCID at `main.tex:115-131`. No statement was invented; placeholders must be replaced. | **OWNER-PENDING** |
| D5 | Abstract/§6 now state that 168 h merges almost nothing, 12/20 is effectively unit-level, 336 h gives 8/20, and seven Thames groups make `1/2^7=0.0078>0.0025`. Verified. | **CLOSED** |
| D6 | Target semantics now disclose FES2022 tide-model error and 0.4–461 km node/anchor distances. Table 2 is relabelled “audit train (80%)” with retired 8:1:1 provenance and uncommitted producer. Offline re-derivation was impossible; this is an evidence-limited closure. | **CLOSED** |
| D7 | §9 reports the variance-ordering rival: SD 0.096 → 0.193–0.215 → 0.549 m; descriptive Spearman ρ=0.90 for standard TCN and 0.70 for other arms, n=5. | **CLOSED** |
| D8 | All 120 matched pairs are included; 8/10 region–architecture series are monotone. NY-GRU and SEA-GRU are named exceptions. Full JSON/table/figure and exploratory, non-causal framing supplied. | **CLOSED** |
| D9 | Main text now says protocol-frozen/internal queue and discloses the earlier exploratory Gulf TCN signal. **However**, current Fig. 4(a) still says “20 pre-specified contrasts (168 h event grouping)” and W35-24's claimed title change is not present. One localized wording correction remains. | **PARTIAL** |
| D10 | Legacy metrics, truncated range, one FM lineage, two distinct fidelity vectors per region and pseudo-replication are now explicit in §5/§7/§9. | **CLOSED** |
| D11 | arXiv:2605.06032 was verified and positioned as partial anticipation; ten citation items and the Ravuri–Vinyals/Shmelkov correction were addressed in the reassessment and bibliography. Concurrent-preprint priority risk remains disclosed. | **CLOSED** |
| D12 | Severity values moved to full-width Fig. S10; main Fig. 7 and inspected PNGs are legible. Exact effective point sizes were not independently remeasured; no visual blocker found. | **CLOSED** |

## R1 statistics, #1–5

| Item | Response | Status |
|---|---|---|
| R1#1 clustering/Thames | Unit-level nature, 8/20 at 336 h and Thames resolution floor are in abstract/§6/§9; recomputed 12 and 8 survivors and 7 Thames groups. | **CLOSED** |
| R1#2 severity Holm | Recomputed over all 20 `perm_p_peak`: 8 survivors, 2 SEA GRU + 6 CHS/Thames; maximum stored-vs-recomputed `p_holm` difference 0. | **CLOSED** |
| R1#3 US-storm overlap | §6 now calls the 48 h metric calendar adjacency, reports NY–Thames 148 versus US–US 60–94, and disclaims shared-storm identity. | **CLOSED** |
| R1#4 power/MDE | Approximate MDE and rank-power limitations are tabulated/disclosed; approximation is explicitly not exact sign-flip power. Residual low-power risk remains. | **CLOSED** |
| R1#5 matched-matrix pseudoreplication | Abstract/§5 state 24 pairs per region but only two distinct fidelity vectors; verifier checks this for all five regions. | **CLOSED** |

## R2 ocean science, #1–5

| Item | Response | Status |
|---|---|---|
| R2#1 Table 2 provenance | `train_rows=70,137` is tied to 80% of 87,672 under the retired split, not the 2015–2020 calendar label. Text and pins corrected; raw-row re-derivation remains unavailable offline. | **CLOSED** |
| R2#2 tide error/distances | FES2022 residual contamination, time variation and haversine node–anchor heterogeneity are disclosed; 461.1 km Gulf distance is pinned. | **CLOSED** |
| R2#3 SEA anchor/record | “Verified gauge” and “shorter record” claims were withdrawn/relabelled. Actual gauge identity is not established in the repository and remains an owner/data-provenance item. | **CLOSED** |
| R2#4 variance rival | Added as a parsimonious alternative explanation, with n=5 descriptive limitation and retired-split caveat. | **CLOSED** |
| R2#5 skew surge/phase | §1/§2/§9 now distinguish residual error from flood risk without surge–tide phase; phase covariate and skew-surge companion analysis are future work. | **CLOSED** |

## R4 adversarial vectors 1–8

| Vector | Response | Status |
|---|---|---|
| v1 pre-specification/HARKing | Internal same-day protocol freeze and earlier Gulf exploration are disclosed in main text, but Fig. 4(a) retains “pre-specified”; therefore only partial closure until that label and tracker entry are corrected. | **PARTIAL** |
| v2 unreported dose dimension | Complete 120-pair report: 8/10 monotone, two GRU exceptions, no significance or causal claim, controls only at 25%. | **CLOSED** |
| v3 fidelity-utility design | Scope, lineage, metric range, low power and pseudo-replication narrowed; pooled sign distribution is recorded without a significant-association claim. | **CLOSED** |
| v4 selection null | Added 200,000-draw random null: P(mean ≤2.07)=0.140 and P(≥9 within 2.5 mm)=0.047; selection called informative but fallible. | **CLOSED** |
| v5 Gulf failure | 16.97 mm regret, 33.2 mm S0 seed spread and Clopper–Pearson interval disclosed; no unsupported post-mortem mechanism; no validation EP-0 criterion tuning was possible. | **CLOSED** |
| v6 simpler controls/spin | Per-cell control fractions, NY 0.46 mm gap, Thames FM-specific harm and dose–volume confounding are reported; “controls reproduce FM” wording tempered. | **CLOSED** |
| v7 pooled signs/basis | Pooled sign split and 2024 basis warning reported; matched 2024 result is cited directly rather than implying regional consensus. | **CLOSED** |
| v8 benchmark circularity/survivorship | Three lineages, epoch-selection differences, withdrawn 100% arm and restricted matched-chain scope are disclosed. No new benchmark or raw-data claim was added. | **CLOSED** |

**Outstanding requested edits:** Fig. 4 title/tracker reconciliation (m1),
abstract/word-count convention (m2), and the legacy verification label (m3).
D1 and D4 await owner action; no new training or data acquisition is required
for these three minor edits.
