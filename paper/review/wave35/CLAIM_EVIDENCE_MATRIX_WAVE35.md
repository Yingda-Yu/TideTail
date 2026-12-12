# CLAIM_EVIDENCE_MATRIX_WAVE35.md

Supersedes `wave34/CLAIM_EVIDENCE_MATRIX.md` for the revised manuscript;
original retained. Verdicts: SUPPORTED / PARTIALLY SUPPORTED /
UNSUPPORTED / OVERCLAIM / INCONCLUSIVE. Non-rejection is never treated
as equivalence.

| ID | Revised claim (location) | Evidence | Statistical scope | Wave 3.4 → 3.5 verdict | Remaining limit / required wording |
|---|---|---|---|---|---|
| C1 | 679 union events 2015–24; 180 window-eligible regional units 2022–24; units POT∪TC incl TC-only | `wave27_event_set_audit.json`; census table; `event_union.py` | exact set arithmetic; 500 km track attribution | SUPPORTED (terminology corrected) | Not globally independent storms; TC-only not water-level validated |
| C2 | 12/20 survive Bonferroni at 0.0025 in primary **unit-level** analysis; 6 improve/6 harm; 8/20 at 336 h; Thames floor 0.0078 | `wave30_expanded_five_region.json`; `p05_statistical_robustness.json`; verifier A/W35 | sign-flip; Bonferroni valid under dependence; cluster sensitivity post-hoc | **PARTIALLY SUPPORTED → SUPPORTED with explicit framing** | "Protocol-frozen internal", not external preregistration; Gulf TCN carried-over exploratory; 336 h post-hoc |
| C3 | Regional sign heterogeneity (SEA all improve, Thames all harm, architecture-dependent US) | same + heterogeneity null | floor-limited cluster bootstrap; cross-region independence assumed | SUPPORTED with caveat | Calendar-adjacency overlap metric is not storm identity; Q anti-conservative under dependence |
| C4 | Where severity gradient detected, effect weakens at higher severity; 8 Holm survivors = 2 SEA GRU + 6 CHS/Thames | `wave30_mechanism_light.json`; recomputed Holm from perm p | 20-cell Holm; Spearman, correlational | **PARTIALLY SUPPORTED (counts corrected)** | Not every arm; no causal severity mechanism |
| C5 | 4/10 architecture interactions survive (Gulf/SEA TCN benefits) | `wave30_architecture_interaction.json` | Bonferroni 0.005, CIs | SUPPORTED | Only standard/tail FM; regional |
| C6 | 67/70 compatible; 3 NaN Diffusion-TS; compatibility ≠ fidelity | `p1_generator_fidelity_corrected.json` | exact checkpoint census | SUPPORTED | Lineage differs from consumed generators |
| C7 | E2: no event-level acceptance; **4 REJECTED/6 INCONCLUSIVE historical gate per FM family** (NY×2, SEA×2); **10/10 INCONCLUSIVE_SMALL_N inference** at 2–3 events; moderate tail never rejected (10/10 inconclusive); E1 extreme 3 rejected/7 inconclusive | same, both `status` and `inference` fields; verifier FM-gate +8; regression test | descriptive gate + declared small-n rule, **not** equivalence | **PARTIALLY SUPPORTED → SUPPORTED as dual-layer statement** | Do not convert to "4 confirmatory rejections of the distribution" or "all inconclusive" |
| C8 | 60 fidelity–utility assessments = 27/27/6; no reliable ranking **for the evaluated legacy panel and single-FM matched chain**; 2 distinct fidelity vectors per 24 pairs; MDE \|ρ\|≈0.61/0.91 | `p1_fidelity_utility_matrix.json`; W35 audit | descriptive sign scheme, no inferential family; pseudo-replication; low power | **PARTIALLY SUPPORTED (scope tightened)** | Does not rule out learned/conditional/event metrics or cross-family association; SI pilot signal separate |
| C8b | **Dose:** signed effect amplifies monotonically in 8/10 region×arch series at 10/25/50%; NY-GRU and SEA-GRU non-monotone; pooled CHS −7.38→−18.71%, Thames +1.45→+10.41% | same matrix; all 120 pairs; `DOSE_RESPONSE_RESULTS.json` | 4 correlated runs per mean; no dose randomisation/trend test; retrospective exploratory | **SUPPORTED as descriptive; hypothesis only as mechanism** | Not causal, not confirmatory, no priority claim (Cazaux et al. has broader ratio sweep); controls only at 25% |
| C9 | Validation selection mean regret 2.07 mm vs 9.10 random expected / 9.61 S0 / 3.63 FM; 9/10 ≤2.5 mm, 8/10 ≤2.4; random null P(mean≤2.07)=0.140, P(≥9 count)=0.047 | `p2_utility_selection.json`; 200k MC fixed seed | conditional on observed test EP0; oracle winner's curse; no EP0 sampling uncertainty in null | **PARTIALLY SUPPORTED (stronger than before but mixed)** | "Informative but fallible"; not proof of selection skill; only all-window criterion evaluated; no val-EP0 ablation |
| C10 | Gulf ds42 failure +16.97 mm; S0 seed spread 33.2 mm; 1/10 CP95 0.3–44.5% | p2; selection audit | descriptive, 11 units; no mechanism post-mortem | SUPPORTED | Do not call it a precise failure rate or explain causally |
| C11 | Seed direction robustness 8/8 in Charleston and Thames; 5/6 unit-CI exclusions; 4/6 and 5/6 at 336 h; variance ratios qualitative only | `p3_seed_robustness_25pct_corrected.json` | two regions, one FM family, 2024; 1–2 df variance | SUPPORTED (scoped) | No other regions/architectures; 48/168 h "cluster" CIs are unit bootstraps |
| C12 | Ridge beats GRU in CHS (+0.0227 m) and loses in Thames (−0.0259 m) | `p2_stronger_baselines.json` | paired bootstrap/LOEO | SUPPORTED | No ridge augmentation arm |
| C13 | Target semantics: residual = observed − FES node; offsets; node distances 0.4–461 km; tide-error leakage; Table 2 SD/q95 on retired 80% split; SEA anchor unverified; Thames missingness denominators | `p5_4_target_datum_audit.json`; haversine audit; wave30 counts | exact artifact values; distances from in-repo anchors | SUPPORTED (provenance relabelled) | 2015–2020 raw-row re-derivation requires external data root; SEA gauge identity owner item |
| C14 | Target-dispersion rival: SD ordering and ρ=0.90/0.70 with effect sign; pooled signs differ by test basis | datum + wave30 + matrix | n=5 descriptive, uncorrected; retired-split SD; bases differ | **INCONCLUSIVE (rival hypothesis)** | Not a mechanism; do not claim variance causes augmentation response |
| C15 | Novelty positioning: event-resolved, budget-matched, two-sided fidelity/utility + selection-regret combination; individual components not claimed new | verified literature (10/10; full text arXiv:2605.06032) | literature audit 2026-12-10 | SUPPORTED as bounded framing | Concurrent preprint priority remains a residual risk; no "first" claim |
| C16 | Residual extremes ≠ flood risk without surge–tide phase; storm-shape/duration and phase not evaluated | target definition + code audit | definitional | SUPPORTED as scope limitation | Tide-phase/skew-surge ablation is future work |

## Claim-status tally

- SUPPORTED (including scoped): C1, C3, C5, C6, C7, C8b-descriptive, C10,
  C11, C12, C13, C15, C16.
- SUPPORTED with explicit framing: C2.
- PARTIALLY SUPPORTED: C4 (counts/scope), C8 (generality), C9 (null).
- INCONCLUSIVE: C14 (rival mechanism).
- UNSUPPORTED / OVERCLAIM: **none retained** after revision.
- No INCONCLUSIVE fidelity stratum is interpreted as equivalence.
