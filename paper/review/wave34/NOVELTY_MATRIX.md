# Novelty Matrix — Reviewer R3 (Generative ML + Novelty Assessment)

Manuscript: "Beyond Generative Fidelity: When Synthetic Data Helps Extreme-Event Forecasting in Scientific Machine Learning"
Branch `trae/global-data-generative-research-20261031`, HEAD `d1948f1`.
Every "Existing work" entry below was retrieved via a live web search during this review (2026-12-09); each carries the URL that was actually returned. Claims I could not verify are marked UNVERIFIED.

---

## Matrix

### Row 1 — Generative time-series model families (VAE/GAN/diffusion/flow)
- **Existing work**: TimeGAN, Yoon, Jarrett & van der Schaar, NeurIPS 2019 — http://papers.neurips.cc/paper/8789-time-series-generative-adversarial-networks.pdf ; RCGAN / TSTR, Esteban, Hyland & Rätsch, arXiv 2017 — https://arxiv.org/abs/1706.02633 (verified via TUM thesis quoting it: https://mediatum.ub.tum.de/doc/1660191/1660191.pdf); CSDI, Tashiro et al., NeurIPS 2021 — https://proceedings.neurips.cc/paper/2021/hash/cfe8504bda37b575c70ee1a8276f3486-Abstract.html ; RTSGAN "Towards Generating Real-World Time Series Data", ICDM 2021 — https://arxiv.org/abs/2111.08386 .
- **Existing finding**: A mature toolbox of conditional generative time-series models exists, with standard task-based evaluation (TSTR) already proposed in 2017.
- **TideTail contribution**: Uses seven generator configurations from these families as instruments; explicitly disclaims architectural novelty.
- **Evidence**: §2.2 of related work cites TimeGAN/RCGAN/Cot-GAN/CSDI/TimeGrad/Diffusion-TS; Conclusion: "It does not establish a new generative architecture."
- **Verdict: NOT NOVEL** (and the paper does not claim it as such).

### Row 2 — Generative augmentation applied to (generic) forecasting tasks
- **Existing work**: "Does Synthetic Data Help? Empirical Evidence from Deep Learning Time Series Forecasters", arXiv:2605.06032 — https://arxiv.org/abs/2605.06032v1 ; TimeGAN-BiLSTM extreme-scenario net-load augmentation, IEEE 2026 — https://xplorestaging.ieee.org/document/11508351/metrics ; Bayesian GAN synthetic time series for sewer-flow prediction — https://arxiv.org/abs/2301.13733 .
- **Existing finding**: arXiv:2605.06032 reports augmentation **hurts in 67% of trials averaged across architectures**, with sharp architecture-conditional effects (channel-mixing models benefit, channel-independent models degraded); IEEE 11508351 reports the opposite (large gains on extreme net-load days).
- **TideTail contribution**: Regional heterogeneity of augmentation effects in a physical forecasting setting: 20 pre-specified contrasts, 12 surviving Bonferroni, 6 help / 6 harm, event-unit sign-flip statistics.
- **Evidence**: Introduction contribution 1; §6 regional effects.
- **Verdict: PARTIALLY NOVEL** — the *phenomenon* (mixed/harmful augmentation effects, architecture-conditional) is already documented for generic benchmarks by arXiv:2605.06032, which the manuscript does not cite; the *event-resolved, extreme-stratified, physically-paired, regionally-controlled* measurement is new.

### Row 3 — Rare-event / imbalanced augmentation
- **Existing work**: TailBooster extreme-value augmentation for tabular tails — https://www.roboticscenter.ai/research/papers/tailbooster-a-dual-layer-generative-framework-for-extreme-value-augmentation-with-operatio-2608 (venue UNVERIFIED — appears to be a non-archival page); flow-based rare-event simulation — https://arxiv.org/pdf/2305.07863 ; GenIAS anomaly synthesis — https://arxiv.org/html/2502.08262v1 . The example "C-RIDE" from the review brief could not be verified via web search: **UNVERIFIED** (searches returned an unrelated musician).
- **Existing finding**: Tail-targeted generative augmentation is an active niche, mostly tabular/classification, rarely with event-level downstream forecast evaluation.
- **TideTail contribution**: Event-unit-level (declustered POT) downstream evaluation of augmentation for extreme strata, including explicit inconclusiveness for small strata.
- **Evidence**: §3 protocol (event definition), §6 severity stratification.
- **Verdict: PARTIALLY NOVEL** (the evaluation discipline, not the idea of tail augmentation).

### Row 4 — Generative modeling of extreme weather / geophysics
- **Existing work**: TAUDiff downscaling of extreme weather — https://arxiv.org/pdf/2412.13627v1 ; generative probabilistic climate downscaling — https://arxiv.org/pdf/2412.15361v3 ; cBottle km-scale generative atmosphere emulation — https://web3.arxiv.org/pdf/2505.06474 ; CorrDiff residual-corrective diffusion (as used in an emulator whose extreme-event statistics are analyzed) — https://arxiv.org/html/2610.17693 ; IPSL-AID diffusion downscaling — https://arxiv.org/html/2604.03275v2 .
- **Existing finding**: Diffusion-based generative emulation/downscaling of extreme weather is established, evaluated mainly by distributional/spectral fidelity of generated fields.
- **TideTail contribution**: Different question — does *adding* generated sequences to *forecast training data* change event-level predictive skill, rather than whether generated fields are realistic.
- **Evidence**: §2.2 ending ("does a generatively 'better' sample distribution improve downstream forecasting of extremes, or only the bulk?").
- **Verdict: PARTIALLY NOVEL** — capability NOT NOVEL; the augmentation-for-forecast-skill framing is distinct, but §2.2/§2.1 miss this whole adjacent literature.

### Row 5 — Generative augmentation in the storm-surge / coastal domain specifically
- **Existing work**: "Physics-based data augmentation to enhance deep learning performance in tropical cyclone and storm surge modelling", Scientific Reports 2026 — https://www.nature.com/articles/s41598-026-58153-2 ; PG-GAN synthetic extratropical-cyclone fields (diversity vs fidelity framing), AI for the Earth Systems 2026 — https://journals.ametsoc.org/view/journals/aies/5/2/AIES-D-25-0005.1.xml ; GAN satellite imagery of future flooding (MIT) — https://aeroastro.mit.edu/news-impact/new-ai-tool-generates-realistic-satellite-images-of-future-flooding/ .
- **Existing finding**: Generative/pairwise-augmentation already enters surge and storm-field modeling, but the Sci Rep paper augments *forcing data for emulation* and evaluates RMSE on simulations, not event-resolved forecast-skill contrasts with budget matching.
- **TideTail contribution**: Five-region, budget-matched, event-unit augmentation contrasts on the non-tidal residual with a real-only baseline family.
- **Evidence**: §2.1, §5, §7.
- **Verdict: PARTIALLY NOVEL** — a close neighbor exists (Sci Rep 2026) and is **not cited**; the strongest single missing citation in the coastal domain.

### Row 6 — "Fidelity ≠ downstream utility" as a general finding
- **Existing work**: NeurIPS 2023 Datasets & Benchmarks tabular benchmark: "Statistical fidelity is insufficient for evaluating generative models… the worst performing model has the highest inverse KL-divergence" — https://proceedings.nips.cc/paper_files/paper/2023/file/6aa9a05b929fb08ff46a58cab6cf860d-Paper-Datasets_and_Benchmarks.pdf ; Classification Accuracy Score for Conditional Generative Models (NeurIPS 2019): "IS and FID neither predictive of CAS" — http://papers.neurips.cc/paper/9393-classification-accuracy-score-for-conditional-generative-models.pdf ; "A Pragmatic Note on Evaluating Generative Models": FID-family metrics "rarely align with downstream performance and often exhibit inverted or insignificant correlations" — https://arxiv.org/pdf/2502.17160 ; IEEE 2025 student-data evaluation: "distributional fidelity does not predict task utility" — https://xplorestaging.ieee.org/document/11579283/references .
- **Existing finding**: The dissociation is **well established** in image-generative and tabular-synthetic-data literature — the tabular community has long known fidelity ≠ utility.
- **TideTail contribution**: Quantifies the dissociation *within one matched protocol on both sides* (70 checkpoints, metric panel vs event-level outcomes, 60 associations), in physical time-series extremes.
- **Evidence**: §2.3 ("Evaluation of generative models has long distinguished sample quality from task value", citing only Sajjadi/Heusel); §5.
- **Verdict: NOT NOVEL as a concept; PARTIALLY NOVEL as systematic quantification in this setting.** §2.3 under-credits the image/tabular lineage: it cites only the image-metric papers (Sajjadi 2018, Heusel 2017) and misses the tabular-utility and CAS/pragmatic-FID lines above.

### Row 7 — TSTR / task-based evaluation lineage for synthetic data
- **Existing work**: Esteban et al. 2017 proposed TSTR/TRTS alongside RCGAN — https://arxiv.org/abs/1706.02633 (verification via secondary source: https://mediatum.ub.tum.de/doc/1660191/1660191.pdf); contemporary healthcare use of TSTR — https://ieomsociety.org/proceedings/ankara2026/233.pdf .
- **Existing finding**: Task-based evaluation of synthetic data is a decade-old standard, which itself presupposes that fidelity metrics are insufficient.
- **TideTail contribution**: Keeps fidelity and utility as separate measured axes and reports their *rank (dis)agreement*, rather than using TSTR as the sole metric.
- **Evidence**: §2.2 cites esteban2017realvalued; §5.
- **Verdict: NOT NOVEL** (concept); the paper correctly inherits it but does not credit the full lineage.

### Row 8 — Event-aware / verification-based evaluation of forecasts
- **Existing work**: Gneiting & Raftery 2007 (JASA) — https://api.crossref.org/works/10.1198/016214506000001437 ; Roberts & Lean 2008 scale-selective verification — https://api.crossref.org/works?query.bibliographic=Scale+selective+verification+rainfall+accumulations+high-resolution+forecasts+convective+Roberts+Lean ; Stephenson et al. 2008 extreme dependency score — https://api.crossref.org/works?query.bibliographic=The+extreme+dependency+score+a+non-vanishing+measure+for+forecasts+of+rare+events ; Ferro & Segers 2003 declustering — https://academic.oup.com/jrsssb/article-pdf/65/2/545/49684371/jrsssb_65_2_545.pdf . (All four are cited by the paper and verified.)
- **Existing finding**: Verification theory already separates distributional from event skill and mandates declustering.
- **TideTail contribution**: Applies this machinery to *augmentation contrasts* (paired sign-flip tests over event units, declared testing families) — a new *application*, not new theory.
- **Evidence**: §2.4, §3.
- **Verdict: PARTIALLY NOVEL** (application-level).

### Row 9 — Budget-matched augmentation comparison
- **Existing work**: Synthetic-data-for-forecasting studies commonly compare augmented vs real-only without equalized compute (e.g., https://arxiv.org/abs/2605.06032v1 does vary schedules but not an exact equal-budget contract; IEEE 11508351 reports no budget matching). Could not verify a prior *exact* budget-matching contract for generative augmentation: **no direct precedent found in the searches performed**.
- **TideTail contribution**: Exactly budget-matched five-strategy control set (equal training examples/optimization for augmented and real-only arms).
- **Evidence**: §7 matched controls; Introduction contribution 1.
- **Verdict: PARTIALLY NOVEL** — thorough instantiation of a known fairness concern; the manuscript's own introduction (paragraph 3) correctly names the confound as known.

### Row 10 — Validation-driven selection of augmentation / models
- **Existing work**: Cawley & Talbot 2010, "On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation", JMLR 11 — http://www.jmlr.org/papers/volume11/cawley10a/cawley10a.pdf ; MADAug — validation-loss-driven augmentation policy via bilevel optimization — https://arxiv.org/pdf/2309.04747v2 ; SLACK — augmentation policy learned against held-out performance — https://arxiv.org/pdf/2306.09998.pdf .
- **Existing finding**: Validation-driven policy selection is standard methodology, and its fallibility is classic selection-bias theory.
- **TideTail contribution**: Retrospective *regret quantification* of a validation-selected augmentation policy against a test-set oracle across region–seed cells (near-oracle 9/10, one instructive failure).
- **Evidence**: §8; Introduction contribution 3; Conclusion ("the Gulf Coast seed-42 failure demonstrates that validation selection is fallible").
- **Verdict: PARTIALLY NOVEL** — the mechanism is standard; regret-vs-oracle framing for augmentation strategy selection in scientific forecasting is new. Cawley & Talbot 2010 is a **missing citation** directly relevant to RQ4.

### Row 11 — ML for coastal / storm-surge prediction (baseline landscape)
- **Existing work**: Tiggeloven et al. 2021 global DL surge prediction — https://www.nature.com/articles/s41598-021-96674-0 (cited by paper); Tampa Bay LSTM study — https://arxiv.org/pdf/2408.05797v2 ; review of storm-surge modeling incl. AI surrogates — https://jf2.hep.com.cn/679ee5c6efa2494080278bd02cca7319.pdf ; Pearl River Estuary data-driven surge prediction — https://www.frontiersin.org/articles/10.3389/fmars.2024.1390364/pdf .
- **Existing finding**: LSTM-family surge forecasting and regional heterogeneity of skill are established.
- **TideTail contribution**: Not a new forecaster; heterogeneity is repurposed as the object of study for *augmentation* effects.
- **Evidence**: §2.1; Conclusion (SEA improves, Thames worsens).
- **Verdict: NOT NOVEL** as baseline landscape; the paper does not claim otherwise.

### Row 12 — Negative/heterogeneous augmentation results being publishable contributions
- **Existing work**: Image domain: "Less Is More: When Data Augmentation Hurts…" — https://www.scirp.org/journal/paperinformation?paperid=152410 ; generic time series: https://arxiv.org/abs/2605.06032v1 .
- **Existing finding**: "Augmentation can hurt" is reportable and precedented.
- **TideTail contribution**: First (to the extent of these searches) systematic help/harm census for *extreme coastal* forecasting with Bonferroni-controlled event units and a preserved negative result (Thames).
- **Evidence**: §6; CLAIMS-ledgered 6 help / 6 harm.
- **Verdict: PARTIALLY NOVEL**.

---

## Overall verdicts

| Core claim | Verdict |
|---|---|
| C1 Regional heterogeneity of augmentation effects (12/20, 6↑/6↓), event-aware & budget-matched | **PARTIALLY NOVEL** — mixed-effects precedent exists (arXiv:2605.06032); setting + statistical discipline new |
| C2 Fidelity–utility divergence (60 associations, 27 sign-inconsistent) | **PARTIALLY NOVEL** — principle established in image/tabular literature; systematic two-sided quantification in time-series extremes new; lineage under-credited in §2.3 |
| C3 Validation-driven near-oracle selection with quantified failure | **PARTIALLY NOVEL → NOVEL in setting** — mechanism standard (Cawley & Talbot; MADAug/SLACK); regret-vs-oracle audit for augmentation policies in scientific forecasting new |
| Using generative models per se | **NOT NOVEL** — and the paper does not claim it (checked introduction + conclusion; explicitly bounded) |

## Missing citations to recommend (do NOT add to bib — recommendation only)
1. arXiv:2605.06032 — Does Synthetic Data Help? (closest generic-forecasting precedent) — https://arxiv.org/abs/2605.06032v1
2. NeurIPS 2023 D&B tabular benchmark (fidelity insufficient) — https://proceedings.nips.cc/paper_files/paper/2023/file/6aa9a05b929fb08ff46a58cab6cf860d-Paper-Datasets_and_Benchmarks.pdf
3. Shmelkov et al., CAS for Conditional Generative Models, NeurIPS 2019 — http://papers.neurips.cc/paper/9393-classification-accuracy-score-for-conditional-generative-models.pdf
4. Cawley & Talbot 2010, JMLR (selection bias; RQ4) — http://www.jmlr.org/papers/volume11/cawley10a/cawley10a.pdf
5. Sci Rep 2026 physics-based augmentation for storm-surge modelling — https://www.nature.com/articles/s41598-026-58153-2
6. PG-GAN synthetic extratropical cyclones, AIES 2026 — https://journals.ametsoc.org/view/journals/aies/5/2/AIES-D-25-0005.1.xml
7. A Pragmatic Note on Evaluating Generative Models (FID vs downstream) — https://arxiv.org/pdf/2502.17160
8. RTSGAN, ICDM 2021 — https://arxiv.org/abs/2111.08386
9. TAUDiff (extreme-weather generative downscaling) — https://arxiv.org/pdf/2412.13627v1
10. MADAug (validation-driven augmentation policy selection) — https://arxiv.org/pdf/2309.04747v2
