# R3 Novelty Reassessment — Wave 3.5

**Reviewer:** R3-reassessment (generative ML and novelty)  
**Date:** 2026-12-10  
**Manuscript checked:** TideTail, MLST target; working tree HEAD `2e43071` (2026-12-09), main text at `paper/sections/` and `paper/main.tex`.  
**Starting evidence:** `paper/review/wave34/R3_NOVELTY_REVIEW.md`, `NOVELTY_MATRIX.md`, `paper/sections/2-related-work.tex`, `paper/references.bib`.  
**Scope:** Read-only analysis except this report and `VERIFIED_REFERENCES.bib`. No manuscript section or bibliography was edited.

All URLs below were opened on **2026-12-10**. “VERIFIED” means I opened a primary record or the paper itself and checked the metadata/claim, not merely a search snippet. “Full text read” is stated separately where only abstracts/front matter were read. No metadata field was inferred from a title.

---

## 1. Executive result

1. **arXiv:2605.06032 is real and its v1 full text was read**, including §§1–7, Tables 1–3 and 6, Appendices E–F, and a PDF-wide keyword audit. It is a 15-page empirical study by **Hugo Cazaux, Eyjólfur Ingi Ásgeirsson and Hlynur Stefánsson** (Reykjavík University), submitted **7 May 2026**; **v1 is the only version** listed as of access. Its title is exactly **“Does Synthetic Data Help? Empirical Evidence from Deep Learning Time Series Forecasters.”**
2. **Priority verdict: PARTIAL ANTICIPATION, NOT GLOBAL ANTICIPATION.** It anticipates the broad claims that augmentation effects are conditional/architecture-dependent and can be harmful, and it reports a ratio/dose sweep and low-resource tests. It does **not** anticipate TideTail's event-unit extreme/coastal protocol, paired event inference, fidelity–utility rank audit, budget-matched non-generative controls, or validation-versus-test-oracle regret analysis. TideTail must cite it and narrow its two vacuum statements, but no core claim needs to be abandoned.
3. **All 10 requested items resolve to a real paper.** Nine are usable as specified after corrections; the tenth, “Shmelkov CAS NeurIPS 2019,” is a **misattribution**. The CAS paper is by **Suman Ravuri and Oriol Vinyals**. Shmelkov, Schmid and Alahari wrote the distinct **“How good is my GAN?” (ECCV 2018)**. Both are verified and supplied; the Shmelkov paper does **not** establish the claimed “IS/FID not predictive of CAS” result.
4. Other corrections: the tabular benchmark's exact title begins **“Reimagining Synthetic Tabular Data Generation through Data-Centric AI…”**; “A Pragmatic Note…” is specifically about **FID for retinal image synthesis**, and its current v3 (2026) is MIDL 2026; TAUDiff is **kilometer-scale atmospheric wind downscaling**, not generic extreme-weather augmentation; MADAug is **ICCV 2023**, image classification, and learns an augmentation curriculum by bi-level validation loss.
5. **Timing caution, not an accusation:** v1 of 2605.06032 (2026-05-07) predates TideTail's current related-work text (2026-12-06) and the wave-3.4 review (2026-12-09), but the repository also contains earlier 2026 work. I did not establish when TideTail's augmentation experiments began, so I make **no independent-priority or misconduct inference**. The practical requirement is citation and claim correction now.

---

## 2. arXiv:2605.06032 — verified record and full extraction

### 2.1 Bibliographic/version status — VERIFIED

- **Title:** Does Synthetic Data Help? Empirical Evidence from Deep Learning Time Series Forecasters.
- **Authors:** Hugo Cazaux; Eyjólfur Ingi Ásgeirsson; Hlynur Stefánsson (Department of Engineering, Reykjavík University, Iceland).
- **Submission:** v1, Thu **7 May 2026 11:22:45 UTC**, 91 KB. Submission history lists only v1; no later version as of 2026-12-10.
- **Identifiers:** arXiv:2605.06032 [cs.LG; cs.AI]; DOI 10.48550/arXiv.2605.06032 (DataCite); arXiv citation page <https://arxiv.org/abs/2605.06032>; full HTML <https://arxiv.org/html/2605.06032v1>; PDF <https://arxiv.org/pdf/2605.06032v1>.
- **Venue:** no journal/conference reference or comment on the arXiv record; treat as **preprint**, not peer-reviewed. Code repository linked by the paper: `https://github.com/hugoiscracked/synthetic-ts/tree/main` (not independently cloned/audited).
- **Retrieval actually performed:** arXiv abstract/version page, complete HTML section extraction, and PDF text extraction (`pdftotext`; 44,743 characters, 15 pages). Thus judgments below are based on the full text, not the abstract.

### 2.2 Required fields

| Field | What 2605.06032 actually does | Status / evidence |
|---|---|---|
| **Research question** | Five questions: Q1 does synthetic augmentation help with abundant real data; Q2 in low-resource settings; Q3 which synthetic “bundle” types transfer; Q4 does difficulty conditioning matter; Q5 do curriculum annealing and cross-channel correlation add benefit. Central question becomes *when* augmentation helps, with architecture treated as the main moderator. | VERIFIED, §1 and §4.4 |
| **Datasets/domains** | Seven long-term forecasting benchmarks: ETTh1, ETTh2, ETTm1, ETTm2 (electricity transformer); Weather (meteorological); Electricity (power consumption); Traffic (road occupancy). Table 1 gives 7/7/7/7/21/321/862 channels and hourly/15-min/10-min data. Four (†) datasets used in ablation Groups 4–8. **No coastal, ocean, storm-surge, hydrological or extreme-event dataset.** | VERIFIED, §4.1/Table 1; §6 Limitations |
| **Forecast contract and models** | Input length 96, label length 48; horizons **96 and 336**; point forecasts. Five models: DLinear, SegRNN, TimesNet, iTransformer, PatchTST; 10 epochs, batch 32, Adam lr 1e-4, MSE. Random initialization; per-dataset training rather than foundation-model pretraining. | VERIFIED, §4.2–4.3/Table 2 |
| **Event definition** | **None.** There is no POT threshold, declustering, storm track, event window, severity stratum or event unit. “VE” is a synthetic *Volatility Events* archetype (GARCH + Hawkes spikes), not an evaluated real-world extreme-event definition. “Heavy tails” appears only as an absent domain in Limitations. | VERIFIED absent by full-text reading + PDF keyword audit (0 hits for *decluster*, *peak-over-threshold*, *event definition*, *extreme event*); interpretation is bounded to this v1 text |
| **Generative methods** | Not the TimeGAN/diffusion/flow family benchmark. A custom **controllable stochastic generator** with four channel archetypes: Seasonal-Trend (Fourier seasonality + trend + AR residual), Non-stationary Regime (Markov-switching AR + stochastic trend), Long Memory (ARFIMA/fBm), Volatility Events (GARCH(1,1) + Hawkes spikes). Dirichlet variance allocation, scalar difficulty `d`, optional cross-channel mixing. Contributions include this generator. | VERIFIED, §3.1–3.2 and Contribution 1 |
| **Fidelity metrics** | **None.** No KS, Wasserstein, MMD, spectral, peak/timing, diversity or other generator-fidelity score and no fidelity–utility correlation. The only “fidelity” occurrence in the PDF is a paper title in References (DoppelGANger). Generator choice is assessed by downstream MSE only. | VERIFIED, §3–5 and keyword audit |
| **Utility metrics** | Primary **MSE** on the untouched real test set; MAE is named as recorded/reported in Group 1 and the released CSV, but the results and figures discussed are MSE. Improvement defined as `(MSE_base − MSE_aug)/MSE_base × 100%`, so positive is better. Per-run seed results, aggregate percentages of trials, mean relative changes. | VERIFIED, §4.3, §5, Appendix F |
| **Dose/ratio evidence** | Yes, explicitly. `r_synth` is synthetic count as a multiple of **pre-sparsity** real training-set size. Group 3 (`s=1`): `r∈{0.25,0.5,1.0}` across 7 datasets, 630 runs. Group 4 (`s∈{0.10,0.25}`, `r∈{0.5,1,2}`) on 4 datasets, 720 runs. Increasing ratio gives marginal gains for receptive architectures and deeper penalties for non-receptive ones (§5.2). This is a **quantity-ratio sweep, not equal-optimizer-step/equal-window budget matching against non-generative controls**: adding synthetic samples enlarges the training set relative to real-only. Sparsity keeps validation/test fixed. | VERIFIED, §3.3, §4.4/Table 3, §5.2; distinction from TideTail is methodological, not a claim that no fairness control exists |
| **Low-resource evidence** | Yes. TimesNet at 10% Weather, H=336, augmented MSE 0.2841 vs full-data real-only 0.2850; at 25% sparsity 0.2814. Augmentation beats the sparse no-augmentation baseline in **4/16** TimesNet and **3/16** iTransformer dataset/sparsity combinations (abstract's “4 of 16” is specifically TimesNet). The best augmented ratio in Fig. 2 is selected over the sweep. | VERIFIED, §5.3 |
| **Validation-driven selection** | **No deployable validation-selected augmentation policy or regret audit.** Validation/test sets are real; validation is used in the ordinary training protocol, but no candidate policy is chosen by validation error and then compared with a test oracle. Appendix E explicitly says its **“best ratio” column is an oracle summary over tested ratios, not a deployment-time selection rule**. Recommendations are post-hoc: use channel-mixing architectures, ST bundle, gradual annealing. | VERIFIED, §4.3, §5.3–5.4, Appendix E |
| **Statistical methodology** | Three seeds (2021–2023), two horizons; seed-averaged MSE. Baseline stability summarized by median coefficient of variation 0.40% and median SD 0.0013. Figure 1 error bars are ±1 SD **across dataset/horizon pairs (11–13 available)**, not uncertainty across seeds or event units. **No confidence intervals for augmentation effects, paired tests, p-values, multiple-testing correction, hierarchical model, or independent unit-of-analysis argument.** Counts such as 67%, 26/39 and 27/38 are descriptive trial proportions; cells share datasets/seeds and are not presented as independent trials. | VERIFIED, §4.3, §5 and Fig. 1 caption; PDF audit found 0 “confidence interval,” 0 “multiple testing,” 0 “Bonferroni” |
| **Scale / reproducibility** | 4,218 runs, nine groups, five architectures, four synthetic signals, seven datasets; groups: baseline 210, sparsity 630, augmentation 630, low-resource 720, difficulty 480, bundle 480, curriculum 480, latent factor 480, cache 108. Appendix F says the run-level CSV (MSE, MAE, training time, etc.) is released. | VERIFIED, §4.4/Table 3, Appendix F |
| **Conclusions** | Effects are architecture-conditional: TimesNet improves in 26/39 Group-3 combinations (67%), iTransformer 27/38 (71%); DLinear improves in 7% overall by its summary (exact denominators differ across statements). At `r=1`, mean changes are TimesNet +2.3%, iTransformer +1.6%, SegRNN −6.2%, PatchTST −8.1%, DLinear −19.2%. Averaged over architectures/configurations, augmentation hurts in **67% of trials**. ST is least harmful in ablations; hard curriculum switch adds **+23.6% MSE over static mixing** (“+24% degradation”); gradual synth→real is about neutral (+0.9%). Limitations explicitly exclude heavy-tail/regime-shift domains, probabilistic forecasts and OOD stress tests. | VERIFIED, abstract, §5.2–5.4, §6–7 |

### 2.3 What this means for novelty

The wave-3.4 summary (“augmentation hurts in 67% of trials averaged across architectures, with channel-mixing benefit and channel-independent degradation”) is **accurate**. However, two nuances matter for the rebuttal:

- The paper's own conclusion rejects a universal “synthetic data hurts” reading: within its receptive architecture class it generally helps.
- Its “best ratio” and best low-resource points are **oracle/post-hoc summaries**, so they must not be cited as evidence that a validation-selected policy succeeds.

---

## 3. Row-by-row comparison: 2605.06032 vs TideTail

TideTail facts below were checked in `main.tex`, §§1, 3–8 and 10 and in the wave-3.5 audit JSON. “TideTail only” means absent from 2605.06032 v1, not necessarily absent from all literature.

| Dimension | 2605.06032 (Cazaux et al.) | TideTail | Residual distinct contribution |
|---|---|---|---|
| **Research question** | Does synthetic augmentation help generic point forecasting as a function of architecture, resource level, generator archetype, difficulty, curriculum and cross-channel structure? | RQ1–RQ4: event-resolved benefit; regional/architecture/severity heterogeneity; whether fidelity ranks utility; whether validation selection avoids harm. | **Different inferential target:** scientific event forecasting and selection reliability vs broad benchmark of training recipes. The general “when does augmentation help?” question is shared and cannot be claimed as new. |
| **Data domain** | ETT, Weather, Electricity, Traffic; generic long-term benchmarks, mostly stable/trend-dominated. | Five coastal regions; hourly non-tidal residual; 96 h→72 h; ERA5 conditioning and regional gauge records. | **New setting/domain**, with the important qualification that Iwamoto & Takagawa (2026) already do physics-based TC/surge augmentation and Dainelli et al. (2026) generate ETC fields. |
| **Event definition / unit** | None; evaluation over all held-out windows and aggregate MSE. | POT clusters (annual q95, 168 h declustering) union canonical TC tracks; 180 window-eligible 2022–24 EP-0 units; severity strata; regional units not globally independent storms. | **Clearly distinct.** None of the 10 requested prior works provides this exact event-unit augmentation contrast protocol. |
| **Generative methodology** | Four hand-built stochastic bundle processes, difficulty/Dirichlet controls, latent cross-channel mixing; no learned deep generative model comparison. | Seven conditional configurations across FM, tail-aware FM, CVAE, TimeGrad, DDPM, WGAN-GP and Diffusion-TS; frozen checkpoints; two generator seeds; no architecture novelty claimed. | **Different instruments**, but TideTail's contribution is evaluation, not generation. 2605.06032 itself also contributes a generator, so “we compare generators” is not a novelty claim. |
| **Fidelity metrics** | None. | 15 fidelity summaries = five metrics (scale ratio, W1, q95 exceedance ratio, peak KS, peak timing MAE) × background/moderate/extreme strata; 70 checkpoints; numerical compatibility kept separate from scientific fidelity; event-level fidelity underpowered. | **Clearly distinct within this comparison.** TideTail's tail-stratified gates and checkpoint audit remain its own; the *general* fidelity≠utility principle is anticipated by Hansen et al., Ravuri & Vinyals and Wu et al. |
| **Utility metrics** | Test MSE (primary), MAE recorded; horizon 96/336; aggregate and per-dataset tables; no event endpoints. | EP-0 event-span unit MAE primary plus EP-1A pre-onset, EP-2 at-peak, EP-3 all-window; paired deltas in metres and relative percentages; stronger ridge/LightGBM/persistence baselines. | **Distinct endpoint layer**, although aggregate forecast utility is of course standard. |
| **Dose-response evidence** | `r_synth` 0.25–1, low-resource 0.5–2; sparsity 0.10/0.25/0.50; reports ratio interactions and marginal gains/harm. | Original regional arms use ratio 0.25; matched five-strategy comparison fixes exactly +25% windows and 8,000 optimizer steps. Wave-3.5 exploratory audit covers FM ratios 0.10/0.25/0.50 across 120 pairs; three levels, four correlated runs per cell, no independent dose randomization or monotonicity significance claim; non-generative controls exist only at 0.25. | **2605.06032 has the broader formal ratio sweep.** TideTail's residual distinction is *content-vs-quantity matching* and paired event endpoints, not having a dose curve. Avoid “first dose-response” wording. |
| **Validation-driven selection** | No selection rule; “best ratio” explicitly oracle/post-hoc. | Pre-declared 2021 all-window-MAE policy per region×downstream seed; compared with test best; regret over 10 cells; ≤2.4 mm in 9/10, Gulf Coast ds42 +17 mm; descriptive only, no CIs; oracle winner's-curse caveat. | **Clearly distinct** as an empirical regret audit for augmentation policies. General validation-selection fallibility is anticipated by Cawley & Talbot, and validation-bilevel augmentation by Hou et al. |
| **Statistical methodology** | 3 seeds; means/percentages; SD across dataset–horizon pairs; no effect CIs/tests/multiplicity or event-unit analysis. | Paired event-unit sign-flip permutation tests, unit-bootstrap and storm-group cluster-block sensitivity; five declared families with Bonferroni/Holm; severity correlations; explicit small-n/inconclusive rules; regret descriptive. | **Distinct inferential discipline**, but execution limitations must be stated honestly: only five regions for rank associations, pseudo-replication in fidelity vectors (2 distinct per region×generator seed), 6–15 events per selection cell, too few clusters in Thames, and a retrospective test partially used in earlier exploration. |
| **Regional / architecture dependence** | Strong architecture dependence; dataset dependence noted; no regions or physical covariates. | Five regions × GRU/TCN; 12/20 contrasts survive Bonferroni (6 improve, 6 worsen) under primary grouping; all 4 SE Australia cells improve, all 4 Thames worsen; architecture interactions; no causal physical attribution. | **Partially anticipated phenomenon.** “Effects are conditional and can be harmful; architecture matters” must be credited to Cazaux et al. The regional sign census and within-region physical setting remain distinctive. |
| **Budget / controls** | Real-only, sparsity and mixed/curriculum modes; synthetic amount varies by ratio; no uniform duplication, extreme oversampling or history-noise matched controls and no fixed-step equal-optimization contract. | S0 real-only, S1u25 uniform duplication, S1e25 extreme oversampling, S2n25 history noise, S3fm25 FM; all add exactly 25% windows, fixed 8k steps; 50 cells. | **Distinct and important.** This directly addresses content versus quantity/extreme emphasis. Note the matched study is GRU-only, one FM generator seed; do not generalize it to both architectures/all generators. |
| **Remaining defensible contribution** | — | — | Not “synthetic augmentation can hurt,” not “fidelity does not imply utility,” not “validation selection can overfit,” and not generative modeling of storms. The defensible residue is the **combined event-resolved, paired-inference, budget-matched, two-sided fidelity/utility and validation-regret evaluation in coastal extreme forecasting**, with preserved negative/inconclusive results and explicit limits. |

---

## 4. Verification of the other nine missing citations

**Counting convention:** the nine rows besides 2605.06032 in `NOVELTY_MATRIX.md` §“Missing citations” (items 2–10). All nine underlying publications are real and verified. One row has the wrong first author; two metadata/description nuances require correction. Exact BibTeX is in `VERIFIED_REFERENCES.bib`.

### 4.1 NeurIPS 2023 D&B tabular benchmark — VERIFIED

- **Citation:** Lasse Hansen, Nabeel Seedat, Mihaela van der Schaar, Andrija Petrovic. **“Reimagining Synthetic Tabular Data Generation through Data-Centric AI: A Comprehensive Benchmark.”** *Advances in Neural Information Processing Systems 36 (NeurIPS 2023), Datasets and Benchmarks Track*, pp. 33781–33823.
- **Identifiers:** arXiv:2310.16981; proceedings hash `6aa9a05b929fb08ff46a58cab6cf860d`; DOI **10.52202/075280-1466** (Crossref/proceedings record; the NeurIPS page itself lists this DOI).
- **Sources opened:** <https://proceedings.neurips.cc/paper_files/paper/2023/hash/6aa9a05b929fb08ff46a58cab6cf860d-Abstract-Datasets_and_Benchmarks.html>; full PDF <https://proceedings.neurips.cc/paper_files/paper/2023/file/6aa9a05b929fb08ff46a58cab6cf860d-Paper-Datasets_and_Benchmarks.pdf>; arXiv record.
- **What it establishes:** benchmarks five tabular generative models on 11 datasets and explicitly concludes (§5/Conclusion) that **“Statistical fidelity is insufficient for evaluating generative models”**; the worst downstream performer (a Bayesian network) has the highest inverse-KL fidelity, while data-profile measures better reflect classification/model-selection/feature-selection utility. This is a direct antecedent for TideTail's C2, in tabular classification rather than physical time-series forecasting.

### 4.2 “Shmelkov CAS NeurIPS 2019” — MISATTRIBUTED; CAS itself VERIFIED

- **Correct CAS citation:** **Suman Ravuri and Oriol Vinyals.** “Classification Accuracy Score for Conditional Generative Models.” *Advances in Neural Information Processing Systems 32 (NeurIPS 2019)*.
- **Identifier/source:** proceedings page <https://papers.nips.cc/paper/9393-classification-accuracy-score-for-conditional-generative-models>; PDF actually opened at the legacy URL <http://papers.neurips.cc/paper/9393-classification-accuracy-score-for-conditional-generative-models.pdf>. No DOI needed; arXiv version was not relied upon.
- **What it establishes:** CAS trains a classifier on only class-conditional synthetic samples and tests on real images; reports large losses relative to real training and states that **neither IS nor FID nor combinations thereof are predictive of CAS**, and that they are not useful for evaluating non-GAN models. It is an image-classification antecedent of fidelity–task dissociation.
- **Separate Shmelkov paper — VERIFIED:** Konstantin Shmelkov, Cordelia Schmid, Karteek Alahari. **“How Good Is My GAN?”** *Computer Vision — ECCV 2018*, LNCS, pp. **218–234**; **arXiv:1807.09499**, DOI **10.1007/978-3-030-01216-8_14**. Sources: <https://arxiv.org/abs/1807.09499> and doi.org/Crossref content negotiation for the DOI. It introduces **GAN-train/GAN-test** approximations of recall/diversity and precision/quality; it does **not** introduce CAS and does **not** report the quoted IS/FID–CAS result. **Action: cite Ravuri & Vinyals for that claim; cite Shmelkov et al. only for GAN-train/GAN-test.**

### 4.3 Cawley & Talbot 2010 — VERIFIED

- **Citation:** Gavin C. Cawley and Nicola L. C. Talbot. **“On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation.”** *Journal of Machine Learning Research* **11**(70):2079–2107, 2010.
- **Identifier/source:** JMLR article and official BibTeX: <https://www.jmlr.org/papers/v11/cawley10a.html>, <https://www.jmlr.org/papers/v11/cawley10a.bib>. Stable URL `https://jmlr.org/papers/v11/cawley10a.html`.
- **DOI warning:** I could **not** verify a DOI. Guessed forms `10.1162/JMLR.2010.11.70.2079` and lowercase resolved to “DOI Not Found” on doi.org. **Do not add that DOI.**
- **What it establishes:** low-variance model-selection criteria matter because optimizing a noisy finite-sample selection criterion can overfit the selection process, causing substantial performance loss and biased subsequent evaluation. Directly relevant to TideTail RQ4 and its test-oracle regret/winner's-curse interpretation; not a study of generative augmentation.

### 4.4 Scientific Reports 2026 physics-based TC/storm-surge augmentation — VERIFIED

- **Citation:** Takumu Iwamoto and Tomohiro Takagawa. **“Physics-based data augmentation to enhance deep learning performance in tropical cyclone and storm surge modelling.”** *Scientific Reports* **16**(1), article **28558**, published online **22 June 2026**.
- **DOI:** **10.1038/s41598-026-58153-2**.
- **Source opened:** <https://www.nature.com/articles/s41598-026-58153-2>; citation metadata and abstract read; Crossref/doi.org CSL confirms volume 16, issue 1, article 28558 and date.
- **What it establishes:** uses a numerical weather-prediction model to physically generate tropical cyclones beyond the reanalysis range, then fine-tunes a pretrained model to convert parametric-TC fields into NWP-like fields; in tests including compact intense TC Faxai and tide-gauge storm-surge hindcasts, fine-tuning improves wind and peak-surge capture and lowers surge RMSE. It is **close coastal-domain prior work**, but its target is TC forcing-field emulation/downscaling and surge hindcast RMSE, not event-resolved augmentation contrasts for a non-tidal-residual forecaster with matched budgets, fidelity–utility ranks or selection regret.

### 4.5 PG-GAN extratropical cyclones, AIES 2026 — VERIFIED

- **Citation:** Filippo Dainelli, Riccardo Taormina, Guido Ascenso, Enrico Scoccimarro, Matteo Giuliani, Andrea Castelletti. **“Synthetic Generation of Extratropical Cyclones’ Fields with Generative Adversarial Networks.”** *Artificial Intelligence for the Earth Systems* **5**(2), 2026; online 15 April 2026, print April 2026.
- **DOI:** **10.1175/AIES-D-25-0005.1**.
- **Source opened:** full article HTML via WebFetch at <https://journals.ametsoc.org/view/journals/aies/5/2/AIES-D-25-0005.1.xml> (title, authors, dates, abstract, introduction); doi.org content negotiation and Crossref confirm volume/issue/authors. Direct curl may receive 403, but the full text was accessible through the fetch tool.
- **What it establishes:** trains a progressive-growing GAN on ERA5 and historical tracks to generate North Atlantic ETC fields of MSL pressure, 10-m wind and rainfall, explicitly evaluating **diversity** (distinct event scenarios) and **fidelity** (realistic maps), with physical/structural inspection. It does **not** test whether adding generated fields improves a downstream surge or forecast model, and therefore does not answer TideTail's augmentation-utility question.

### 4.6 “A Pragmatic Note on Evaluating Generative Models,” arXiv:2502.17160 — VERIFIED, title/scope correction

- **Exact current title:** **“A Pragmatic Note on Evaluating Generative Models with Fréchet Inception Distance for Retinal Image Synthesis.”**
- **Authors:** Yuli Wu; Fucheng Liu; Rüveyda Yilmaz; Henning Konermann; Peter Walter; Johannes Stegmaier.
- **Versions/venue:** v1 submitted **24 February 2025**; v2 26 February 2025; **v3 20 February 2026**, comments “MIDL 2026” (the v3 HTML displays a MIDL 2026 full-paper template). arXiv:2502.17160; DOI 10.48550/arXiv.2502.17160.
- **Sources opened:** <https://arxiv.org/abs/2502.17160> and v3 HTML <https://arxiv.org/html/2502.17160v3>; results/discussion read.
- **What it establishes:** on color-fundus and OCT retinal synthesis, seven feature-distance metrics largely agree with one another but can fail to align with classification/segmentation utility; it reports non-significant and sometimes inverted/weak rank correlations and cautions that mechanisms are not identified. The wave-34 phrase “rarely align… often inverted or insignificant” is a fair paraphrase of its discussion, but it should not be generalized beyond the studied imaging tasks. It is not a time-series or FID-for-general-generative-models paper.

### 4.7 RTSGAN, ICDM 2021 — VERIFIED

- **Citation:** Hengzhi Pei, Kan Ren, Yuqing Yang, Chang Liu, Tao Qin, Dongsheng Li. **“Towards Generating Real-World Time Series Data.”** *2021 IEEE International Conference on Data Mining (ICDM)*, pp. **469–478**, 7–10 December 2021.
- **DOI:** **10.1109/ICDM51629.2021.00058**; arXiv:2111.08386.
- **Sources opened:** <https://arxiv.org/abs/2111.08386> (abstract, ICDM acceptance comment); doi.org/Crossref record via content negotiation (pages, DOI, date); IEEE document 9679006 resolves from the DOI.
- **What it establishes:** RTSGAN uses an encoder–decoder latent representation plus generation module and observation embedding/decoder to handle variable lengths and informative missingness in real-world time series; on four RTS datasets it improves synthetic-data utility for downstream classification and prediction relative to prior generators. It belongs in the generative time-series lineage and is an early task-utility evaluation, not a fidelity–utility dissociation study or an extreme-event augmentation audit.

### 4.8 TAUDiff, arXiv:2412.13627 — VERIFIED

- **Citation:** Rahul Sundar, Yucong Hu, Nishant Parashar, Antoine Blanchard, Boyko Dodov. **“TAUDiff: Highly efficient kilometer-scale downscaling using generative diffusion models.”** arXiv:2412.13627 [cs.LG], v1 **18 December 2024**, v2 **13 March 2025**. DOI 10.48550/arXiv.2412.13627.
- **Source opened:** <https://arxiv.org/abs/2412.13627>; v1/v2 history and abstract read.
- **What it establishes:** combines a deterministic spatio-temporal mean-field downscaler with a smaller correction diffusion model to recover fine-scale stochastic features for atmospheric wind velocity from coarse GCM output, targeting dynamical consistency, spectra and fast kilometer-scale simulation for extreme-event risk. It is **downscaling/emulation**, not augmentation of forecast training data and not an evaluation of downstream forecast skill. No peer-reviewed venue was verified; cite as a preprint unless another primary record is found.

### 4.9 MADAug, arXiv:2309.04747 — VERIFIED

- **Citation:** Chengkai Hou, Jieyu Zhang, Tianyi Zhou. **“When to Learn What: Model-Adaptive Data Augmentation Curriculum.”** *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV) 2023*, pp. **1717–1728**; arXiv:2309.04747 (v1 9 September 2023; v2 30 September 2023).
- **Identifier:** CVF open-access page <https://openaccess.thecvf.com/content/ICCV2023/html/Hou_When_to_Learn_What_Model-Adaptive_Data_Augmentation_Curriculum_ICCV_2023_paper.html>; arXiv DOI 10.48550/arXiv.2309.04747.
- **What it establishes:** MADAug jointly trains a policy network that chooses per-sample image augmentation operators over training stages; the policy is optimized by **bi-level minimization of validation-set loss** of a model trained on the augmented data, yielding an easy-to-hard curriculum. It is direct precedent for validation-driven augmentation-policy learning, but it is image classification, not a retrospective validation-versus-test-oracle regret analysis and not scientific forecasting.

### 4.10 Verification tally and failures

| Requested item | Result | Correction / limitation |
|---|---|---|
| arXiv:2605.06032 | **VERIFIED, full text** | v1 only; preprint; no fidelity/event/selection analysis |
| NeurIPS 2023 D&B tabular | **VERIFIED** | Exact title/pages/DOI now known |
| “Shmelkov CAS NeurIPS 2019” | **MISATTRIBUTED; underlying CAS VERIFIED** | CAS = **Ravuri & Vinyals**; Shmelkov et al. = separate ECCV 2018 GAN-train/test paper |
| Cawley & Talbot 2010 | **VERIFIED** | No DOI verified; use JMLR URL |
| Sci Rep 2026 physics augmentation | **VERIFIED** | Iwamoto & Takagawa; 16, article 28558; 22 June 2026 |
| PG-GAN AIES 2026 | **VERIFIED** | Dainelli et al.; 5(2); DOI 10.1175/AIES-D-25-0005.1 |
| Pragmatic Note 2502.17160 | **VERIFIED** | Retinal-FID title; current v3/MIDL 2026 |
| RTSGAN 2111.08386 | **VERIFIED** | ICDM 2021, pp. 469–478, DOI 10.1109/ICDM51629.2021.00058 |
| TAUDiff 2412.13627 | **VERIFIED** | v2 current; preprint; wind downscaling |
| MADAug 2309.04747 | **VERIFIED** | ICCV 2023, pp. 1717–1728 |

**Bottom line: 10/10 underlying publications resolved and verified; 9/10 rows are bibliographically usable with at most wording refinements; 1/10 requires author/citation correction.** No requested item was unresolvable, and no evidence was found that any of the nine non-2605 URLs was wholly fabricated. The prior review's “Shmelkov CAS” attribution was the only outright scholarly error.

---

## 5. Exact sentences to narrow, with proposed replacement English

The manuscript currently contains **no explicit “we are the first” sentence** (searched all `.tex` files for *first*, *novel*, *unprecedented*, *first systematic*, *first to*, *no prior*, *not previously*, *to our knowledge*). The priority risk is concentrated in two exclusionary related-work sentences and, secondarily, in contribution wording that could be read as claiming the general phenomenon. The following are recommendations only; no file was edited.

### 5.1 Highest priority — §2.2, lines 50–52

**Current:**

> What it largely does not establish is the question our setting poses: does a generatively “better” sample distribution improve downstream forecasting of extremes, or only the bulk?

**Why narrow:** 2605.06032 already asks whether synthetic augmentation improves downstream forecasting and shows architecture-dependent harm; Hansen et al., Ravuri & Vinyals and Wu et al. already test fidelity against task utility. “What it largely does not establish” can be defended only if “it” means the *named time-series generation-family literature*, but the sentence is too sweeping as written.

**Proposed replacement (credits prior work and states the residual gap):**

> Prior work has established that synthetic augmentation can help or hurt depending on model architecture, data regime and generator type (Cazaux et al., 2026), and that distributional fidelity need not predict downstream task utility in image and tabular settings (Ravuri and Vinyals, 2019; Hansen et al., 2023; Wu et al., 2026). The narrower question we examine is whether that fidelity–utility gap persists for conditional sequence generators evaluated on **declustered extreme coastal events**, with paired event-unit outcomes and an explicit real-only, budget-matched control family.

If space requires one sentence:

> Building on evidence that augmentation effects are architecture-dependent and that fidelity can diverge from task utility elsewhere (Cazaux et al., 2026; Hansen et al., 2023; Ravuri and Vinyals, 2019), we ask whether this divergence appears under event-resolved, budget-matched evaluation of extreme coastal forecasting.

### 5.2 Highest priority — §2.4, lines 69–77

**Current:**

> Prior generative-augmentation applications to geophysical forecasting typically report aggregate skill on held-out windows. What is missing, and what this paper contributes, is a controlled account of *when* generative augmentation helps extreme coastal forecasting at all: five contrasting regions, 180 independent event units, two downstream architectures, an exactly budget-matched five-strategy control set, a utility-driven selection rule with a quantified failure mode, and the fidelity-versus-utility gap quantified on both sides.

**Why narrow:** “What is missing” is a global literature-wide priority claim that the wave-3.4 searches cannot support, especially given Iwamoto & Takagawa (2026) and Dainelli et al. (2026). “180 independent event units” also overstates independence: §3 correctly says 180 region-specific test units and not globally independent storms.

**Proposed replacement:**

> Closest geophysical work has used physics-based augmentation for tropical-cyclone and storm-surge emulation (Iwamoto and Takagawa, 2026) and GAN generation of extratropical-cyclone fields evaluated for realism and diversity (Dainelli et al., 2026). Our study asks a different, narrower question: whether adding generated sequences to forecast **training data** changes event-resolved prediction skill. Its contribution is a controlled account for five coastal regions, using **180 region-specific, declustered event units** (not 180 globally independent storms), two downstream architectures, an exactly budget-matched five-strategy control set, a validation-selection regret diagnostic with a preserved failure, and paired measurement of generator fidelity and downstream utility. We do not claim that any individual component—mixed augmentation outcomes, fidelity–utility dissociation or validation-selection overfitting—is new.

### 5.3 §2.3, lines 54–62 — credit the actual lineage

**Current opening:**

> Evaluation of generative models has long distinguished sample quality from task value (Sajjadi et al., 2018; Heusel et al., 2017), yet augmentation studies typically select generators by fidelity scores alone…

**Problem:** the two cited image-metric papers do not by themselves establish the task-value dissociation; the stronger direct antecedents are missing. “Typically” is also a broad generalization requiring support.

**Proposed replacement:**

> Sample-quality and task-based evaluation have long been distinguished in generative modeling (Esteban et al., 2017; Ravuri and Vinyals, 2019; Sajjadi et al., 2018), and the finding that fidelity can be insufficient for downstream utility is documented for tabular data (Hansen et al., 2023) and retinal imaging (Wu et al., 2026), with related evidence for conditional image generation (Ravuri and Vinyals, 2019). Our contribution is therefore not the fidelity–utility distinction itself. It is the matched, two-sided measurement of a fixed generator chain and event-resolved forecast outcomes in five coastal regions, under one budget contract; even that measurement is descriptive and underpowered at the extreme-event stratum.

### 5.4 Introduction contribution 1, lines 56–62 — avoid implied precedence

No word “first” appears, but “An event-aware, budget-matched regional evaluation” could be read as claiming the evaluation *idea*. Add a boundary clause:

> This is an application and integration of existing event-verification and matched-control principles to coastal augmentation, not a claim that event-aware evaluation or budget matching is itself new. Across 20 pre-specified contrasts… [keep numbers unchanged].

### 5.5 Introduction contribution 3, lines 69–73 — qualify selection novelty

**Suggested addition after the existing sentence:**

> Validation-driven augmentation-policy learning is established in image classification (Hou et al., 2023), and optimistic bias in model selection is standard (Cawley and Talbot, 2010); our narrower object of study is the retrospective regret of a simple validation-only policy against a test-set oracle across region–seed cells.

### 5.6 Abstract/conclusion — no numerical change; add one positioning clause

The abstract and conclusion already say “The results do not establish a universally beneficial generator” and “The contribution is an event-aware, budget-matched evaluation…” These are defensible. To remove any residual priority ambiguity, append to the conclusion's contribution sentence:

> …an event-aware, budget-matched evaluation and a validation-driven analysis of when synthetic data should be used in a scientific forecasting pipeline, building on prior evidence of architecture-dependent augmentation effects and fidelity–utility divergence in generic time-series, image and tabular settings.

Do **not** replace “event-aware” with “first event-aware”; do not claim “first regional heterogeneity census,” “first dose-response,” “first validation-selected augmentation,” or “first fidelity–utility quantification.”

---

## 6. Priority-risk verdict in detail

### Does 2605.06032 anticipate TideTail's core claims?

| TideTail claim | Anticipated? | Reason / required response |
|---|---|---|
| Augmentation has mixed signs and can hurt; effects depend on architecture/region | **Phenomenon partially anticipated** | 2605.06032 reports 67% harmful trials overall, DLinear/PatchTST degradation and TimesNet/iTransformer gains across seven datasets. TideTail must present **regional sign heterogeneity and event-level effect sizes** as new evidence in a coastal extreme setting, not as the discovery that augmentation can hurt or that architecture moderates it. |
| Generative fidelity does not rank downstream utility | **Principle anticipated elsewhere; specific quantification not anticipated by 2605.06032** | 2605.06032 has no fidelity metrics. Hansen et al. and Ravuri & Vinyals already establish insufficiency; Wu et al. adds rank misalignment. TideTail's residual claim is the matched 60-association, event-stratified time-series analysis, whose own limitations (five regions, pseudo-replication) preclude a universal law. |
| Validation selection can fail; near-oracle in 9/10 cells | **Method mechanism anticipated; empirical regret result not anticipated** | Cawley & Talbot supply selection-bias theory and Hou et al. validation-driven policy learning. 2605.06032 explicitly labels best-ratio an oracle summary and has no deployable selector. TideTail may claim the **region–seed regret audit and Gulf failure as setting-specific evidence**, not selection fallibility itself. |
| Exact budget-matched comparison against duplication/oversampling/noise | **Not anticipated by 2605.06032** | Its ratio sweep changes synthetic volume and lacks these matched non-generative controls/fixed-step contract. TideTail's +25% content-versus-quantity comparison is a genuine methodological distinction, but currently GRU-only and single-FM-seed. |
| Event-resolved, declustered, severity-stratified coastal evaluation | **Not anticipated** | No events, tails, coastal data, paired event inference or severity endpoints in 2605.06032. Closest storm-domain work (Iwamoto & Takagawa; Dainelli et al.) also lacks this downstream augmentation design. **This is the strongest residual differentiator.** |
| Dose-response | **Not a priority point in TideTail's favor** | 2605.06032 sweeps 0.25–1 and 0.5–2 plus sparsity. TideTail's 0.10/0.25/0.50 audit is exploratory and not dose-randomized. Do not assert priority for dose-response. |

**Overall:** the preprint is a **must-cite concurrent/general-benchmark precedent**, not a fatal novelty collision. The strongest defensible positioning is:

> “We extend the emerging evidence that synthetic-data utility is conditional (Cazaux et al., 2026) to an event-resolved coastal prediction problem, and add the missing two-sided fidelity/utility and validation-regret audit under matched controls.”

Authors should avoid saying “extend” if no direct methodological lineage is intended; “complement” is safer:

> “Complementing the generic-benchmark evidence of Cazaux et al. (2026), we study…”

---

## 7. Caveats for the revision itself (not literature metadata)

These affect how strongly the residual contribution can be worded and were visible in the current artifacts:

1. The 60 rank associations use only five regions, and the wave-3.5 dose audit states that fidelity is constant within region×generator seed: **120 pairs carry only two distinct fidelity vectors per region**, so pair-level rank associations are pseudo-replicated. Call the map descriptive, as §7 already does; do not upgrade it to “60 independent tests.”
2. Selection regret has 6–15 event units per cell and no uncertainty interval; the oracle is winner's-curse optimistic. Keep “near-oracle” operationalized by the 2.4 mm threshold, not as general superiority.
3. The test period partially informed earlier exploratory waves; “retrospective test,” not confirmatory holdout, must remain in every positioning claim.
4. Cross-region storms are not globally independent; replace any shorthand “180 independent events” with “180 region-specific event units.”
5. Budget-matched controls and seed robustness have narrower coverage than the five-region/two-architecture main regional analysis. Do not let related-work language imply all controls were run in all cells.

---

## 8. Source log (all accessed 2026-12-10)

- 2605.06032 record: <https://arxiv.org/abs/2605.06032>; full text: <https://arxiv.org/html/2605.06032v1> and <https://arxiv.org/pdf/2605.06032v1>.
- Hansen et al.: <https://arxiv.org/abs/2310.16981>; <https://proceedings.neurips.cc/paper_files/paper/2023/hash/6aa9a05b929fb08ff46a58cab6cf860d-Abstract-Datasets_and_Benchmarks.html>; PDF `.../file/6aa9a05b929fb08ff46a58cab6cf860d-Paper-Datasets_and_Benchmarks.pdf`.
- Ravuri & Vinyals: <https://papers.nips.cc/paper/9393-classification-accuracy-score-for-conditional-generative-models>; <http://papers.neurips.cc/paper/9393-classification-accuracy-score-for-conditional-generative-models.pdf>.
- Shmelkov et al.: <https://arxiv.org/abs/1807.09499>.
- Cawley & Talbot: <https://www.jmlr.org/papers/v11/cawley10a.html>; official BibTeX <https://www.jmlr.org/papers/v11/cawley10a.bib>.
- Iwamoto & Takagawa: <https://www.nature.com/articles/s41598-026-58153-2>; DOI <https://doi.org/10.1038/s41598-026-58153-2>.
- Dainelli et al.: <https://journals.ametsoc.org/view/journals/aies/5/2/AIES-D-25-0005.1.xml>; DOI <https://doi.org/10.1175/AIES-D-25-0005.1>.
- Wu et al.: <https://arxiv.org/abs/2502.17160>; <https://arxiv.org/html/2502.17160v3>.
- Pei et al.: <https://arxiv.org/abs/2111.08386>; DOI <https://doi.org/10.1109/ICDM51629.2021.00058>.
- Sundar et al.: <https://arxiv.org/abs/2412.13627>.
- Hou et al.: <https://arxiv.org/abs/2309.04747>; <https://openaccess.thecvf.com/content/ICCV2023/html/Hou_When_to_Learn_What_Model-Adaptive_Data_Augmentation_Curriculum_ICCV_2023_paper.html>.
- TideTail artifacts: `paper/sections/{1-introduction,2-related-work,3-protocol,4-method,5-fidelity,6-regional-effects,7-matched-controls,8-selection-seed,9-discussion,10-conclusion}.tex`; `paper/main.tex`; `paper/review/wave35/DOSE_RESPONSE_RESULTS.json`; `paper/review/wave35/SELECTION_AUDIT_RESULTS.json`.

**Unverified/omitted:** no volume number for the Shmelkov ECCV LNCS entry is asserted (pages and DOI verified); no DOI for Cawley & Talbot is asserted; no peer-reviewed venue for 2605.06032 or TAUDiff is asserted. These omissions are deliberate, not missing research effort.
