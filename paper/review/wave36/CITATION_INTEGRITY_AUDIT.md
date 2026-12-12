# Wave 3.6 引文完整性审计

**日期：** 2026-12-13  
**范围：** 只读检查 `paper/main.tex`、`paper/sections/*.tex`、`paper/supplementary.tex`（并追踪其 `\input` 的 `review/wave35/SI_TABLES.tex`）以及 `paper/references.bib`。未检查 `main_anonymous.tex`、`main_identified.tex` 或打包副本。未修改任何论文或 BibTeX 文件。

## 总结

- **被引唯一键：51**；49 个引文命令实例（`\citep` 38、`\citet` 10、`\citealp` 1），展开多键引用后共 60 次键引用。
- **BibTeX 条目：51**；重复键 **0**；缺失键 **0**。
- **未引用条目：0**（信息性统计）。
- 所有 51 个键的首作者、年份/版本及题名均找到相应记录支持；未发现无法解析的 DOI/arXiv ID 或疑似虚构条目。

| 状态 | 数量 | 判定口径 |
|---|---:|---|
| `VERIFIED_DOI` | 26 | DOI 经 doi.org 内容协商返回 CSL 记录，题名与首作者匹配；其中 3 个 arXiv/DataCite DOI 按预印本计入下一项 |
| `PREPRINT_VERIFIED` | 19 | arXiv API 或 arXiv/DataCite 记录匹配；部分条目同时有会议/TMLR 证据 |
| `VERIFIED_TITLE_MATCH` | 6 | 无 DOI/arXiv 字段，经 NeurIPS、PMLR、JMLR 等官方页面匹配 |
| `METADATA_MISMATCH` | 0 | 未发现题名、首作者或所述年份/版本的实质冲突 |
| `UNVERIFIED` | 0 | — |

**限制：** 这是题名、首作者和年份/版本级别的 API/官方页面核验，**并不证明作者完整列表、卷期、页码、出版者等每一个 BibTeX 字段均完美无误**。下表的“匹配”不代表逐字段校对。

`W35` 指 [NOVELTY_REASSESSMENT.md](../wave35/NOVELTY_REASSESSMENT.md)（2026-12-10 的一手来源核验）。本审计仍重新检查了这些键的题名及可用 DOI/arXiv 记录。`horsburgh2007tidesurge` 未在该文件的 Wave 3.5 专节中找到，因此未借用其状态，而是在本次通过 DOI 核验。

## 逐条结果

| Key | 首作者 | BibTeX 年 | 状态 | 证据与观察 |
|---|---|---:|---|---|
| bajo2010storm | Bajo | 2010 | `VERIFIED_DOI` | [10.1016/j.ocemod.2009.12.007](https://doi.org/10.1016/j.ocemod.2009.12.007)；题名、首作者匹配，CSL 年 2010 |
| tiggeloven2021exploring | Tiggeloven | 2021 | `VERIFIED_DOI` | [10.1038/s41598-021-96674-0](https://doi.org/10.1038/s41598-021-96674-0)；题名、首作者匹配 |
| horsburgh2007tidesurge | Horsburgh | 2007 | `VERIFIED_DOI` | [10.1029/2006JC004033](https://doi.org/10.1029/2006JC004033)；题名、首作者匹配；本次独立核验 |
| bruneau2020estimation | Bruneau | 2020 | `VERIFIED_DOI` | [10.1088/1748-9326/ab89d6](https://doi.org/10.1088/1748-9326/ab89d6)；匹配 |
| irazoqui2022towards | Irazoqui Apecechea | 2023 | `VERIFIED_DOI` | [10.3389/fmars.2022.1091844](https://doi.org/10.3389/fmars.2022.1091844)；题名匹配，CSL 年 2023；仅键名保留 2022，不是年份字段错误 |
| coles2001introduction | Coles | 2001 | `VERIFIED_DOI` | [10.1007/978-1-4471-3675-0](https://doi.org/10.1007/978-1-4471-3675-0)；书名、首作者匹配 |
| davison1990models | Davison | 1990 | `VERIFIED_DOI` | [10.1111/j.2517-6161.1990.tb01796.x](https://doi.org/10.1111/j.2517-6161.1990.tb01796.x)；匹配 |
| ferro2003inference | Ferro | 2003 | `VERIFIED_DOI` | [10.1111/1467-9868.00401](https://doi.org/10.1111/1467-9868.00401)；匹配 |
| katz2002statistics | Katz | 2002 | `VERIFIED_DOI` | [10.1016/S0309-1708(02)00056-8](https://doi.org/10.1016/S0309-1708(02)00056-8)；匹配 |
| wen2021time | Wen | 2021 | `VERIFIED_DOI` | [10.24963/ijcai.2021/631](https://doi.org/10.24963/ijcai.2021/631)；匹配 |
| iwana2021empirical | Iwana | 2021 | `VERIFIED_DOI` | [10.1371/journal.pone.0254841](https://doi.org/10.1371/journal.pone.0254841)；匹配 |
| bergmeir2016bagging | Bergmeir | 2016 | `VERIFIED_DOI` | [10.1016/j.ijforecast.2015.07.002](https://doi.org/10.1016/j.ijforecast.2015.07.002)；题名仅在 BibTeX 中保留 `Box--Cox` 排版写法 |
| um2017data | Um | 2017 | `VERIFIED_DOI` | [10.1145/3136755.3136817](https://doi.org/10.1145/3136755.3136817)；匹配 |
| yoon2019timegan | Yoon | 2019 | `VERIFIED_TITLE_MATCH` | [NeurIPS 2019 官方页](https://proceedings.neurips.cc/paper_files/paper/2019/hash/c9efe5f26cd17ba6216bbe2a7d26d490-Abstract.html)；题名、作者匹配 |
| esteban2017realvalued | Esteban | 2017 | `PREPRINT_VERIFIED` | [arXiv:1706.02633](https://arxiv.org/abs/1706.02633)；题名、首作者匹配 |
| xu2020cotgan | Xu | 2020 | `PREPRINT_VERIFIED` | [arXiv:2006.08571](https://arxiv.org/abs/2006.08571)；题名、首作者匹配；BibTeX 注记另有 NeurIPS 2020 来源 |
| kingma2014autoencoding | Kingma | 2014 | `PREPRINT_VERIFIED` | [arXiv:1312.6114](https://arxiv.org/abs/1312.6114)；题名、首作者匹配；2014 为所述 ICLR 年，arXiv 首发为 2013 |
| fortuin2020gpvae | Fortuin | 2020 | `VERIFIED_TITLE_MATCH` | [PMLR v108: fortuin20a](https://proceedings.mlr.press/v108/fortuin20a.html)；题名、首作者匹配 |
| tashiro2021csdi | Tashiro | 2021 | `PREPRINT_VERIFIED` | [arXiv:2107.03502](https://arxiv.org/abs/2107.03502)；题名、首作者匹配；BibTeX 注记另有 NeurIPS 2021 来源 |
| rasul2021timegrad | Rasul | 2021 | `PREPRINT_VERIFIED` | [arXiv:2101.12072](https://arxiv.org/abs/2101.12072)；题名、首作者匹配；另有 PMLR v139 来源 |
| yuan2024diffusionts | Yuan | 2024 | `PREPRINT_VERIFIED` | [arXiv:2403.01742](https://arxiv.org/abs/2403.01742)；题名、首作者匹配；另有 ICLR 2024 来源 |
| alcaraz2023diffusion | López Alcaraz | 2023 | `PREPRINT_VERIFIED` | [arXiv:2208.09399](https://arxiv.org/abs/2208.09399)；题名、首作者匹配；2023 对应 TMLR 版本，arXiv 首发为 2022 |
| lipman2023flow | Lipman | 2023 | `PREPRINT_VERIFIED` | [arXiv:2210.02747](https://arxiv.org/abs/2210.02747)；题名、首作者匹配；2023 对应 ICLR |
| tong2024improving | Tong | 2024 | `PREPRINT_VERIFIED` | [arXiv:2302.00482](https://arxiv.org/abs/2302.00482)；题名、首作者匹配；2024 对应 TMLR 版本 |
| albergo2025stochastic | Albergo | 2025 | `VERIFIED_TITLE_MATCH` | [JMLR v26/23-1605](https://www.jmlr.org/papers/v26/23-1605.html)；题名、首作者匹配 |
| bilos2021neural | Biloš | 2021 | `PREPRINT_VERIFIED` | [arXiv:2110.13040](https://arxiv.org/abs/2110.13040)；题名、首作者匹配；另有 NeurIPS 2021 来源 |
| karniadakis2021physics | Karniadakis | 2021 | `VERIFIED_DOI` | [10.1038/s42254-021-00314-5](https://doi.org/10.1038/s42254-021-00314-5)；匹配 |
| reichstein2019deep | Reichstein | 2019 | `VERIFIED_DOI` | [10.1038/s41586-019-0912-1](https://doi.org/10.1038/s41586-019-0912-1)；匹配 |
| jia2019physics | Jia | 2019 | `VERIFIED_DOI` | [10.1137/1.9781611975673.63](https://doi.org/10.1137/1.9781611975673.63)；匹配 |
| willard2022integrating | Willard | 2022 | `VERIFIED_DOI` | [10.1145/3514228](https://doi.org/10.1145/3514228)；匹配 |
| gneiting2007strictly | Gneiting | 2007 | `VERIFIED_DOI` | [10.1198/016214506000001437](https://doi.org/10.1198/016214506000001437)；匹配 |
| roberts2008scale | Roberts | 2008 | `VERIFIED_DOI` | [10.1175/2007MWR2123.1](https://doi.org/10.1175/2007MWR2123.1)；匹配 |
| stephenson2008extreme | Stephenson | 2008 | `VERIFIED_DOI` | [10.1002/met.53](https://doi.org/10.1002/met.53)；匹配 |
| friederichs2012forecast | Friederichs | 2012 | `VERIFIED_DOI` | [10.1002/env.2176](https://doi.org/10.1002/env.2176)；匹配 |
| arjovsky2017wasserstein | Arjovsky | 2017 | `VERIFIED_TITLE_MATCH` | [PMLR v70: arjovsky17a](https://proceedings.mlr.press/v70/arjovsky17a.html)；题名、首作者匹配 |
| arjovsky2017towards | Arjovsky | 2017 | `PREPRINT_VERIFIED` | [arXiv:1701.04862](https://arxiv.org/abs/1701.04862)；题名、首作者匹配 |
| sajjadi2018assessing | Sajjadi | 2018 | `PREPRINT_VERIFIED` | [arXiv:1806.00035](https://arxiv.org/abs/1806.00035)；题名、首作者匹配；另有 NeurIPS 2018 来源 |
| heusel2017gans | Heusel | 2017 | `PREPRINT_VERIFIED` | [arXiv:1706.08500](https://arxiv.org/abs/1706.08500)；题名、首作者匹配；2017 对应 NeurIPS |
| ho2020denoising | Ho | 2020 | `PREPRINT_VERIFIED` | [arXiv:2006.11239](https://arxiv.org/abs/2006.11239)；匹配 |
| gulrajani2017wgangp | Gulrajani | 2017 | `PREPRINT_VERIFIED` | [arXiv:1704.00028](https://arxiv.org/abs/1704.00028)；匹配 |
| cazaux2026does | Cazaux | 2026 | `PREPRINT_VERIFIED` | [arXiv:2605.06032](https://arxiv.org/abs/2605.06032) / [DOI](https://doi.org/10.48550/arXiv.2605.06032)；匹配；W35 §2 已读全文核验 |
| hansen2023reimagining | Hansen | 2023 | `VERIFIED_DOI` | [10.52202/075280-1466](https://doi.org/10.52202/075280-1466)；匹配；W35 §4.1；[arXiv:2310.16981](https://arxiv.org/abs/2310.16981) |
| ravuri2019classification | Ravuri | 2019 | `VERIFIED_TITLE_MATCH` | [NeurIPS 2019 官方页](https://papers.nips.cc/paper/9393-classification-accuracy-score-for-conditional-generative-models)；匹配；W35 §4.2；键/题名一致，不是 Shmelkov 论文 |
| shmelkov2018good | Shmelkov | 2018 | `VERIFIED_DOI` | [10.1007/978-3-030-01216-8_14](https://doi.org/10.1007/978-3-030-01216-8_14)；匹配；W35 §4.2；[arXiv:1807.09499](https://arxiv.org/abs/1807.09499) |
| cawley2010overfitting | Cawley | 2010 | `VERIFIED_TITLE_MATCH` | [JMLR v11/cawley10a](https://www.jmlr.org/papers/v11/cawley10a.html)；匹配；W35 §4.3；未断言 DOI |
| iwamoto2026physics | Iwamoto | 2026 | `VERIFIED_DOI` | [10.1038/s41598-026-58153-2](https://doi.org/10.1038/s41598-026-58153-2)；匹配；W35 §4.4 |
| dainelli2026synthetic | Dainelli | 2026 | `VERIFIED_DOI` | [10.1175/AIES-D-25-0005.1](https://doi.org/10.1175/AIES-D-25-0005.1)；匹配；W35 §4.5 |
| wu2026pragmatic | Wu | 2026 | `PREPRINT_VERIFIED` | [arXiv:2502.17160v3](https://arxiv.org/abs/2502.17160) / [DOI](https://doi.org/10.48550/arXiv.2502.17160)；题名、首作者匹配；W35 §4.6。**版本年份口径：** DataCite `issued=2025`，arXiv v3 为 2026 且注记 MIDL 2026；BibTeX 的 2026 与 v3/会议口径一致，因此不计为实质错配 |
| pei2021rtsgan | Pei | 2021 | `VERIFIED_DOI` | [10.1109/ICDM51629.2021.00058](https://doi.org/10.1109/ICDM51629.2021.00058)；匹配；W35 §4.7；[arXiv:2111.08386](https://arxiv.org/abs/2111.08386) |
| sundar2024taudiff | Sundar | 2024 | `PREPRINT_VERIFIED` | [arXiv:2412.13627](https://arxiv.org/abs/2412.13627) / [DOI](https://doi.org/10.48550/arXiv.2412.13627)；匹配；W35 §4.8；v1 年 2024，v2 为 2025 |
| hou2023madaug | Hou | 2023 | `PREPRINT_VERIFIED` | [arXiv:2309.04747](https://arxiv.org/abs/2309.04747)；匹配；W35 §4.9 另有 [ICCV 2023 CVF 官方页](https://openaccess.thecvf.com/content/ICCV2023/html/Hou_When_to_Learn_What_Model-Adaptive_Data_Augmentation_Curriculum_ICCV_2023_paper.html) |

## 提交前处理优先级

1. **P0/P1 引文完整性阻塞项：无。** 没有缺失键、重复键、无法解析的 DOI/arXiv ID、未核验遗留条目或实质性题名/作者错配。
2. **P2（可选的一致性清理，不是当前阻塞项）：** 若投稿样式要求使用首次预印本年而非引用版本/会议年，应统一 `wu2026pragmatic` 的 2025/2026 口径，并同步键名与 `note`；不要在未确认所引版本前直接改年份。
3. **P3（仅命名习惯）：** `irazoqui2022towards` 的键名含 2022，而 `year=2023` 与 Crossref 一致；可保留现状，修改键名会增加不必要的差异。
