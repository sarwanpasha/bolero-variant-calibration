# bolero-variant-calibration

Cell-state and context-aware calibration of sequence-to-function variant-effect scores on Bolero's public brain caQTL benchmark.

This project starts from [Bolero: a cell-state conditioned sequence model for context-specific gene regulation](https://arcinstitute.org/news/bolero) by Jingtian Zhou (Arc Institute, October 20, 2026) and the preprint [Predicting cell-state-specific gene regulation from DNA across species](https://doi.org/10.64898/2026.10.19.760026) (Liu et al., bioRxiv 2026). Bolero scores non-coding variants per cell state, and the preprint reports that Bolero predicts almost no effect for 76.5% of fine-mapped eQTLs, with predictability depending strongly on TSS distance, active chromatin marks, and genomic category. That motivates the question studied here: can raw sequence-to-function variant-effect scores be turned into well-calibrated causal probabilities that hold across cell states, annotation classes, and sequence context?

## Scope

- **Benchmark:** Bolero's exact public Zeng2024 adult human brain caQTL evaluation sets (Neuron and Glia), released in [arcinstitute/bolero-data](https://huggingface.co/datasets/arcinstitute/bolero-data). A variant is labeled causal when its SuSiE fine-mapping PIP is above 0.5.
- **Scores:** Bolero model weights are public ([arcinstitute/bolero-models](https://huggingface.co/arcinstitute/bolero-models)), but precomputed Bolero variant scores are not distributed and scoring requires 524 kb forward passes. The experiments here therefore use public precomputed sequence-to-function scores on the same variants: DeepMind Enformer 1000 Genomes PC20 scores and CADD v1.7 GRCh38 (including its RegSeq regulatory-sequence features), plus conservation, ENCODE chromatin, GC/CpG, and gnomAD annotations. These are substitutes for Bolero's own outputs, not Bolero scores.
- **Method portability:** the CS-CVC calibration layer only needs per-variant effect scores, so it can be applied directly to Bolero's native per-cell-state variant scores once they are computed.

## Method: CS-CVC

![CS-CVC pipeline](figures/architecture_flowchart.png)

1. **Sequence-to-function features.** Absolute Enformer PC0-PC19 (log-scaled), L1/L2/max aggregation, track-entropy and max/L2 concentration, absolute CADD RegSeq0-7, and CADD RawScore/PHRED.
2. **Cell-state and genomic conditioning.** Neuron/Glia indicator interacted with every feature, consequence class, Ensembl regulatory class, peak summit distance, TSS distance, ENCODE DNase and histone marks, ReMap TF overlap, phyloP/GERP conservation, GC, CpG, and gnomAD MAF.
3. **Ensemble logit.** A cell-state-conditioned regularized logistic model and a histogram gradient boosting model are combined as 0.55 logit(p_linear) + 0.45 logit(p_GBM).
4. **Hierarchical empirical-Bayes Beta calibration.** For stratum g = Tissue x Consequence:

   logit(p_cal) = (a0 + ag) + (b0 + bg) log p - (c0 + cg) log(1 - p)

   with L2 shrinkage of the stratum offsets (ag, bg, cg) toward the global Beta calibration curve. The calibrator is fit on inner chromosome-grouped out-of-fold training predictions.

## Evaluation protocol

- **Primary:** 5-fold chromosome-grouped cross-validation (GroupKFold by chromosome), so whole chromosomes are held out and no locus or LD block is shared between training and test.
- **Verification:** 22-fold leave-one-chromosome-out (LOCO) cross-validation.
- **Metrics:** AUROC, AUPRC, Brier score, negative log-likelihood (NLL), expected calibration error (ECE, 10 equal-width bins), and worst-group calibration bias |E[p] - E[y]| across cell type, consequence class, regulatory feature, and GC quartile.
- **Inference:** paired DeLong tests for AUROC and a chromosome-clustered paired bootstrap (B = 2,000).

## Results

### 5-fold chromosome-grouped CV (n = 3,383 variants; 1,767 Neuron, 1,616 Glia)

| Method | AUROC | AUPRC | Brier | NLL | ECE | Cell-type gap | Consequence gap | GC gap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Raw Enformer L2 | 0.6876 | 0.5897 | 0.2278 | 0.6682 | 0.0859 | 0.0242 | 0.0860 | 0.1137 |
| Raw Enformer max | 0.6842 | 0.5805 | 0.2353 | 0.6968 | 0.1147 | 0.0634 | 0.1197 | 0.1555 |
| Raw CADD v1.7 PHRED | 0.5554 | 0.5249 | 0.3329 | 1.2430 | 0.2908 | 0.3405 | 0.3392 | 0.4499 |
| Enformer L2 + global Platt | 0.6868 | 0.5892 | 0.2219 | 0.6328 | 0.0582 | 0.0238 | 0.0518 | 0.1554 |
| Enformer L2 + global isotonic | 0.6809 | 0.5751 | 0.2175 | 0.6240 | 0.0154 | 0.0182 | 0.0464 | 0.1247 |
| Enformer PC20 global ridge | 0.7184 | 0.6564 | 0.2124 | 0.6135 | 0.0262 | 0.0155 | 0.0785 | 0.1534 |
| Cell-state Enformer | 0.7144 | 0.6538 | 0.2133 | 0.6151 | 0.0346 | 0.0013 | 0.0841 | 0.1495 |
| Cell-state sequence-to-function | 0.7289 | 0.6768 | 0.2087 | 0.6050 | 0.0453 | 0.0013 | 0.0829 | 0.1406 |
| Context only (no sequence-to-function) | 0.7508 | 0.6645 | 0.2009 | 0.5839 | 0.0350 | 0.0019 | 0.0054 | 0.0490 |
| CS-CVC ensemble, uncalibrated | 0.8032 | 0.7485 | 0.1794 | 0.5304 | 0.0280 | 0.0015 | 0.0248 | 0.0256 |
| CS-CVC linear + hierarchical Beta | 0.7944 | 0.7371 | 0.1829 | 0.5412 | 0.0172 | 0.0020 | 0.0035 | 0.0520 |
| CS-CVC boosting + hierarchical Beta | 0.7910 | 0.7317 | 0.1841 | 0.5413 | 0.0162 | 0.0053 | 0.0166 | 0.0251 |
| **CS-CVC ensemble + hierarchical Beta** | **0.8028** | **0.7468** | **0.1792** | **0.5301** | **0.0208** | **0.0031** | **0.0083** | **0.0268** |

Chromosome-clustered bootstrap 95% CIs, CS-CVC ensemble + hierarchical Beta vs. Enformer L2 + global Platt:

| Metric | Enformer L2 + global Platt | CS-CVC ensemble + hierarchical Beta | Paired difference |
|---|---|---|---|
| AUROC | 0.6868 [0.6644, 0.7088] | 0.8028 [0.7892, 0.8148] | +0.1158 [+0.0977, +0.1345] |
| AUPRC | 0.5892 [0.5531, 0.6308] | 0.7468 [0.7204, 0.7726] | +0.1565 [+0.1310, +0.1809] |
| Brier | 0.2219 [0.2149, 0.2300] | 0.1792 [0.1734, 0.1859] | -0.0427 [-0.0488, -0.0371] |
| NLL | 0.6328 [0.6176, 0.6504] | 0.5301 [0.5156, 0.5469] | -0.1026 [-0.1168, -0.0895] |
| ECE | 0.0582 [0.0402, 0.0810] | 0.0208 [0.0164, 0.0416] | -0.0318 [-0.0528, -0.0086] |

Paired DeLong tests for AUROC, CS-CVC ensemble + hierarchical Beta vs.:

| Reference | Difference | z | p |
|---|---:|---:|---:|
| Raw Enformer L2 | +0.1153 | 13.87 | 9.1e-44 |
| Enformer L2 + global Platt | +0.1160 | 13.96 | 2.9e-44 |
| Enformer PC20 global ridge | +0.0845 | 11.82 | 2.9e-32 |
| Cell-state sequence-to-function | +0.0740 | 11.74 | 8.2e-32 |
| Context only | +0.0520 | 9.13 | 6.9e-20 |

![Reliability diagrams](figures/calibration_reliability.png)

![Ablations and subgroup calibration](figures/ablation_and_subgroups.png)

### 22-fold leave-one-chromosome-out verification

| Method | AUROC | AUPRC | Brier | NLL | ECE | Cell-type gap | Consequence gap |
|---|---:|---:|---:|---:|---:|---:|---:|
| Raw Enformer L2 | 0.6878 | 0.5902 | 0.2277 | 0.6696 | 0.0848 | 0.0241 | 0.0861 |
| Enformer L2 + global Platt | 0.6852 | 0.5872 | 0.2224 | 0.6339 | 0.0573 | 0.0234 | 0.0509 |
| Enformer PC20 global ridge | 0.7168 | 0.6550 | 0.2129 | 0.6142 | 0.0344 | 0.0141 | 0.0755 |
| Context only | 0.7514 | 0.6658 | 0.2007 | 0.5831 | 0.0390 | 0.0013 | 0.0030 |
| **CS-CVC ensemble + hierarchical Beta** | **0.8038** | **0.7484** | **0.1787** | **0.5288** | **0.0129** | **0.0026** | **0.0073** |

### Notes on interpretation

- Global isotonic calibration of the raw Enformer L2 score reaches a lower overall ECE (0.0154) than CS-CVC (0.0208), but it does not improve discrimination (AUROC 0.6809) and leaves larger subgroup gaps (consequence 0.0464, GC 0.1247).
- Much of the discrimination gain comes from genomic and epigenomic context: the context-only model reaches AUROC 0.7508. Adding sequence-to-function scores on top of context raises AUROC to 0.8028, and the DeLong test against context only is significant.
- Results cover two brain cell classes. Extending to Bolero's OneK1K immune-cell and GTEx tissue eQTL sets is future work.

## Quickstart

Requires Python 3.10+ and tabix (htslib) on the PATH.

```bash
git clone https://github.com/sarwanpasha/bolero-variant-calibration.git
cd bolero-variant-calibration
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python fetch_data.py        # downloads Zeng2024 caQTLs and annotates them (remote tabix; several minutes)
python run_benchmark.py     # 5-fold chromosome-grouped CV, 22-fold LOCO, significance tests, figures
python make_figures.py      # regenerate the 300 DPI figures from saved outputs
python -m pytest -q tests
```

## Repository layout

| Path | Contents |
|---|---|
| fetch_data.py | Downloads Bolero's Zeng2024 Neuron/Glia caQTL sets and annotates them with Enformer PC20, CADD v1.7, and gnomAD AF |
| run_benchmark.py | Baselines, ablations, CS-CVC, hierarchical Beta calibration, CV, DeLong and bootstrap tests |
| make_figures.py | Generates the three 300 DPI figures |
| results.json | All metrics, confidence intervals, and test statistics |
| RESULTS.md | Detailed results write-up |
| data/ | Benchmark inputs, the enriched variant table, and out-of-fold predictions |
| figures/ | Reliability, ablation/subgroup, and pipeline figures |
| tests/ | Pytest suite |

## Data sources

- Bolero data: https://huggingface.co/datasets/arcinstitute/bolero-data (MIT)
- Enformer variant scores: https://console.cloud.google.com/storage/browser/dm-enformer/variant-scores
- CADD v1.7: https://cadd.gs.washington.edu/
- MyVariant.info (hg19 coordinates and gnomAD allele frequencies): https://myvariant.info/

## Citation

Liu H, Mao S, Gallent T, Chen Y, Yan Z, Vogel I, Traunmuller L, Zhang R, Buenrostro JD, Zhou J, Greenberg ME. Predicting cell-state-specific gene regulation from DNA across species. bioRxiv (2026). https://doi.org/10.64898/2026.10.19.760026

## License

MIT License. Copyright (c) 2026 Sarwan Ali.
