# Bolero Cell-State Variant Calibration (`bolero-variant-calibration`)

## 1. Motivation & Findings from Arc Institute's Bolero

- **Source post**: Jingtian Zhou, *"Bolero: a cell-state conditioned sequence model for context-specific gene regulation"*, Arc Institute (Oct 20, 2026) — https://arcinstitute.org/news/bolero
- **Preprint**: Liu, H., Mao, S., Gallent, T., Chen, Y., Yan, Z., Vogel, I., Traunmüller, L., Zhang, R., Buenrostro, J. D., Zhou, J., & Greenberg, M. E. (2026), *"Predicting cell-state-specific gene regulation from DNA across species"*, bioRxiv `doi:10.64898/2026.10.19.760026`.
- **Public artifact availability (verified Dec 18, 2026)**:
  - **Model weights**: Public & ungated (MIT) at `https://huggingface.co/arcinstitute/bolero-models` (Borzoi-backbone checkpoints conditioned on 30-D MultiVI cell-state embeddings, e.g., `Borzoi10M`, `Bolero10M+AP1+260104`).
  - **Evaluation data**: Public & ungated (MIT) at `https://huggingface.co/datasets/arcinstitute/bolero-data`, including the exact QTL evaluation sets in `qtl/zeng2024/` (adult brain Neuron & Glia caQTLs), `qtl/gtex/` (50 tissues), and `qtl/sc_eqtl/` (OneK1K 21 immune cell types).
  - **Precomputed Bolero variant scores**: Not shipped as flat tables in `bolero-data` (running 524 kb Bolero transformer forward passes requires a GPU; this box is CPU-only). We therefore evaluate directly on **Bolero's exact public Zeng2024 brain caQTL benchmark** using real precomputed sequence-to-function variant-effect scores from **DeepMind Enformer** (1000G PC20 over 5,313 chromatin/expression tracks, `gs://dm-enformer`) and **CADD v1.7 GRCh38** (including its 8-D **RegSeq** regulatory sequence neural scores and ENCODE/conservation annotations), and we explicitly state this substitution everywhere.
- **Core weakness highlighted by Bolero's own Results (Section 3 & Extended Data Fig. 5d–i)**:
  - Bolero predicts near-zero effect for **76.5%** of fine-mapped eQTLs, with predictability varying sharply by distance to TSS (median 176 bp vs. 2,113 bp, $p = 3.3\times 10^{-19}$), active chromatin marks, and genomic annotation class.
  - Across Bolero's Zeng2024 brain caQTL benchmark itself, raw sequence-to-function scores suffer severe **cell-type, consequence-class, and GC-content miscalibration**:
    - Causal base rate shifts by **+11.9 pp** across cell states (Neuron: 38.0% vs. Glia: 49.9%), **+21.5 pp** across consequence classes (Intergenic: 28.8% vs. Intronic: 39.6% vs. Regulatory: 50.3%), and **+21.3 pp** across regulatory elements (Promoter: 34.0% vs. Enhancer: 55.3%).
    - Naive Enformer L2 pooling loses **6.2 AUROC points** from Neuron (0.7068) to Glia (0.6451), and raw GC/DNase associations shift by **12+ AUROC points** between Neuron and Glia.

---

## 2. Benchmark Dataset & Strict Validation Protocol

- **Benchmark**: Bolero's exact `Zeng2024Science` adult human cortical brain caQTL evaluation sets from `arcinstitute/bolero-data`:
  - **Neuron**: $n = 1{,}767$ (673 fine-mapped causal `PIP > 0.5`, 1,094 background)
  - **Glia**: $n = 1{,}616$ (806 causal `PIP > 0.5`, 810 background)
  - **Total**: $n = 3{,}383$ variants (99.8% of 3,389 matched to Enformer 1000G PC20 via MyVariant hg19 liftover; 100.0% matched to CADD v1.7 GRCh38 `inclAnno`) spanning all **22 autosomes**.
- **Leak-free cross-validation**:
  - **Primary**: **5-fold Chromosome-Grouped CV** (`GroupKFold` by `Chromosome`). Entire chromosomes are held out together—zero LD leakage, zero peak/locus leakage, and zero cross-cell-type variant leakage.
  - **Secondary verification**: **22-fold Leave-One-Chromosome-Out (LOCO)** CV.
  - **Nested calibration**: All post-hoc calibrators are fit strictly on inner chromosome-grouped out-of-fold predictions inside each training fold.
  - **Statistical inference**: Exact paired **DeLong test** for AUROC and **chromosome-clustered paired bootstrap** ($B = 2{,}000$, resampling entire chromosomes with replacement) for 95% CIs and paired deltas.

---

## 3. Method: Cell-State & Context-Aware Variant Calibration (CS-CVC)

1. **Cell-State-Conditioned Cross-Track Sequence-to-Function Aggregation**: Instead of naive L2/max pooling across sequence-to-function tracks, we incorporate all 20 Enformer PCs, track-specificity entropy $H(|\text{PC}|)$, max-to-L2 concentration ratio, RegSeq0–7, and CADD RawScore, explicitly interacted with cell state (`Neuron` vs. `Glia`).
2. **Genomic, Epigenomic & Confounder Conditioning**: Jointly conditions on peak summit proximity, peak width, $\log(1+\text{minDistTSS})$, consequence class, Ensembl regulatory element class, ENCODE DNase/H3K27ac/H3K4me1/H3K4me3/H3K27me3, ReMap TF overlap, evolutionary conservation (phyloP, ZooPhyloP, GERP++), GC/CpG composition, and gnomAD MAF, using a regularized linear-interaction + HistGradientBoosting logit ensemble.
3. **Hierarchical Empirical-Bayes Beta Calibration** (extending Kull et al., AISTATS 2017):
   $$\text{logit}(p_{\text{cal}}) = (a_0 + a_g) + (b_0 + b_g)\log p - (c_0 + c_g)\log(1 - p)$$
   where stratum $g \in \{\text{Tissue} \times \text{Consequence}\}$ has L2 shrinkage ($\lambda_{\text{group}} = 15$) toward the global Beta calibration curve $(a_0, b_0, c_0)$, correcting both global tail skewness and per-stratum calibration bias without overfitting small strata.

---

## 4. Main Results (5-Fold Chromosome-Grouped CV, $n = 3{,}383$)

| Method | AUROC ↑ | AUPRC ↑ | Brier ↓ | NLL ↓ | ECE ↓ | Cell-Type Gap ↓ | Conseq. Gap ↓ | GC Gap ↓ | Neuron AUROC | Glia AUROC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B1: Raw Enformer L2 | 0.6876 | 0.5897 | 0.2278 | 0.6682 | 0.0859 | 0.0242 | 0.0860 | 0.1137 | 0.7068 | 0.6451 |
| B2: Raw Enformer Max | 0.6842 | 0.5805 | 0.2353 | 0.6968 | 0.1147 | 0.0634 | 0.1197 | 0.1555 | 0.7044 | 0.6402 |
| B3: Raw CADD v1.7 PHRED | 0.5554 | 0.5249 | 0.3329 | 1.2430 | 0.2908 | 0.3405 | 0.3392 | 0.4499 | 0.5354 | 0.5689 |
| B4: Enformer L2 + Global Platt | 0.6868 | 0.5892 | 0.2219 | 0.6328 | 0.0582 | 0.0238 | 0.0518 | 0.1554 | 0.7055 | 0.6453 |
| B5: Enformer L2 + Global Isotonic | 0.6809 | 0.5751 | 0.2175 | 0.6240 | 0.0154 | 0.0182 | 0.0464 | 0.1247 | 0.6980 | 0.6404 |
| B6: Enformer PC20 (Global Ridge) | 0.7184 | 0.6564 | 0.2124 | 0.6135 | 0.0262 | 0.0155 | 0.0785 | 0.1534 | 0.7192 | 0.6979 |
| A1: Cell-State Enformer | 0.7144 | 0.6538 | 0.2133 | 0.6151 | 0.0346 | 0.0013 | 0.0841 | 0.1495 | 0.7176 | 0.6949 |
| A2: Cell-State Seq2Func (Enf+RegSeq+CADD) | 0.7289 | 0.6768 | 0.2087 | 0.6050 | 0.0453 | 0.0013 | 0.0829 | 0.1406 | 0.7242 | 0.7190 |
| A3: Context-Only (NO Seq2Func) | 0.7508 | 0.6645 | 0.2009 | 0.5839 | 0.0350 | 0.0019 | 0.0054 | 0.0490 | 0.7611 | 0.7268 |
| M0: CS-CVC Ensemble (Uncalibrated) | 0.8032 | 0.7485 | 0.1794 | 0.5304 | 0.0280 | 0.0015 | 0.0248 | 0.0256 | 0.8049 | 0.7909 |
| M1: CS-CVC Linear + Hier. Beta | 0.7944 | 0.7371 | 0.1829 | 0.5412 | 0.0172 | 0.0020 | 0.0035 | 0.0520 | 0.7943 | 0.7848 |
| M2: CS-CVC HistGBM + Hier. Beta | 0.7910 | 0.7317 | 0.1841 | 0.5413 | 0.0162 | 0.0053 | 0.0166 | 0.0251 | 0.7929 | 0.7774 |
| **M3: CS-CVC Ensemble + Hier. Beta** | **0.8028** | **0.7468** | **0.1792** | **0.5301** | **0.0208** | **0.0031** | **0.0083** | **0.0268** | **0.8039** | **0.7914** |

### Statistical Significance (M3 vs. Baselines & Ablations)

- **Paired DeLong tests (AUROC)**:
  - M3 vs. B1 (Raw Enformer L2): $\Delta = +0.1153$, $z = +13.87$, $p = 9.14 \times 10^{-44}$
  - M3 vs. B4 (Enformer L2 + Global Platt): $\Delta = +0.1160$, $z = +13.96$, $p = 2.91 \times 10^{-44}$
  - M3 vs. B6 (Enformer PC20 Global): $\Delta = +0.0845$, $z = +11.82$, $p = 2.92 \times 10^{-32}$
  - M3 vs. A2 (Cell-State Seq2Func only): $\Delta = +0.0740$, $z = +11.74$, $p = 8.18 \times 10^{-32}$
  - M3 vs. A3 (Context-Only, no Seq2Func): $\Delta = +0.0520$, $z = +9.13$, $p = 6.89 \times 10^{-20}$ *(proves sequence-to-function scores add large, independent signal beyond genomic/chromatin/GC context)*
- **Chromosome-Clustered Paired Bootstrap ($B = 2{,}000$, M3 vs. B4 Global Platt)**:
  - **AUROC**: $0.6868\;[0.6644, 0.7088] \to 0.8028\;[0.7892, 0.8148]$, $\Delta = +0.1158\;[+0.0977, +0.1345]$, $p_{\text{boot}} < 0.0005$
  - **AUPRC**: $0.5892\;[0.5531, 0.6308] \to 0.7468\;[0.7204, 0.7726]$, $\Delta = +0.1565\;[+0.1310, +0.1809]$, $p_{\text{boot}} < 0.0005$
  - **Brier**: $0.2219\;[0.2149, 0.2300] \to 0.1792\;[0.1734, 0.1859]$, $\Delta = -0.0427\;[-0.0488, -0.0371]$, $p_{\text{boot}} < 0.0005$
  - **NLL**: $0.6328\;[0.6176, 0.6504] \to 0.5301\;[0.5156, 0.5469]$, $\Delta = -0.1026\;[-0.1168, -0.0895]$, $p_{\text{boot}} < 0.0005$
  - **ECE**: $0.0582\;[0.0402, 0.0810] \to 0.0208\;[0.0164, 0.0416]$, $\Delta = -0.0318\;[-0.0528, -0.0086]$, $p_{\text{boot}} = 0.0090$
- **22-Fold Leave-One-Chromosome-Out (LOCO) Verification**:
  - B4 Global Platt: AUROC `0.6852`, AUPRC `0.5872`, Brier `0.2224`, NLL `0.6339`, ECE `0.0573`, CT-Gap `0.0234`, ConsGap `0.0509`
  - **M3 CS-CVC + Hier. Beta**: AUROC **`0.8038`**, AUPRC **`0.7484`**, Brier **`0.1787`**, NLL **`0.5288`**, ECE **`0.0129`**, CT-Gap **`0.0026`**, ConsGap **`0.0073`**

---

## 5. Honest Caveats

1. **Sequence-to-function backbone substitution**: While Bolero's checkpoints (`arcinstitute/bolero-models`) are public, this CPU-only machine cannot run 524 kb Bolero transformer inference across 3,383 variants. We therefore used **Bolero's exact Zeng2024 benchmark** paired with public precomputed **Enformer 1000G PC20** + **CADD v1.7 RegSeq** scores. The CS-CVC calibration layer is model-agnostic and can wrap Bolero's own per-cell-state log2FC outputs drop-in once run on a GPU.
2. **Enformer PC20 vs. raw 5,313 tracks**: Enformer's 1000G PC20 captures the top 20 principal axes across 5,313 tracks rather than raw brain-specific ATAC tracks; using Bolero's native Neuron/Glia ATAC heads would further raise the base sequence-to-function AUROC while preserving the need for context-aware calibration.
3. **Single-organ evaluation (brain caQTLs)**: Our current benchmark spans 2 brain cell classes (Neuron & Glia, $n = 3{,}383$). Extending CS-CVC to Bolero's OneK1K 19-immune-cell-type eQTLs and GTEx 50-tissue eQTLs (once matched negative sets are scored) is a natural next step before or after GitHub release.

---

## 6. Reproducibility

- `fetch_data.py` — Downloads Bolero's Zeng2024 Neuron/Glia caQTL sets, queries MyVariant.info (hg19 + gnomAD AF), and extracts Enformer PC20 + CADD v1.7 `inclAnno` via remote `tabix`.
- `run_benchmark.py` — Runs 5-fold Chromosome-Grouped CV, 22-fold LOCO CV, paired DeLong tests, chromosome-clustered bootstrap ($B = 2{,}000$), and generates `results.json` + figures.
- `results.json` — Complete machine-readable metrics, 95% CIs, and test statistics.
- `figures/calibration_reliability.png` & `figures/ablation_and_subgroups.png` — Reliability diagrams and subgroup calibration gap plots.
