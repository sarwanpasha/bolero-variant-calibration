#!/usr/bin/env python3
"""
Bolero Cell-State Variant Calibration Benchmark (Zeng2024 Adult Brain caQTLs: Neuron + Glia)
Strict 5-fold Chromosome-Grouped Cross-Validation + 22-fold Leave-One-Chromosome-Out (LOCO) verification.
"""
import json
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "zeng2024_bolero_enriched.parquet"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Calibration & statistical metrics
# ---------------------------------------------------------------------------
def compute_ece(y_true, y_prob, n_bins=10, adaptive=False):
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 1e-7, 1 - 1e-7)
    n = len(y_true)
    if adaptive:
        edges = np.quantile(y_prob, np.linspace(0, 1, n_bins + 1))
        edges[0] = 0.0
        edges[-1] = 1.0 + 1e-9
    else:
        edges = np.linspace(0.0, 1.0 + 1e-9, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (y_prob >= edges[i]) & (y_prob < edges[i + 1])
        if mask.sum() == 0:
            continue
        ece += (mask.sum() / n) * abs(y_true[mask].mean() - y_prob[mask].mean())
    return float(ece)


def subgroup_calibration_summary(df, y_prob):
    y_true = df["label"].values
    y_prob = np.clip(y_prob, 1e-7, 1 - 1e-7)

    ct_gaps, ct_eces = {}, {}
    for ct, idx in df.groupby("Tissue").groups.items():
        ct_gaps[ct] = float(abs(y_prob[idx].mean() - y_true[idx].mean()))
        ct_eces[ct] = compute_ece(y_true[idx], y_prob[idx], n_bins=10)

    cons_gaps, cons_eces = {}, {}
    for c, idx in df.groupby("cons_group").groups.items():
        cons_gaps[c] = float(abs(y_prob[idx].mean() - y_true[idx].mean()))
        cons_eces[c] = compute_ece(y_true[idx], y_prob[idx], n_bins=8)

    reg_gaps = {}
    for r, idx in df.groupby("reg_group").groups.items():
        reg_gaps[r] = float(abs(y_prob[idx].mean() - y_true[idx].mean()))

    gc_gaps = {}
    for g, idx in df.groupby("gc_quartile", observed=False).groups.items():
        gc_gaps[str(g)] = float(abs(y_prob[idx].mean() - y_true[idx].mean()))

    return {
        "cell_type_mean_gap": float(np.mean(list(ct_gaps.values()))),
        "cell_type_max_gap": float(np.max(list(ct_gaps.values()))),
        "cell_type_mean_ece": float(np.mean(list(ct_eces.values()))),
        "cell_type_gaps": ct_gaps,
        "cell_type_eces": ct_eces,
        "cons_mean_gap": float(np.mean(list(cons_gaps.values()))),
        "cons_max_gap": float(np.max(list(cons_gaps.values()))),
        "cons_gaps": cons_gaps,
        "reg_max_gap": float(np.max(list(reg_gaps.values()))),
        "reg_gaps": reg_gaps,
        "gc_max_gap": float(np.max(list(gc_gaps.values()))),
        "gc_gaps": gc_gaps,
    }


def evaluate_predictions(df, y_prob):
    y_true = df["label"].values
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1 - 1e-6)
    res = {
        "auroc": float(roc_auc_score(y_true, y_prob)),
        "auprc": float(average_precision_score(y_true, y_prob)),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "nll": float(log_loss(y_true, y_prob)),
        "ece": compute_ece(y_true, y_prob, n_bins=10, adaptive=False),
        "aece": compute_ece(y_true, y_prob, n_bins=10, adaptive=True),
        "auroc_neuron": float(roc_auc_score(y_true[df["Tissue"] == "Neuron"], y_prob[df["Tissue"] == "Neuron"])),
        "auroc_glia": float(roc_auc_score(y_true[df["Tissue"] == "Glia"], y_prob[df["Tissue"] == "Glia"])),
        "auprc_neuron": float(average_precision_score(y_true[df["Tissue"] == "Neuron"], y_prob[df["Tissue"] == "Neuron"])),
        "auprc_glia": float(average_precision_score(y_true[df["Tissue"] == "Glia"], y_prob[df["Tissue"] == "Glia"])),
    }
    res.update(subgroup_calibration_summary(df, y_prob))
    return res


def delong_roc_test(y_true, pred1, pred2):
    y_true = np.asarray(y_true, dtype=int)
    pos = y_true == 1
    neg = y_true == 0
    m, n = pos.sum(), neg.sum()

    def structural(preds):
        x, y = preds[pos], preds[neg]
        diff = x[:, None] - y[None, :]
        psi = (diff > 0).astype(float) + 0.5 * (diff == 0).astype(float)
        v10 = psi.mean(axis=1)
        v01 = psi.mean(axis=0)
        return v10.mean(), v10, v01

    auc1, v10_1, v01_1 = structural(np.asarray(pred1, dtype=float))
    auc2, v10_2, v01_2 = structural(np.asarray(pred2, dtype=float))
    s = np.cov(np.vstack([v10_1, v10_2])) / m + np.cov(np.vstack([v01_1, v01_2])) / n
    var_diff = s[0, 0] + s[1, 1] - 2 * s[0, 1]
    if var_diff <= 0:
        return float(auc1 - auc2), 0.0, 1.0
    z = (auc1 - auc2) / math.sqrt(var_diff)
    return float(auc1 - auc2), float(z), float(2 * stats.norm.sf(abs(z)))


def chrom_cluster_bootstrap(df, preds_dict, ref_key, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    chroms = df["Chromosome"].unique()
    chrom_indices = {c: np.where(df["Chromosome"].values == c)[0] for c in chroms}
    y = df["label"].values
    metrics = ["auroc", "auprc", "brier", "nll", "ece"]
    boot_vals = {k: {m: [] for m in metrics} for k in preds_dict}
    deltas = {k: {m: [] for m in metrics} for k in preds_dict if k != ref_key}

    for _ in range(n_boot):
        sampled = rng.choice(chroms, size=len(chroms), replace=True)
        idx = np.concatenate([chrom_indices[c] for c in sampled])
        yb = y[idx]
        if yb.mean() == 0 or yb.mean() == 1:
            continue
        cur = {}
        for k, p in preds_dict.items():
            pb = np.clip(p[idx], 1e-6, 1 - 1e-6)
            cur[k] = {
                "auroc": roc_auc_score(yb, pb),
                "auprc": average_precision_score(yb, pb),
                "brier": brier_score_loss(yb, pb),
                "nll": log_loss(yb, pb),
                "ece": compute_ece(yb, pb, n_bins=10),
            }
            for m in metrics:
                boot_vals[k][m].append(cur[k][m])
        for k in deltas:
            for m in metrics:
                deltas[k][m].append(cur[k][m] - cur[ref_key][m])

    cis = {
        k: {m: [float(np.percentile(boot_vals[k][m], 2.5)), float(np.percentile(boot_vals[k][m], 97.5))] for m in metrics}
        for k in preds_dict
    }
    delta_stats = {}
    for k in deltas:
        delta_stats[k] = {}
        for m in metrics:
            arr = np.asarray(deltas[k][m])
            p_two = float(2 * min((arr <= 0).mean(), (arr >= 0).mean()))
            delta_stats[k][m] = {
                "mean_delta": float(arr.mean()),
                "ci95": [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))],
                "p_boot": p_two,
            }
    return cis, delta_stats


# ---------------------------------------------------------------------------
# Hierarchical Cell-State & Context-Aware Beta Calibrator (Kull et al., 2017)
# ---------------------------------------------------------------------------
class HierarchicalBetaCalibrator:
    """
    Hierarchical Empirical-Bayes Beta calibration across cell-state x consequence strata:
      logit(p_cal) = (a0 + a_g) + (b0 + b_g) * log(p) - (c0 + c_g) * log(1 - p)
    Shrinks group offsets (a_g, b_g, c_g) toward 0 with L2 penalty lam_group,
    and global slopes (b0, c0) toward 1 with gentle penalty lam_global.
    Strictly fit on inner cross-fitted training probabilities (zero leakage).
    """
    def __init__(self, lam_global=1e-2, lam_group=15.0):
        self.lam_global = lam_global
        self.lam_group = lam_group
        self.groups_ = None
        self.params_ = None

    def fit(self, probs, y, groups):
        p = np.clip(np.asarray(probs, dtype=float), 1e-6, 1 - 1e-6)
        lp = np.log(p)
        l1p = -np.log(1.0 - p)
        y = np.asarray(y, dtype=float)
        groups = np.asarray(groups)
        uniq = sorted(np.unique(groups).tolist())
        self.groups_ = {g: i for i, g in enumerate(uniq)}
        g_idx = np.array([self.groups_[g] for g in groups], dtype=int)
        G = len(uniq)

        # [a0, b0, c0, ag(G), bg(G), cg(G)]
        x0 = np.zeros(3 + 3 * G)
        x0[1] = 1.0
        x0[2] = 1.0

        def loss_and_grad(w):
            a0, b0, c0 = w[0], w[1], w[2]
            ag = w[3:3 + G]
            bg = w[3 + G:3 + 2 * G]
            cg = w[3 + 2 * G:3 + 3 * G]
            eta = (a0 + ag[g_idx]) + (b0 + bg[g_idx]) * lp + (c0 + cg[g_idx]) * l1p
            q = expit(eta)
            n = len(y)
            nll = -np.mean(y * np.log(np.clip(q, 1e-12, 1.0)) + (1 - y) * np.log(np.clip(1 - q, 1e-12, 1.0)))
            reg = (
                (self.lam_global / n) * (a0**2 + (b0 - 1.0)**2 + (c0 - 1.0)**2)
                + (self.lam_group / n) * (np.sum(ag**2) + np.sum(bg**2) + np.sum(cg**2))
            )
            diff = (q - y) / n
            grad = np.zeros_like(w)
            grad[0] = np.sum(diff) + 2 * (self.lam_global / n) * a0
            grad[1] = np.sum(diff * lp) + 2 * (self.lam_global / n) * (b0 - 1.0)
            grad[2] = np.sum(diff * l1p) + 2 * (self.lam_global / n) * (c0 - 1.0)
            np.add.at(grad[3:3 + G], g_idx, diff)
            grad[3:3 + G] += 2 * (self.lam_group / n) * ag
            np.add.at(grad[3 + G:3 + 2 * G], g_idx, diff * lp)
            grad[3 + G:3 + 2 * G] += 2 * (self.lam_group / n) * bg
            np.add.at(grad[3 + 2 * G:3 + 3 * G], g_idx, diff * l1p)
            grad[3 + 2 * G:3 + 3 * G] += 2 * (self.lam_group / n) * cg
            return nll + reg, grad

        res = minimize(loss_and_grad, x0, jac=True, method="L-BFGS-B")
        self.params_ = res.x
        return self

    def predict(self, probs, groups):
        p = np.clip(np.asarray(probs, dtype=float), 1e-6, 1 - 1e-6)
        lp = np.log(p)
        l1p = -np.log(1.0 - p)
        G = len(self.groups_)
        a0, b0, c0 = self.params_[0], self.params_[1], self.params_[2]
        ag = self.params_[3:3 + G]
        bg = self.params_[3 + G:3 + 2 * G]
        cg = self.params_[3 + 2 * G:3 + 3 * G]
        a_off = np.array([ag[self.groups_[g]] if g in self.groups_ else 0.0 for g in groups])
        b_off = np.array([bg[self.groups_[g]] if g in self.groups_ else 0.0 for g in groups])
        c_off = np.array([cg[self.groups_[g]] if g in self.groups_ else 0.0 for g in groups])
        eta = (a0 + a_off) + (b0 + b_off) * lp + (c0 + c_off) * l1p
        return expit(eta)


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------
def prepare_data():
    df = pd.read_parquet(DATA_PATH).dropna(subset=["PC0", "cadd_PHRED"]).reset_index(drop=True)
    enf_cols = [f"PC{i}" for i in range(20)]
    reg_cols = [f"cadd_RegSeq{i}" for i in range(8)]

    enf_abs = df[enf_cols].abs().values
    df["enf_l2"] = np.sqrt((enf_abs ** 2).sum(axis=1))
    df["enf_l1"] = enf_abs.sum(axis=1)
    df["enf_max"] = enf_abs.max(axis=1)
    p_enf = (enf_abs + 1e-8) / (enf_abs.sum(axis=1, keepdims=True) + 20e-8)
    df["enf_entropy"] = -(p_enf * np.log(p_enf)).sum(axis=1)
    df["enf_max_ratio"] = df["enf_max"] / (df["enf_l2"] + 1e-6)

    reg_vals = df[reg_cols].fillna(0.0).values
    df["reg_l2"] = np.sqrt((reg_vals ** 2).sum(axis=1))
    df["reg_max"] = np.abs(reg_vals).max(axis=1)

    df["cons_group"] = df["cadd_Consequence"].fillna("OTHER").map(
        lambda x: x if x in ("REGULATORY", "INTRONIC", "INTERGENIC") else "OTHER"
    )
    df["reg_group"] = df["cadd_EnsembleRegulatoryFeature"].map(
        lambda x: x if x in ("Enhancer", "Promoter", "CTCF Binding Site") else ("None" if pd.isna(x) or x == "NA" else "OtherReg")
    )
    df["gc_quartile"] = pd.qcut(df["cadd_GC"], 4, labels=["Q1", "Q2", "Q3", "Q4"])
    df["strata"] = df["Tissue"] + "|" + df["cons_group"]
    df["is_glia"] = (df["Tissue"] == "Glia").astype(float)

    df["log_minDistTSS"] = np.log1p(np.maximum(df["cadd_minDistTSS"].fillna(1e5), 0))
    df["log_peak_width"] = np.log1p(np.maximum(df["peak_width"], 0))
    for c in ["cadd_EncodeDNase-max", "cadd_EncodeH3K27ac-max", "cadd_EncodeH3K4me1-max",
              "cadd_EncodeH3K4me3-max", "cadd_EncodeH3K27me3-max", "cadd_RemapOverlapTF", "cadd_RemapOverlapCL"]:
        df[f"log_{c}"] = np.log1p(np.maximum(df[c].fillna(0.0), 0.0))
    df["af_missing"] = df["gnomad_af"].isna().astype(float)
    df["maf"] = np.minimum(df["gnomad_af"].fillna(0.2), 1.0 - df["gnomad_af"].fillna(0.2))

    enf_abs_cols = []
    for i in range(20):
        c = f"log_abs_PC{i}"
        df[c] = np.log1p(df[f"PC{i}"].abs())
        enf_abs_cols.append(c)
    reg_abs_cols = []
    for i in range(8):
        c = f"abs_RegSeq{i}"
        df[c] = df[f"cadd_RegSeq{i}"].fillna(0.0).abs()
        reg_abs_cols.append(c)

    feat_sets = {
        "enf_pc": enf_abs_cols + ["enf_l2", "enf_l1", "enf_max", "enf_entropy", "enf_max_ratio"],
        "seq2func": enf_abs_cols + reg_abs_cols + [
            "enf_l2", "enf_l1", "enf_max", "enf_entropy", "enf_max_ratio",
            "reg_l2", "reg_max", "cadd_RawScore", "cadd_PHRED",
        ],
        "context_num": [
            "is_glia", "peak_center_dist", "log_peak_width", "log_minDistTSS",
            "cadd_GC", "cadd_CpG", "cadd_mamPhyloP", "cadd_verPhyloP",
            "cadd_ZooPriPhyloP", "cadd_ZooVerPhyloP", "cadd_GerpS",
            "log_cadd_EncodeDNase-max", "log_cadd_EncodeH3K27ac-max",
            "log_cadd_EncodeH3K4me1-max", "log_cadd_EncodeH3K4me3-max",
            "log_cadd_EncodeH3K27me3-max", "log_cadd_RemapOverlapTF", "log_cadd_RemapOverlapCL",
            "maf", "af_missing",
        ],
        "context_cat": ["cons_group", "reg_group"],
    }
    return df, feat_sets


def build_design_matrix(df_tr, df_te, num_cols, cat_cols=None, interact_tissue=False):
    imp = SimpleImputer(strategy="median")
    scl = StandardScaler()
    Xtr_num = scl.fit_transform(imp.fit_transform(df_tr[num_cols]))
    Xte_num = scl.transform(imp.transform(df_te[num_cols]))
    parts_tr, parts_te = [Xtr_num], [Xte_num]
    if cat_cols:
        ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
        parts_tr.append(ohe.fit_transform(df_tr[cat_cols]))
        parts_te.append(ohe.transform(df_te[cat_cols]))
    if interact_tissue:
        g_tr = (df_tr["is_glia"].values * 2 - 1)[:, None]
        g_te = (df_te["is_glia"].values * 2 - 1)[:, None]
        parts_tr.append(Xtr_num * g_tr)
        parts_te.append(Xte_num * g_te)
    return np.hstack(parts_tr), np.hstack(parts_te)


def run_cv_suite(df, feat_sets, folds):
    y = df["label"].values
    n = len(df)
    oof = {
        "B1_raw_enformer_l2": np.zeros(n),
        "B2_raw_enformer_max": np.zeros(n),
        "B3_raw_cadd_phred": np.zeros(n),
        "B4_enformer_l2_platt": np.zeros(n),
        "B5_enformer_l2_isotonic": np.zeros(n),
        "B6_enformer_pc20_global": np.zeros(n),
        "A1_cs_enformer": np.zeros(n),
        "A2_cs_seq2func": np.zeros(n),
        "A3_context_only": np.zeros(n),
        "M0_cs_cvc_uncal_ens": np.zeros(n),
        "M1_cs_cvc_linear_hbeta": np.zeros(n),
        "M2_cs_cvc_gbm_hbeta": np.zeros(n),
        "M3_cs_cvc_ens_hbeta": np.zeros(n),
    }
    all_num = feat_sets["seq2func"] + feat_sets["context_num"]

    for fold_idx, (tr_idx, te_idx) in enumerate(folds):
        df_tr = df.iloc[tr_idx].reset_index(drop=True)
        df_te = df.iloc[te_idx].reset_index(drop=True)
        y_tr = y[tr_idx]

        # B1: Raw Enformer L2
        s_tr, s_te = np.log1p(df_tr["enf_l2"].values), np.log1p(df_te["enf_l2"].values)
        lo, hi = np.percentile(s_tr, 1), np.percentile(s_tr, 99)
        oof["B1_raw_enformer_l2"][te_idx] = np.clip((s_te - lo) / (hi - lo + 1e-8), 1e-4, 1 - 1e-4)

        # B2: Raw Enformer Max
        m_tr, m_te = np.log1p(df_tr["enf_max"].values), np.log1p(df_te["enf_max"].values)
        lo, hi = np.percentile(m_tr, 1), np.percentile(m_tr, 99)
        oof["B2_raw_enformer_max"][te_idx] = np.clip((m_te - lo) / (hi - lo + 1e-8), 1e-4, 1 - 1e-4)

        # B3: Raw CADD PHRED
        oof["B3_raw_cadd_phred"][te_idx] = np.clip(df_te["cadd_PHRED"].values / 30.0, 1e-4, 1 - 1e-4)

        # B4: Enformer L2 + Global Platt
        platt = LogisticRegression(C=10.0).fit(s_tr[:, None], y_tr)
        oof["B4_enformer_l2_platt"][te_idx] = platt.predict_proba(s_te[:, None])[:, 1]

        # B5: Enformer L2 + Global Isotonic
        iso = IsotonicRegression(out_of_bounds="clip").fit(s_tr, y_tr)
        oof["B5_enformer_l2_isotonic"][te_idx] = np.clip(iso.predict(s_te), 1e-4, 1 - 1e-4)

        # B6: Multi-track Enformer PC20 Global Ridge
        Xtr, Xte = build_design_matrix(df_tr, df_te, feat_sets["enf_pc"], interact_tissue=False)
        oof["B6_enformer_pc20_global"][te_idx] = LogisticRegression(C=0.2, max_iter=1000).fit(Xtr, y_tr).predict_proba(Xte)[:, 1]

        # A1: Cell-State Enformer
        Xtr, Xte = build_design_matrix(df_tr, df_te, feat_sets["enf_pc"] + ["is_glia"], interact_tissue=True)
        oof["A1_cs_enformer"][te_idx] = LogisticRegression(C=0.15, max_iter=1000).fit(Xtr, y_tr).predict_proba(Xte)[:, 1]

        # A2: Cell-State Seq2Func
        Xtr, Xte = build_design_matrix(df_tr, df_te, feat_sets["seq2func"] + ["is_glia"], interact_tissue=True)
        oof["A2_cs_seq2func"][te_idx] = LogisticRegression(C=0.15, max_iter=1000).fit(Xtr, y_tr).predict_proba(Xte)[:, 1]

        # A3: Context-Only (NO Seq2Func)
        Xtr, Xte = build_design_matrix(df_tr, df_te, feat_sets["context_num"], feat_sets["context_cat"], interact_tissue=True)
        oof["A3_context_only"][te_idx] = LogisticRegression(C=0.15, max_iter=1000).fit(Xtr, y_tr).predict_proba(Xte)[:, 1]

        # M1/M2/M3: CS-CVC + inner-CV Hierarchical Beta Calibration
        Xtr_lin, Xte_lin = build_design_matrix(df_tr, df_te, all_num, feat_sets["context_cat"], interact_tissue=True)
        Xtr_gbm, Xte_gbm = build_design_matrix(df_tr, df_te, all_num, feat_sets["context_cat"], interact_tissue=False)
        inner_gkf = GroupKFold(n_splits=4)
        p_tr_lin = np.zeros(len(df_tr))
        p_tr_gbm = np.zeros(len(df_tr))
        gbm_kw = dict(
            max_iter=180, learning_rate=0.035, max_leaf_nodes=15,
            min_samples_leaf=35, l2_regularization=5.0, random_state=42 + fold_idx,
        )
        for itr, iva in inner_gkf.split(Xtr_lin, y_tr, df_tr["Chromosome"].values):
            p_tr_lin[iva] = LogisticRegression(C=0.12, max_iter=1000).fit(Xtr_lin[itr], y_tr[itr]).predict_proba(Xtr_lin[iva])[:, 1]
            p_tr_gbm[iva] = HistGradientBoostingClassifier(**gbm_kw).fit(Xtr_gbm[itr], y_tr[itr]).predict_proba(Xtr_gbm[iva])[:, 1]

        p_te_lin = LogisticRegression(C=0.12, max_iter=1000).fit(Xtr_lin, y_tr).predict_proba(Xte_lin)[:, 1]
        p_te_gbm = HistGradientBoostingClassifier(**gbm_kw).fit(Xtr_gbm, y_tr).predict_proba(Xte_gbm)[:, 1]

        p_tr_ens = expit(0.55 * logit(np.clip(p_tr_lin, 1e-6, 1 - 1e-6)) + 0.45 * logit(np.clip(p_tr_gbm, 1e-6, 1 - 1e-6)))
        p_te_ens = expit(0.55 * logit(np.clip(p_te_lin, 1e-6, 1 - 1e-6)) + 0.45 * logit(np.clip(p_te_gbm, 1e-6, 1 - 1e-6)))

        oof["M0_cs_cvc_uncal_ens"][te_idx] = p_te_ens

        cal_lin = HierarchicalBetaCalibrator(lam_global=1e-2, lam_group=15.0).fit(p_tr_lin, y_tr, df_tr["strata"].values)
        oof["M1_cs_cvc_linear_hbeta"][te_idx] = cal_lin.predict(p_te_lin, df_te["strata"].values)

        cal_gbm = HierarchicalBetaCalibrator(lam_global=1e-2, lam_group=15.0).fit(p_tr_gbm, y_tr, df_tr["strata"].values)
        oof["M2_cs_cvc_gbm_hbeta"][te_idx] = cal_gbm.predict(p_te_gbm, df_te["strata"].values)

        cal_ens = HierarchicalBetaCalibrator(lam_global=1e-2, lam_group=15.0).fit(p_tr_ens, y_tr, df_tr["strata"].values)
        oof["M3_cs_cvc_ens_hbeta"][te_idx] = cal_ens.predict(p_te_ens, df_te["strata"].values)

    return oof


def main():
    df, feat_sets = prepare_data()
    y = df["label"].values
    groups = df["Chromosome"].values
    n = len(df)

    # 1. Primary 5-fold Chromosome-Grouped CV
    gkf = GroupKFold(n_splits=5)
    folds_5 = list(gkf.split(df, y, groups))
    oof = run_cv_suite(df, feat_sets, folds_5)

    results = {}
    print(f"Dataset: n={n} (Neuron={(df['Tissue']=='Neuron').sum()}, Glia={(df['Tissue']=='Glia').sum()}), 22 autosomes\n")
    print("=== 5-FOLD CHROMOSOME-GROUPED CV RESULTS ===")
    hdr = f"{'Method':25s} | {'AUROC':>6s} | {'AUPRC':>6s} | {'Brier':>6s} | {'NLL':>6s} | {'ECE':>6s} | {'CT-Gap':>6s} | {'ConsGap':>7s} | {'GC-Gap':>6s} | {'NeurAUC':>7s} | {'GliaAUC':>7s}"
    print(hdr)
    print("-" * len(hdr))
    for name, probs in oof.items():
        r = evaluate_predictions(df, probs)
        results[name] = r
        print(
            f"{name:25s} | {r['auroc']:.4f} | {r['auprc']:.4f} | {r['brier']:.4f} | "
            f"{r['nll']:.4f} | {r['ece']:.4f} | {r['cell_type_max_gap']:.4f} | "
            f"{r['cons_max_gap']:.4f}  | {r['gc_max_gap']:.4f} | {r['auroc_neuron']:.4f}  | {r['auroc_glia']:.4f}"
        )

    best_name = "M3_cs_cvc_ens_hbeta"
    print("\n=== PAIRED DELONG TESTS (AUROC) ===")
    delong_out = {}
    for ref in ["B1_raw_enformer_l2", "B4_enformer_l2_platt", "B6_enformer_pc20_global", "A2_cs_seq2func", "A3_context_only"]:
        diff, z, p = delong_roc_test(y, oof[best_name], oof[ref])
        delong_out[f"{best_name}_vs_{ref}"] = {"delta_auroc": diff, "z": z, "p_value": p}
        print(f"  {best_name} vs {ref:24s}: delta={diff:+.4f}, z={z:+.2f}, p={p:.3e}")

    print("\n=== CHROMOSOME-CLUSTERED BOOTSTRAP (B=2000) vs B4_enformer_l2_platt ===")
    cis, delta_stats = chrom_cluster_bootstrap(df, oof, ref_key="B4_enformer_l2_platt", n_boot=2000, seed=42)
    for m in ["auroc", "auprc", "brier", "nll", "ece"]:
        ds = delta_stats[best_name][m]
        ci_b, ci_m = cis["B4_enformer_l2_platt"][m], cis[best_name][m]
        print(
            f"  {m:6s}: B4={results['B4_enformer_l2_platt'][m]:.4f} [{ci_b[0]:.4f},{ci_b[1]:.4f}] -> "
            f"M3={results[best_name][m]:.4f} [{ci_m[0]:.4f},{ci_m[1]:.4f}] | "
            f"delta={ds['mean_delta']:+.4f} [{ds['ci95'][0]:+.4f},{ds['ci95'][1]:+.4f}] (p_boot={ds['p_boot']:.4f})"
        )

    # 2. Secondary verification: 22-fold Leave-One-Chromosome-Out (LOCO)
    logo = LeaveOneGroupOut()
    folds_loco = list(logo.split(df, y, groups))
    oof_loco = run_cv_suite(df, feat_sets, folds_loco)
    loco_res = {k: evaluate_predictions(df, oof_loco[k]) for k in ["B1_raw_enformer_l2", "B4_enformer_l2_platt", "B6_enformer_pc20_global", "A3_context_only", best_name]}
    print("\n=== 22-FOLD LEAVE-ONE-CHROMOSOME-OUT (LOCO) VERIFICATION ===")
    for k, r in loco_res.items():
        print(f"  {k:25s}: AUROC={r['auroc']:.4f}, AUPRC={r['auprc']:.4f}, Brier={r['brier']:.4f}, NLL={r['nll']:.4f}, ECE={r['ece']:.4f}, CT-Gap={r['cell_type_max_gap']:.4f}, ConsGap={r['cons_max_gap']:.4f}")

    # Generate 300 DPI figures
    import make_figures
    make_figures.main()

    # Save results.json & OOF parquet
    out_obj = {
        "dataset": {
            "source": "arcinstitute/bolero-data (Zeng2024Science Neuron + Glia caQTLs) + DeepMind Enformer 1000G PC20 + CADD v1.7 GRCh38 inclAnno + MyVariant gnomAD",
            "n_variants": int(n),
            "n_neuron": int((df["Tissue"] == "Neuron").sum()),
            "n_glia": int((df["Tissue"] == "Glia").sum()),
            "n_positives": int(y.sum()),
            "positive_rate": float(y.mean()),
            "n_chromosomes": int(df["Chromosome"].nunique()),
            "cv_scheme": "5-fold GroupKFold by Chromosome (primary) + 22-fold Leave-One-Chromosome-Out (verification)",
        },
        "metrics": results,
        "loco_verification": loco_res,
        "bootstrap_ci95": cis,
        "bootstrap_deltas_vs_B4_platt": delta_stats,
        "delong_tests": delong_out,
    }
    with open(ROOT / "results.json", "w") as f:
        json.dump(out_obj, f, indent=2)

    oof_df = df[["Chromosome", "pos_hg38", "variant_id", "Tissue", "PIP", "beta", "label", "cons_group", "reg_group"]].copy()
    for name, probs in oof.items():
        oof_df[name] = probs
    oof_df.to_parquet(ROOT / "data" / "oof_predictions.parquet", index=False)
    print(f"\nSaved {ROOT / 'results.json'}, OOF predictions, and figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
