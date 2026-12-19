#!/usr/bin/env python3
"""Generate publication-quality figures (300 DPI) from saved benchmark outputs.

Reads:
  data/oof_predictions.parquet  (out-of-fold predictions from run_benchmark.py)
  results.json                  (metrics from run_benchmark.py)
Writes:
  figures/calibration_reliability.png
  figures/ablation_and_subgroups.png
  figures/architecture_flowchart.png
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 18,
    "axes.titlesize": 22,
    "axes.titleweight": "bold",
    "axes.labelsize": 20,
    "xtick.labelsize": 17,
    "ytick.labelsize": 17,
    "legend.fontsize": 16,
    "axes.linewidth": 1.4,
    "savefig.dpi": 300,
})


def compute_ece(y_true, y_prob, n_bins=10):
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 1e-7, 1 - 1e-7)
    edges = np.linspace(0.0, 1.0 + 1e-9, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        m = (y_prob >= edges[i]) & (y_prob < edges[i + 1])
        if m.sum():
            ece += (m.sum() / len(y_true)) * abs(y_true[m].mean() - y_prob[m].mean())
    return float(ece)


def reliability(ax, y, p, **kw):
    edges = np.quantile(p, np.linspace(0, 1, 11))
    edges[0], edges[-1] = 0.0, 1.0 + 1e-9
    xs, ys = [], []
    for i in range(10):
        m = (p >= edges[i]) & (p < edges[i + 1])
        if m.sum() >= 10:
            xs.append(p[m].mean())
            ys.append(y[m].mean())
    ax.plot(xs, ys, **kw)


def fig_reliability(oof):
    fig, axes = plt.subplots(2, 3, figsize=(21, 13.5), dpi=300,
                             gridspec_kw={"height_ratios": [5.2, 1.0]})
    panels = [
        ("All Brain caQTLs (n = 3,383)", np.ones(len(oof), dtype=bool)),
        ("Adult Neurons (n = 1,767)", (oof["Tissue"] == "Neuron").values),
        ("Adult Glia (n = 1,616)", (oof["Tissue"] == "Glia").values),
    ]
    series = [
        ("B1_raw_enformer_l2", "Raw Enformer L2", "#d95f02", "--", "o"),
        ("B4_enformer_l2_platt", "Enformer L2 + global Platt", "#7570b3", "-.", "s"),
        ("M3_cs_cvc_ens_hbeta", "CS-CVC + hierarchical Beta", "#1b9e77", "-", "^"),
    ]
    y = oof["label"].values
    handles = None
    for col, (ax, (title, mask)) in enumerate(zip(axes[0], panels)):
        h0, = ax.plot([0, 1], [0, 1], color="black", ls=":", lw=2.6, label="Perfect calibration")
        hs = [h0]
        eces = []
        for key, label, c, ls, mk in series:
            p = oof[key].values[mask]
            ece = compute_ece(y[mask], p)
            reliability(ax, y[mask], p, linestyle=ls, marker=mk, color=c, lw=3.2,
                        ms=11, markeredgecolor="white", markeredgewidth=1.2,
                        label=label)
            eces.append((label, c, ece))
        hs += ax.lines[1:]
        handles = hs
        txt = "ECE\n" + "\n".join(f"{lab}: {e:.3f}" for lab, _, e in eces)
        ax.text(0.03, 0.97, txt, transform=ax.transAxes, ha="left", va="top", fontsize=16,
                linespacing=1.5, bbox=dict(boxstyle="round,pad=0.45", fc="white", ec="#999999", alpha=0.95))
        ax.set_title(title, pad=14)
        ax.set_xlabel("Predicted causal probability", labelpad=8)
        if col == 0:
            ax.set_ylabel("Observed fine-mapped rate\n(PIP > 0.5)", labelpad=8)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xticks(np.arange(0, 1.01, 0.2))
        ax.set_yticks(np.arange(0, 1.01, 0.2))
        ax.grid(alpha=0.3, lw=1.0)
    for ax in axes[1]:
        ax.axis("off")
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=True,
               bbox_to_anchor=(0.5, 0.015), fontsize=18, borderpad=0.8,
               handlelength=3.0, columnspacing=2.0)
    fig.suptitle("Reliability of Variant-Effect Probabilities (5-fold Chromosome-Grouped CV)",
                 fontsize=25, fontweight="bold", y=0.985)
    fig.tight_layout(rect=(0, 0.08, 1, 0.96))
    fig.savefig(FIG_DIR / "calibration_reliability.png", dpi=300, bbox_inches="tight", pad_inches=0.3)
    plt.close(fig)


def fig_ablation(res):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(24, 10.5), dpi=300)
    order = [
        ("B1_raw_enformer_l2", "Raw\nEnformer L2"),
        ("B4_enformer_l2_platt", "Enformer L2\n+ Platt"),
        ("B6_enformer_pc20_global", "Enformer PC20\nGlobal"),
        ("A2_cs_seq2func", "Cell-State\nSeq2Func"),
        ("A3_context_only", "Context\nOnly"),
        ("M1_cs_cvc_linear_hbeta", "CS-CVC\nLinear"),
        ("M3_cs_cvc_ens_hbeta", "CS-CVC\nEnsemble"),
    ]
    labels = [x[1] for x in order]
    aurocs = [res[x[0]]["auroc"] for x in order]
    auprcs = [res[x[0]]["auprc"] for x in order]
    x = np.arange(len(order))
    w = 0.38
    b1 = ax1.bar(x - w / 2, aurocs, w, label="AUROC", color="#2b8cbe", edgecolor="black", lw=0.8)
    b2 = ax1.bar(x + w / 2, auprcs, w, label="AUPRC", color="#1b9e77", edgecolor="black", lw=0.8)
    for bars in (b1, b2):
        for bar in bars:
            ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.006,
                     f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=15, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=16)
    ax1.set_ylim(0.50, 0.90)
    ax1.set_ylabel("Score (5-fold Chromosome-Grouped CV)")
    ax1.set_title("Discrimination: Baselines, Ablations, and CS-CVC", pad=14)
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend(fontsize=17, loc="upper left", ncol=2)

    gap_cats = ["Cell Type\n(Neuron / Glia)", "Consequence\nClass", "Regulatory\nFeature", "GC Content\nQuartile"]
    gap_keys = ["cell_type_max_gap", "cons_max_gap", "reg_max_gap", "gc_max_gap"]
    compare = [
        ("B1_raw_enformer_l2", "Raw Enformer L2", "#d95f02"),
        ("B4_enformer_l2_platt", "Enformer L2 + global Platt", "#7570b3"),
        ("B6_enformer_pc20_global", "Enformer PC20 Global", "#e7298a"),
        ("M3_cs_cvc_ens_hbeta", "CS-CVC + hierarchical Beta", "#1b9e77"),
    ]
    xg = np.arange(len(gap_cats))
    bw = 0.2
    for j, (k, lbl, c) in enumerate(compare):
        vals = [res[k][gk] for gk in gap_keys]
        bars = ax2.bar(xg + (j - 1.5) * bw, vals, bw, label=lbl, color=c, edgecolor="black", lw=0.8)
        for bar in bars:
            ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.006,
                     f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=13, rotation=90)
    ax2.set_xticks(xg)
    ax2.set_xticklabels(gap_cats, fontsize=17)
    ax2.set_ylim(0, 0.50)
    ax2.set_ylabel("Worst-Group Calibration Bias  |E[p] − E[y]|")
    ax2.set_title("Subgroup Calibration Bias Across Biological Axes", pad=14)
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend(fontsize=16, loc="upper left", ncol=2)
    fig.tight_layout(pad=2.0)
    fig.savefig(FIG_DIR / "ablation_and_subgroups.png", dpi=300, bbox_inches="tight", pad_inches=0.3)
    plt.close(fig)


def box(ax, x, y, w, h, title, body, fc, ec, title_fs=19, body_fs=16.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.18",
                                fc=fc, ec=ec, lw=2.6))
    if body:
        ax.text(x + w / 2, y + h - 0.38, title, ha="center", va="top", fontsize=title_fs,
                fontweight="bold", linespacing=1.3)
        title_h = 0.62 * (title.count("\n") + 1) + 0.3
        ax.text(x + w / 2, y + (h - title_h) / 2, body, ha="center", va="center",
                fontsize=body_fs, linespacing=1.5)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=title_fs,
                fontweight="bold", linespacing=1.4)


def arrow(ax, pts, color="#333333"):
    """Polyline arrow through pts [(x, y), ...]; arrow head at the last point."""
    for (x1, y1), (x2, y2) in zip(pts[:-2], pts[1:-1]):
        ax.plot([x1, x2], [y1, y2], color=color, lw=3.0, solid_capstyle="round")
    (x1, y1), (x2, y2) = pts[-2], pts[-1]
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=30,
                                 lw=3.0, color=color, shrinkA=0, shrinkB=0))


def fig_architecture():
    fig, ax = plt.subplots(figsize=(24, 15.5), dpi=300)
    ax.set_xlim(0, 24)
    ax.set_ylim(0, 15.5)
    ax.axis("off")
    ax.text(12, 15.0, "CS-CVC: Cell-State and Context-Aware Variant Calibration",
            ha="center", va="center", fontsize=30, fontweight="bold")

    # Row y-centers
    top, mid, bot = 12.0, 7.6, 3.2

    # Column 1: inputs
    box(ax, 0.5, top - 1.6, 6.3, 3.2, "Sequence-to-Function Tracks",
        "Enformer 1000G PC20\n(|PC0| ... |PC19|, L1, L2, max,\ntrack entropy, max/L2 ratio)\n+ CADD v1.7 RegSeq0-7, RawScore",
        "#e8f1fa", "#2b8cbe")
    box(ax, 0.5, mid - 1.6, 6.3, 3.2, "Cell-State Context",
        "Neuron vs. Glia indicator,\ninteracted with every sequence\nand annotation feature",
        "#fde9d9", "#d95f02")
    box(ax, 0.5, bot - 1.6, 6.3, 3.2, "Genomic / Epigenomic / GC Context",
        "Consequence, regulatory class,\npeak summit & TSS distance,\nENCODE DNase & histone marks,\nphyloP / GERP, GC, CpG, gnomAD MAF",
        "#e9f6ee", "#1b9e77")

    # Merge bus
    bus_x = 7.6
    for yc in (top, mid, bot):
        ax.plot([6.8, bus_x], [yc, yc], color="#333333", lw=3.0)
    ax.plot([bus_x, bus_x], [bot, top], color="#333333", lw=3.0)
    ax.scatter([bus_x], [mid], s=110, color="#333333", zorder=5)

    # Column 2: two models
    box(ax, 8.8, top - 1.5, 5.6, 3.0, "Cell-State-Conditioned\nLogistic Model",
        "Regularized linear model with\nfeature x cell-state interactions",
        "#f4f0fa", "#7570b3")
    box(ax, 8.8, bot - 1.5, 5.6, 3.0, "Gradient Boosting Model",
        "Histogram gradient boosting\nfor nonlinear context interactions",
        "#f4f0fa", "#7570b3")
    arrow(ax, [(bus_x, top), (8.8, top)])
    arrow(ax, [(bus_x, bot), (8.8, bot)])

    # Column 3: ensemble (centered)
    box(ax, 15.3, mid - 1.5, 3.6, 3.0, "Ensemble Logit",
        "0.55 x logit(p_linear)\n+\n0.45 x logit(p_GBM)",
        "#fff6cc", "#b58900", title_fs=20, body_fs=17)
    arrow(ax, [(14.4, top), (17.1, top), (17.1, mid + 1.5)])
    arrow(ax, [(14.4, bot), (17.1, bot), (17.1, mid - 1.5)])

    # Column 4: calibration + output
    box(ax, 19.4, top - 2.0, 4.4, 4.0, "Hierarchical\nEmpirical-Bayes\nBeta Calibration",
        "logit(p_cal) =\n(a0 + ag) + (b0 + bg) log p\n- (c0 + cg) log(1 - p)\n\ng = Tissue x Consequence\nL2 shrinkage on offsets",
        "#fbe4ec", "#c2185b", title_fs=18.5, body_fs=15.5)
    box(ax, 19.4, bot - 1.8, 4.4, 3.6, "Calibrated Causal\nProbability",
        "Chromosome-held-out CV:\nAUROC, AUPRC,\nBrier, NLL, ECE,\nsubgroup gaps",
        "#eeeeee", "#444444", title_fs=18.5, body_fs=16.5)
    arrow(ax, [(18.9, mid), (19.15, mid), (19.15, top), (19.4, top)])
    arrow(ax, [(21.6, top - 2.0), (21.6, bot + 1.8)])

    ax.text(12, 0.55,
            "Inner chromosome-grouped cross-fitting produces out-of-fold training probabilities for the calibrator, "
            "so calibration never sees in-sample predictions.",
            ha="center", va="center", fontsize=18, style="italic", color="#333333")
    fig.savefig(FIG_DIR / "architecture_flowchart.png", dpi=300, bbox_inches="tight", pad_inches=0.35)
    plt.close(fig)


def main():
    oof = pd.read_parquet(ROOT / "data" / "oof_predictions.parquet")
    res = json.loads((ROOT / "results.json").read_text())["metrics"]
    fig_reliability(oof)
    fig_ablation(res)
    fig_architecture()
    print("Wrote figures to", FIG_DIR)


if __name__ == "__main__":
    main()
