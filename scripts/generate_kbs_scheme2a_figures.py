"""Deterministic Publication-Grade Vector Figure Generator for KBS CPARS Study (213 Runs).

Builds all four flagship figures (Fig. 1 via native TikZ pdflatex; Figs. 2-4 via publication-styled vector Matplotlib):
  - Fig1: Native TikZ architectural, topological, and algorithmic diagram (Fig1_Diagnostic_Governance_Framework.tex -> .pdf)
  - Fig2 (2x2): (a) PBN - SBN across 7 benchmarks (7/7, p=0.0156) + Terra BalAcc caveat,
                (b) Silo-level FedPer - PBN vs. per-class sample count N_k/C (showing <70 risk zone & NICO++ regime),
                (c) Tier-1 Last-20 factorial contrasts alongside DerSimonian-Laird RE pooled [95% CI] diamonds,
                (d) Lemma 1 binary C=2 exact 0.00 pp identity & multi-class CCS-C - CCS-U point-range comparison.
  - Fig3 (1x2): (a) 15-run paired shift organized into 5 clean benchmark lanes ordered by branch cosine (7/15 Last-20 reversals),
                (b) Eq. (5) Best-round decomposition overlaid with primary Last-20 Delta_ret diamonds.
  - Fig4 (2x2): (a) Cross-benchmark Kendall tau_b(Macro, -Regret) & pairwise silo sign concordance (6 aligned vs. PACS 0.05),
                (b) PACS per-domain opportunity-loss stem-and-dot profile (Alg. 1 minimax cap at 1.64 pp),
                (c) Held-out TEST Macro Accuracy (up, with 95% bootstrap CI) & Max Regret (down) side-by-side,
                (d) Raincloud (half-density + side-jitter + clean white-core boxplot) tightening 4*eps_hat to 2*delta_hat.
"""
from __future__ import annotations

import argparse
from itertools import combinations
import json
import math
from pathlib import Path
import re
import shutil
import statistics
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

# Okabe-Ito & Clean Academic Daylight Palette
OI_BLUE = "#0072B2"
OI_VERMILION = "#D55E00"
OI_GREEN = "#009E73"
OI_PURPLE = "#9333EA"
OI_PINK = "#CC79A7"
OI_ORANGE = "#E69F00"
OI_SKY = "#56B4E9"
OI_GRAY = "#475569"
OI_DARK = "#0F172A"


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 8.6,
            "axes.titlesize": 9.3,
            "axes.labelsize": 8.6,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "legend.fontsize": 7.2,
            "axes.linewidth": 0.75,
            "axes.edgecolor": "#334155",
            "grid.linewidth": 0.45,
            "grid.alpha": 0.28,
            "grid.color": "#94A3B8",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _save(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(out_dir / f"{stem}.png", dpi=400, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def _parse_counts(v: object) -> list[float]:
    return [float(x) for x in re.findall(r"\d+", str(v))]


def _dl_random_effects(means: list[float], sds: list[float], n: int = 3) -> tuple[float, float, float]:
    """DerSimonian-Laird random-effects pooled mean and 95% CI [lo, hi]."""
    yi = np.asarray(means, dtype=float)
    vi = (np.asarray(sds, dtype=float) ** 2) / float(n)
    vi = np.maximum(vi, 1e-8)
    wi = 1.0 / vi
    mu_fe = float(np.sum(wi * yi) / np.sum(wi))
    q = float(np.sum(wi * ((yi - mu_fe) ** 2)))
    df = max(1, len(yi) - 1)
    c_val = float(np.sum(wi) - np.sum(wi ** 2) / np.sum(wi))
    tau2 = max(0.0, (q - df) / c_val) if c_val > 0 else 0.0
    wi_re = 1.0 / (vi + tau2)
    mu_re = float(np.sum(wi_re * yi) / np.sum(wi_re))
    se_re = math.sqrt(1.0 / float(np.sum(wi_re)))
    return mu_re, mu_re - 1.96 * se_re, mu_re + 1.96 * se_re


def _kendall_tau_b(x: np.ndarray, y: np.ndarray) -> float:
    n = len(x)
    conc = disc = tx = ty = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = 0 if abs(float(x[i] - x[j])) <= 1e-9 else int(np.sign(x[i] - x[j]))
            dy = 0 if abs(float(y[i] - y[j])) <= 1e-9 else int(np.sign(y[i] - y[j]))
            if dx == 0 and dy == 0:
                continue
            if dx == 0:
                tx += 1
            elif dy == 0:
                ty += 1
            elif dx == dy:
                conc += 1
            else:
                disc += 1
    denom = math.sqrt((conc + disc + tx) * (conc + disc + ty))
    return (conc - disc) / denom if denom > 0 else 0.0


def build_fig1_framework(out_dir: Path) -> bool:
    tex_path = Path(__file__).resolve().parents[1] / "figures_scheme2a" / "Fig1_Diagnostic_Governance_Framework.tex"
    out_dir.mkdir(parents=True, exist_ok=True)
    if not tex_path.is_file() or shutil.which("pdflatex") is None:
        print("[SKIP] Fig. 1 requires the bundled TeX source and pdflatex.")
        return False
    subprocess.run(
        ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", str(tex_path)],
        cwd=str(out_dir),
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    for ext in (".aux", ".log"):
        (out_dir / f"{tex_path.stem}{ext}").unlink(missing_ok=True)
    return True


def build_fig2_localization(runs: list[dict], out_dir: Path) -> None:
    by_key = {(r["dataset"], int(r["seed"]), r["arm"]): r for r in runs}
    seeds = [45, 46, 47]

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 6.25), gridspec_kw={"width_ratios": [1.04, 1.04], "height_ratios": [1.0, 1.04]})
    plt.subplots_adjust(wspace=0.23, hspace=0.38)

    # -------------------------------------------------------------------------
    # Panel (a): PBN - SBN across all 7 benchmarks (7/7 benchmarks +, p=0.0156)
    # -------------------------------------------------------------------------
    ax = axes[0, 0]
    ordered_7 = [
        ("camelyon17", "Cam17\n(.000)"),
        ("officecaltech10", "OC10\n(.007)"),
        ("domainnet10", "DN10\n(.008)"),
        ("pacs", "PACS\n(.027)"),
        ("fedisic2019", "ISIC19\n(.099)"),
        ("nicopp", "NICO++\n(.022)"),
        ("terraincognita", "Terra\n(.154)"),
    ]
    x = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.35, 6.35])
    w = 0.35
    mac_m, mac_sd, bal_m, bal_sd = [], [], [], []
    for ds, _ in ordered_7:
        dm = [100.0 * (by_key[(ds, s, "B_private_bn")]["best_val"] - by_key[(ds, s, "A_shared_bn")]["best_val"]) for s in seeds]
        db = [100.0 * (by_key[(ds, s, "B_private_bn")]["bal_val"] - by_key[(ds, s, "A_shared_bn")]["bal_val"]) for s in seeds]
        mac_m.append(statistics.mean(dm))
        mac_sd.append(statistics.stdev(dm))
        bal_m.append(statistics.mean(db))
        bal_sd.append(statistics.stdev(db))

    ax.axvspan(4.68, 7.05, color="#F1F5F9", alpha=0.85, zorder=0)
    ax.axhline(0.0, color=OI_DARK, lw=0.75, zorder=2)
    ax.axvline(4.68, color=OI_GRAY, lw=0.9, ls="--", zorder=2)
    ax.bar(x - w / 2, mac_m, width=w, yerr=mac_sd, capsize=2.2, color=OI_BLUE, edgecolor=OI_DARK, linewidth=0.45,
           alpha=0.88, label="Macro Acc: Local BN helps 7/7 tasks ($p=0.0156$)", error_kw={"lw": 0.8}, zorder=3)
    ax.bar(x + w / 2, bal_m, width=w, yerr=bal_sd, capsize=2.2, color=OI_VERMILION, edgecolor=OI_DARK, linewidth=0.45,
           alpha=0.86, label="Class-Balanced Acc (monitors minority recall)", error_kw={"lw": 0.8}, zorder=3)
    ax.text(2.0, 13.0, "Development VAL (5 Sets)", ha="center", fontsize=7.3, color=OI_GRAY, fontweight="bold")
    ax.text(5.85, 13.0, "Tier-2 val_rnd", ha="center", fontsize=7.3, color=OI_GRAY, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in ordered_7], fontsize=7.3)
    ax.set_xlim(-0.62, 6.98)
    ax.set_ylim(-6.9, 14.5)
    ax.set_xlabel("Benchmark (Training Label-Prior Skew JS, bits)")
    ax.set_ylabel("Best-Round Gain: PBN $-$ SBN (pp)")
    ax.set_title("(a) Best-Round Local vs. Shared BN (Mean $\\pm$ SD; Helps 7/7 Sets)", fontweight="bold")
    ax.grid(axis="y", zorder=1)
    ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.95, fontsize=6.6)
    ax.annotate(
        f"Severe class skew:\nBalAcc ${bal_m[-1]:+.2f}$ pp",
        xy=(6.35 + w / 2, bal_m[-1] - 0.12),
        xytext=(4.76, -6.25),
        fontsize=6.7,
        fontweight="bold",
        color=OI_VERMILION,
        arrowprops={"arrowstyle": "->", "color": OI_VERMILION, "lw": 0.9},
    )

    # -------------------------------------------------------------------------
    # Panel (b): Per-Silo FedPer - PBN vs. Per-Class Density + Influence Curves
    # -------------------------------------------------------------------------
    ax = axes[0, 1]
    ds_meta = [
        ("officecaltech10", "OC10", OI_BLUE, "o", True),
        ("pacs", "PACS", OI_PINK, "s", True),
        ("camelyon17", "Cam17", OI_GREEN, "^", True),
        ("fedisic2019", "ISIC19", OI_VERMILION, "D", True),
        ("domainnet10", "DN10", OI_ORANGE, "P", True),
        ("nicopp", "NICO++ (open, excl.)", OI_SKY, "o", False),
        ("terraincognita", "Terra (open, excl.)", OI_GRAY, "v", False),
    ]
    ax.axhline(0.0, color=OI_DARK, lw=0.75, zorder=1)

    t1_rows_reg: list[tuple[str, str, float, float, float]] = []
    for ds, lbl, col, mk, is_t1 in ds_meta:
        cc = by_key[(ds, 45, "B_private_bn")]["class_counts_by_client"]
        clients = sorted(cc.keys())
        doms = sorted(by_key[(ds, 45, "B_private_bn")]["per_domain"].keys())
        cnt_mat = np.array([_parse_counts(cc[ci]) for ci in clients], dtype=float)
        p_mat = cnt_mat / cnt_mat.sum(axis=1, keepdims=True)
        pooled_p = cnt_mat.sum(axis=0) / cnt_mat.sum()
        mid_p = 0.5 * (p_mat + pooled_p)
        js_vec = 0.5 * np.sum(
            p_mat * np.log2(np.where(p_mat > 0, p_mat, 1.0) / mid_p)
            + pooled_p * np.log2(pooled_p / mid_p),
            axis=1,
        )
        xs, ys = [], []
        for idx_k, (ci, dk) in enumerate(zip(clients, doms)):
            cnts = cnt_mat[idx_k]
            nkc = float(cnts.sum()) / float(len(cnts))
            diffs = [100.0 * (by_key[(ds, s, "D_fedper")]["per_domain"][dk] - by_key[(ds, s, "B_private_bn")]["per_domain"][dk]) for s in seeds]
            xs.append(nkc)
            ys.append(statistics.mean(diffs))
            if is_t1:
                for dv in diffs:
                    t1_rows_reg.append((ds, dk, 100.0 / nkc, float(js_vec[idx_k]), float(dv)))
        if is_t1:
            ax.scatter(xs, ys, color=col, edgecolors=OI_DARK, linewidths=0.45, marker=mk, s=34, alpha=0.90, label=lbl, zorder=5)
        else:
            ax.scatter(xs, ys, facecolors="white", edgecolors=col, linewidths=1.2, marker=mk, s=30, label=lbl, zorder=4)

    # Fit continuous inverse-density curve on all 25 Tier-1 sites vs. omitting high-leverage OC10-dslr
    X_all = np.array([[1.0, r[2], r[3]] for r in t1_rows_reg], dtype=float)
    y_all = np.array([r[4] for r in t1_rows_reg], dtype=float)
    b_all = np.linalg.lstsq(X_all, y_all, rcond=None)[0]
    keep_nodslr = np.array([r[1] != "dslr" for r in t1_rows_reg], dtype=bool)
    b_nodslr = np.linalg.lstsq(X_all[keep_nodslr], y_all[keep_nodslr], rcond=None)[0]
    js_bar = float(X_all[:, 2].mean())
    x_grid = np.geomspace(10.0, 1200.0, 160)
    y_curve_all = b_all[0] + b_all[1] * (100.0 / x_grid) + b_all[2] * js_bar
    y_curve_nodslr = b_nodslr[0] + b_nodslr[1] * (100.0 / x_grid) + b_nodslr[2] * js_bar
    ax.plot(x_grid, y_curve_all, color=OI_BLUE, lw=1.45, ls="-", zorder=3)
    ax.plot(x_grid, y_curve_nodslr, color=OI_GRAY, lw=1.25, ls="--", zorder=3)

    ax.set_xscale("log")
    ax.set_xlim(8.5, 1350.0)
    ax.set_ylim(-7.4, 9.15)
    ax.text(10.2, 7.65,
            "Solid: All 25 Tier-1 sites ($\\hat{\\beta}=-0.45, R^2=0.13$)\nDashed: Omit OC10-dslr ($\\hat{\\beta}=-0.06, R^2=0.03$)",
            ha="left", va="center", fontsize=6.15, color=OI_DARK,
            bbox={"boxstyle": "round,pad=0.18", "fc": "#F8FAFC", "ec": OI_GRAY, "lw": 0.55})
    ax.text(1240.0, 4.70, "$\\uparrow$ Private head better", ha="right", va="center", fontsize=6.4, color=OI_GREEN, fontweight="bold")
    ax.text(1240.0, -2.20, "$\\downarrow$ Shared head better", ha="right", va="center", fontsize=6.4, color=OI_VERMILION, fontweight="bold")
    ax.annotate("OC10-dslr (108 tr, 14 val):\n$-4.76$ pp (high leverage)", xy=(10.8, -4.76), xytext=(15.5, -6.45),
                fontsize=6.2, color=OI_BLUE, fontweight="bold",
                arrowprops={"arrowstyle": "->", "color": OI_BLUE, "lw": 0.8})
    ax.annotate("ISIC19-c5 ($37.1$/cls, $+6.17$ pp)", xy=(37.1, 6.17), xytext=(62.0, 5.85),
                fontsize=6.15, color=OI_VERMILION, fontweight="bold",
                arrowprops={"arrowstyle": "->", "color": OI_VERMILION, "lw": 0.8})
    ax.annotate("ISIC19-c4 ($3/8$ cls present:\n$69.6$/all vs. $185.7$/present)", xy=(69.6, -0.68), xytext=(16.5, 2.35),
                fontsize=6.05, color=OI_DARK,
                arrowprops={"arrowstyle": "->", "color": OI_GRAY, "lw": 0.75})
    ax.set_xlabel("Nominal Per-Class Training Images: $N_k / C$ (log scale)")
    ax.set_ylabel("Private $-$ Shared Head (FedPer $-$ PBN, pp)")
    ax.set_title("(b) Switch 4: Per-Site Contrast & High-Leverage Sensitivity", fontweight="bold")
    ax.grid(True, which="major", zorder=1)
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.95, ncol=3, fontsize=6.0, columnspacing=0.55, handletextpad=0.25)

    # -------------------------------------------------------------------------
    # Panel (c): Tier-1 Last-20 Second-Order Contrasts + RE Meta-Analysis Column
    # -------------------------------------------------------------------------
    ax = axes[1, 0]
    dev5 = [
        ("officecaltech10", "OC10"),
        ("pacs", "PACS"),
        ("camelyon17", "Cam17"),
        ("fedisic2019", "ISIC19"),
        ("domainnet10", "DN10"),
    ]
    contrasts = [
        ("Private Head (FedPer $-$ PBN)", OI_BLUE, "o", lambda ds, s: by_key[(ds, s, "D_fedper")]["last20_val"] - by_key[(ds, s, "B_private_bn")]["last20_val"]),
        ("Contrast Perturb. (PBN+MP $-$ PBN)", OI_VERMILION, "s", lambda ds, s: by_key[(ds, s, "C_private_bn_mpcr")]["last20_val"] - by_key[(ds, s, "B_private_bn")]["last20_val"]),
        ("Head $\\times$ Contrast Interaction (Eq. 2)", OI_PINK, "^", lambda ds, s: (by_key[(ds, s, "E_fedper_mpcr")]["last20_val"] - by_key[(ds, s, "D_fedper")]["last20_val"]) - (by_key[(ds, s, "C_private_bn_mpcr")]["last20_val"] - by_key[(ds, s, "B_private_bn")]["last20_val"])),
        ("Stage-4 Adapter (S3A $-$ PBN+MP)", OI_GREEN, "D", lambda ds, s: by_key[(ds, s, "I_feds3a_core")]["last20_val"] - by_key[(ds, s, "C_private_bn_mpcr")]["last20_val"]),
    ]
    x_pos = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.25])
    bw = 0.18
    for j in [1, 3]:
        ax.axvspan(j - 0.46, j + 0.46, color="#F8FAFC", zorder=0)
    ax.axvspan(4.65, 5.82, color="#EFF6FF", alpha=0.80, zorder=0)
    ax.axvline(4.65, color=OI_GRAY, lw=0.85, ls="--", zorder=1)
    ax.axhline(0.0, color=OI_DARK, lw=0.75, zorder=2)

    for idx, (label, col, mk, fn) in enumerate(contrasts):
        offs = (idx - 1.5) * bw
        means, sds = [], []
        for j, (ds, _) in enumerate(dev5):
            vals = [100.0 * fn(ds, s) for s in seeds]
            means.append(statistics.mean(vals))
            sds.append(statistics.stdev(vals))
            ax.scatter(np.full(3, x_pos[j] + offs), vals, color="white", edgecolors=col, marker=mk, s=13, linewidths=0.85, zorder=5)
        ax.bar(x_pos[:5] + offs, means, width=bw, color=col, edgecolor=OI_DARK, linewidth=0.35, alpha=0.82, label=label, zorder=3)
        # Plot RE pooled mean + 95% CI error bar in the 6th column!
        mu_re, lo_re, hi_re = _dl_random_effects(means, sds)
        ax.errorbar([x_pos[5] + offs], [mu_re], yerr=[[mu_re - lo_re], [hi_re - mu_re]],
                    fmt=mk, color=col, markeredgecolor=OI_DARK, markeredgewidth=0.6, markersize=5.2,
                    elinewidth=1.2, capsize=2.2, zorder=6)

    ax.text(5.25, 4.95, "DL Pooled\n[95% CI]", ha="center", va="center", fontsize=6.8, fontweight="bold", color=OI_BLUE)
    ax.text(5.25, -2.75, "All CIs\ncross 0 pp", ha="center", va="center", fontsize=6.4, fontweight="bold", color=OI_GRAY)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([lbl for _, lbl in dev5] + ["DL Pool\n($I^2>71\\%$)"], fontsize=7.4)
    ax.set_xlim(-0.55, 5.78)
    ax.set_ylim(-3.8, 5.75)
    ax.set_xlabel("Tier-1 Benchmark & Random-Effects Meta-Analysis")
    ax.set_ylabel("Module Effect on Last-20 Acc (pp)")
    ax.set_title("(c) Switches 2\u20134 Flip Sign by Task (No Universal Winner)", fontweight="bold")
    ax.grid(axis="y", zorder=1)
    ax.legend(loc="upper right", bbox_to_anchor=(0.79, 0.99), frameon=True, facecolor="white", framealpha=0.95, fontsize=6.25)

    # -------------------------------------------------------------------------
    # Panel (d): Clean Point-Range Plot of CCS-C - CCS-U (Lemma 1 & Multi-Class)
    # -------------------------------------------------------------------------
    ax = axes[1, 1]
    c_order = [
        ("camelyon17", "Cam17\n(C=2)"),
        ("officecaltech10", "OC10\n(C=10)"),
        ("pacs", "PACS\n(C=7)"),
        ("fedisic2019", "ISIC19\n(C=8)"),
        ("domainnet10", "DN10\n(C=10)"),
        ("nicopp", "NICO++\n(C=60)"),
        ("terraincognita", "Terra\n(C=10)"),
    ]
    x7 = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.35, 6.35])
    ax.axvspan(4.68, 7.05, color="#F1F5F9", alpha=0.85, zorder=0)
    ax.axvline(4.68, color=OI_GRAY, lw=0.9, ls="--", zorder=1)
    ax.axhline(0.0, color=OI_DARK, lw=0.75, zorder=2)

    series_cfg = [
        ("Macro Acc", OI_BLUE, "o", -0.22, "best_val"),
        ("Balanced Acc", OI_GREEN, "s", 0.0, "bal_val"),
        ("Worst-Silo $W_1$", OI_VERMILION, "^", +0.22, "worst_val"),
    ]
    for slbl, scol, smk, dx, mkey in series_cfg:
        means, mins, maxs = [], [], []
        for ds, _ in c_order:
            vals = [100.0 * (by_key[(ds, s, "G_ccs_classwise")][mkey] - by_key[(ds, s, "F_ccs_uniform")][mkey]) for s in seeds]
            means.append(statistics.mean(vals))
            mins.append(statistics.mean(vals) - min(vals))
            maxs.append(max(vals) - statistics.mean(vals))
        ax.errorbar(x7 + dx, means, yerr=[mins, maxs], fmt=smk, color=scol, markeredgecolor=OI_DARK,
                    markeredgewidth=0.45, markersize=5.0, elinewidth=1.05, capsize=2.0, label=slbl, zorder=4)

    isic_bal_diff = statistics.mean(100.0 * (by_key[("fedisic2019", s, "G_ccs_classwise")]["bal_val"] - by_key[("fedisic2019", s, "F_ccs_uniform")]["bal_val"]) for s in seeds)
    ax.annotate("Binary ($C=2$): $0.00$ pp\n(Lemma 1: exact twin)", xy=(0.0, 0.12), xytext=(-0.52, 2.85),
                fontsize=6.3, fontweight="bold", color=OI_DARK,
                bbox={"boxstyle": "round,pad=0.16", "fc": "#ECFDF5", "ec": OI_GREEN, "lw": 0.6},
                arrowprops={"arrowstyle": "->", "color": OI_GREEN, "lw": 0.9})
    ax.annotate(f"ISIC19 BalAcc:\n${isic_bal_diff:+.2f}$ pp", xy=(2.95, isic_bal_diff + 0.07), xytext=(1.56, 2.55),
                fontsize=6.3, color=OI_GREEN, fontweight="bold",
                arrowprops={"arrowstyle": "->", "color": OI_GREEN, "lw": 0.8})

    ax.set_xticks(x7)
    ax.set_xticklabels([lbl for _, lbl in c_order], fontsize=7.2)
    ax.set_xlim(-0.62, 6.98)
    ax.set_ylim(-4.85, 4.35)
    ax.set_xlabel("Benchmark & Class Count (Mean & 3-Seed Min\u2013Max Range)")
    ax.set_ylabel("Best-Round CCS-C $-$ CCS-U (pp)")
    ax.set_title("(d) Best-Round Head Shrinkage: Binary Identity & Multi-Class Range", fontweight="bold")
    ax.grid(axis="y", zorder=1)
    ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.95, fontsize=6.9)

    _save(fig, out_dir, "Fig2_Localization_and_Factorial_Interactions")


def build_fig3_rq3(runs: list[dict], out_dir: Path) -> None:
    by_key = {(r["dataset"], int(r["seed"]), r["arm"]): r for r in runs}
    seeds = [45, 46, 47]
    # Ordered from most negative pre-tanh cosine to least negative for clean visual progression!
    lanes = [
        ("camelyon17", "Cam17", OI_GREEN, "^"),
        ("pacs", "PACS", OI_PINK, "s"),
        ("domainnet10", "DN10", OI_ORANGE, "P"),
        ("officecaltech10", "OC10", OI_BLUE, "o"),
        ("fedisic2019", "ISIC19", OI_VERMILION, "D"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(10.9, 3.55), gridspec_kw={"width_ratios": [1.26, 1.04]})
    plt.subplots_adjust(wspace=0.25)

    # -------------------------------------------------------------------------
    # Panel (a): Clean 5-Lane Paired Shift Plot (Zero overlapping lines!)
    # -------------------------------------------------------------------------
    ax = axes[0]
    ax.axhspan(-1.55, 0.0, color="#FEF2F2", alpha=0.65, zorder=0)
    ax.axhline(0.0, color=OI_DARK, lw=0.85, ls="--", zorder=2)

    rev_cnt = 0
    lane_x = np.arange(len(lanes))
    seed_offs = [-0.21, 0.0, +0.21]
    lane_labels = []

    for i, (ds, lbl, col, mk) in enumerate(lanes):
        if i % 2 == 1:
            ax.axvspan(i - 0.44, i + 0.44, color="#F8FAFC", alpha=0.85, zorder=0)
        cos_vals = [float(by_key[(ds, s, "K_feds3a_dv_h")]["rq3"]["macro_r_spatial_head_cos"]) for s in seeds]
        lane_labels.append(f"{lbl}\n($\\overline{{\\cos}}={statistics.mean(cos_vals):.2f}$)")
        for s_idx, s in enumerate(seeds):
            xp = lane_x[i] + seed_offs[s_idx]
            rk = by_key[(ds, s, "K_feds3a_dv_h")]
            rj = by_key[(ds, s, "J_feds3a_dv")]
            d_inf = float(rk["rq3"]["macro_keep_minus_remove_head_pp"])
            d_ret = 100.0 * (float(rk["last20_val"]) - float(rj["last20_val"]))
            is_rev = (d_inf > 1e-9) and (d_ret < -1e-9)
            if is_rev:
                rev_cnt += 1
            line_col = OI_VERMILION if is_rev else "#64748B"
            lw = 1.45 if is_rev else 1.0
            ax.annotate("", xy=(xp, d_ret), xytext=(xp, d_inf),
                        arrowprops={"arrowstyle": "-|>", "color": line_col, "lw": lw, "shrinkA": 3.2, "shrinkB": 3.2}, zorder=3)
            ax.scatter([xp], [d_inf], facecolors="white", edgecolors=col, marker=mk, s=40, linewidths=1.35, zorder=4)
            ax.scatter([xp], [d_ret], color=col, edgecolors=OI_DARK, marker=mk, s=42, linewidths=0.5, zorder=5)

    legend_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor=OI_DARK, markeredgewidth=1.3, markersize=6.0,
               label="Open: Zero head at selected Best checkpoint ($13$ drops, $2$ ties)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=OI_DARK, markeredgecolor=OI_DARK, markersize=6.0,
               label="Filled: Train with $-$ without head (Rounds 81\u2013100; $8/15 < 0$)"),
        Line2D([0], [0], color=OI_VERMILION, lw=1.5, label=f"Red arrow: Same-seed strict reversal ({rev_cnt}/15 pairs, not time)"),
    ]
    ax.text(4.42, 1.50, "$\\uparrow$ Above $0$: Retaining head helps", ha="right", va="center",
            fontsize=6.6, color=OI_GREEN, fontweight="bold",
            bbox={"boxstyle": "round,pad=0.16", "fc": "#ECFDF5", "ec": OI_GREEN, "lw": 0.55})
    ax.text(-0.44, -1.43, "$\\downarrow$ Below $0$ (shaded): Retraining WITHOUT private head from scratch scores higher on VAL",
            fontsize=6.55, color=OI_VERMILION, fontweight="bold")
    ax.set_xticks(lane_x)
    ax.set_xticklabels(lane_labels, fontsize=7.4)
    ax.set_xlim(-0.52, 4.52)
    ax.set_ylim(-1.55, 1.76)
    ax.set_xlabel("Benchmark Ordered by Branch Cosine (3 Paired Seeds per Lane)")
    ax.set_ylabel("Validation Shift (With $-$ Without Head, pp)")
    ax.set_title(f"(a) Fixed-Checkpoint Zeroing on VAL vs. Retraining ({rev_cnt}/15 Strict Flips)", fontweight="bold")
    ax.grid(axis="y", zorder=1)
    ax.legend(handles=legend_handles, loc="upper left", frameon=True, facecolor="white", framealpha=0.95, fontsize=6.6)

    # -------------------------------------------------------------------------
    # Panel (b): Eq. (5) Decomposition + Primary Last-20 Diamond Overlay
    # -------------------------------------------------------------------------
    ax = axes[1]
    dev5_table = [
        ("officecaltech10", "OC10"),
        ("pacs", "PACS"),
        ("camelyon17", "Cam17"),
        ("fedisic2019", "ISIC19"),
        ("domainnet10", "DN10"),
    ]
    x = np.arange(len(dev5_table))
    bw = 0.25
    inf_m, inf_sd, adp_m, adp_sd, ret_m, ret_sd, l20_m = [], [], [], [], [], [], []
    for ds, _ in dev5_table:
        d_infs = [float(by_key[(ds, s, "K_feds3a_dv_h")]["rq3"]["macro_keep_minus_remove_head_pp"]) for s in seeds]
        d_rets = [100.0 * (float(by_key[(ds, s, "K_feds3a_dv_h")]["best_val"]) - float(by_key[(ds, s, "J_feds3a_dv")]["best_val"])) for s in seeds]
        d_l20s = [100.0 * (float(by_key[(ds, s, "K_feds3a_dv_h")]["last20_val"]) - float(by_key[(ds, s, "J_feds3a_dv")]["last20_val"])) for s in seeds]
        d_adps = [r - i for r, i in zip(d_rets, d_infs)]
        inf_m.append(statistics.mean(d_infs))
        inf_sd.append(statistics.stdev(d_infs))
        adp_m.append(statistics.mean(d_adps))
        adp_sd.append(statistics.stdev(d_adps))
        ret_m.append(statistics.mean(d_rets))
        ret_sd.append(statistics.stdev(d_rets))
        l20_m.append(statistics.mean(d_l20s))

    ax.axhline(0.0, color=OI_DARK, lw=0.85, zorder=2)
    ax.bar(x - bw, inf_m, width=bw, yerr=inf_sd, capsize=2.0, color=OI_BLUE, edgecolor=OI_DARK, linewidth=0.4,
           alpha=0.86, label="Best decomp.: $\\Delta_{\\mathrm{inf}}$ (zeroing drop at selected Best)", error_kw={"lw": 0.8}, zorder=3)
    ax.bar(x, adp_m, width=bw, yerr=adp_sd, capsize=2.0, color=OI_ORANGE, edgecolor=OI_DARK, linewidth=0.4,
           alpha=0.88, label="Best decomp.: $\\Delta_{\\mathrm{adapt}} = \\mathrm{Acc}_{\\mathrm{off}} - \\mathrm{Acc}_{\\mathrm{no\\text{-}head}}$", error_kw={"lw": 0.8}, zorder=3)
    ax.bar(x + bw, ret_m, width=bw, yerr=ret_sd, capsize=2.0, color=OI_PINK, edgecolor=OI_DARK, linewidth=0.4,
           alpha=0.88, label="Best sum: $\\Delta_{\\mathrm{ret}}^{\\mathrm{Best}} = \\Delta_{\\mathrm{inf}} + \\Delta_{\\mathrm{adapt}}$", error_kw={"lw": 0.8}, zorder=3)
    ax.scatter(x + bw, l20_m, color=OI_DARK, marker="D", s=26, zorder=6, label="Separate Last-20 contrast: $\\Delta_{\\mathrm{ret}}^{\\mathrm{L20}}$ (Rounds 81\u2013100)")

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in dev5_table])
    ax.set_ylim(-2.12, 1.72)
    ax.set_xlabel("Tier-1 Development Benchmark")
    ax.set_ylabel("Accuracy Difference (Mean $\\pm$ SD, pp)")
    ax.set_title("(b) Why Post-Hoc Cutting Misleads: Co-Adaptation Gap (Eq. 5)", fontweight="bold")
    ax.grid(axis="y", zorder=1)
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.95, fontsize=6.25)

    _save(fig, out_dir, "Fig3_RQ3_Inference_vs_Retraining_Decoupling")


def build_fig4_regret_and_blind(runs: list[dict], manifest: dict, blind_report: dict, out_dir: Path) -> None:
    by_key = {(r["dataset"], int(r["seed"]), r["arm"]): r for r in runs}
    seeds = [45, 46, 47]
    m0 = ["B_private_bn", "C_private_bn_mpcr", "D_fedper", "E_fedper_mpcr", "F_ccs_uniform", "G_ccs_classwise", "H_fedbn_fedprox"]

    fig = plt.figure(figsize=(11.2, 6.15))
    gs_top = fig.add_gridspec(1, 2, left=0.06, right=0.98, top=0.94, bottom=0.55, wspace=0.24, width_ratios=[1.05, 1.05])
    gs_bot = fig.add_gridspec(1, 3, left=0.06, right=0.98, top=0.42, bottom=0.07, wspace=0.28, width_ratios=[0.64, 0.64, 1.04])

    # -------------------------------------------------------------------------
    # Panel (a): Objective Concordance vs. Direct Pairwise Inter-Site Agreement
    # -------------------------------------------------------------------------
    ax_a = fig.add_subplot(gs_top[0, 0])
    ds_all = [
        ("pacs", "PACS (Diverges)"),
        ("nicopp", "NICO++ (Tier 2)"),
        ("terraincognita", "Terra Inc. (Tier 2)"),
        ("officecaltech10", "OC10"),
        ("fedisic2019", "ISIC19"),
        ("domainnet10", "DN10"),
        ("camelyon17", "Cam17 (C=2)"),
    ]
    taus_obj, taus_site = [], []
    for ds, _ in ds_all:
        if ds in ["nicopp", "terraincognita"]:
            cs = manifest["blind_holdout_datasets"][ds]["algorithm1_selection"]["candidate_summaries"]
            pool = [a for a in m0 if a in cs]
            silos = sorted(cs["B_private_bn"]["per_silo_acc"].keys())
            amk = {a: np.array([cs[a]["per_silo_acc"][k] * 100.0 for k in silos]) for a in pool}
        else:
            silos = sorted(by_key[(ds, 45, "B_private_bn")]["per_domain"].keys())
            pool = [a for a in m0 if not (ds == "camelyon17" and a == "G_ccs_classwise")]
            amk = {a: np.array([statistics.mean(100.0 * by_key[(ds, s, a)]["per_domain"][k] for s in seeds) for k in silos]) for a in pool}
        mat = np.stack([amk[a] for a in pool], axis=0)  # [M, K]
        macro = mat.mean(axis=1)
        env = np.max(mat, axis=0)
        reg = np.max(env - mat, axis=1)
        taus_obj.append(_kendall_tau_b(macro, -reg))
        pair_taus = [_kendall_tau_b(mat[:, k1], mat[:, k2]) for k1, k2 in combinations(range(len(silos)), 2)]
        taus_site.append(float(np.mean(pair_taus)))

    y_pos = np.arange(len(ds_all))
    bh = 0.33
    obj_cols = [OI_VERMILION if ds == "pacs" else OI_GREEN for ds, _ in ds_all]
    ax_a.axvline(0.0, color=OI_DARK, lw=0.75, zorder=2)
    ax_a.barh(y_pos + bh / 2, taus_obj, height=bh, color=obj_cols, edgecolor=OI_DARK, linewidth=0.45, alpha=0.88, zorder=3)
    ax_a.barh(y_pos - bh / 2, taus_site, height=bh, color=OI_SKY, edgecolor=OI_DARK, linewidth=0.45, alpha=0.88, zorder=3)
    for idx, (to, ts) in enumerate(zip(taus_obj, taus_site)):
        x_txt = max(to, ts, 0.0) + 0.018
        ts_clean = 0.0 if abs(ts) < 0.005 else ts
        tag = f"$\\tau_{{\\mathrm{{obj}}}}={to:+.2f},\\; \\bar{{\\tau}}_{{\\mathrm{{site}}}}={ts_clean:+.2f}$"
        if idx == 0:
            tag += " (Diverges)"
        ax_a.text(x_txt, y_pos[idx], tag, va="center", ha="left", fontsize=6.4,
                  fontweight=("bold" if idx == 0 else "normal"), color=(OI_VERMILION if idx == 0 else OI_DARK))
    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels([lbl for _, lbl in ds_all], fontsize=7.5)
    ax_a.set_xlim(-0.28, 1.32)
    ax_a.set_xlabel("Kendall Rank Correlation ($\\tau_b$)")
    ax_a.set_title("(a) Objective Concordance vs. Inter-Site Agreement", fontweight="bold")
    ax_a.grid(axis="x", zorder=1)
    ax_a.legend(
        handles=[
            Patch(facecolor=OI_GREEN, edgecolor=OI_DARK, linewidth=0.45, alpha=0.88, label="Aggregate objectives $\\tau_b(\\mathrm{Macro}, -\\widehat{R})$ (PACS in orange)"),
            Patch(facecolor=OI_SKY, edgecolor=OI_DARK, linewidth=0.45, alpha=0.88, label="Direct site-pair mean $\\bar{\\tau}_{\\mathrm{site}}$"),
        ],
        loc="lower right", frameon=True, facecolor="white", framealpha=0.95, fontsize=6.1,
    )

    # -------------------------------------------------------------------------
    # Panel (b): PACS Per-Domain Opportunity-Loss Stem-and-Marker Plot
    # -------------------------------------------------------------------------
    ax_b = fig.add_subplot(gs_top[0, 1])
    pacs_doms = ["art_painting", "cartoon", "photo", "sketch"]
    pacs_lbls = ["Art Painting", "Cartoon", "Photo", "Sketch"]
    pacs_mat = {
        m: {d: statistics.mean(100.0 * by_key[("pacs", s, m)]["per_domain"][d] for s in seeds) for d in pacs_doms}
        for m in m0
    }
    env = {d: max(pacs_mat[m][d] for m in m0) for d in pacs_doms}
    pacs_max_reg = {m: max(env[d] - pacs_mat[m][d] for d in pacs_doms) for m in m0}
    show_arms = [
        ("D_fedper", f"Fixed-FedPer (max {pacs_max_reg['D_fedper']:.2f})", OI_GRAY, "o", -0.21),
        ("G_ccs_classwise", f"MacroBest: CCS-C (max {pacs_max_reg['G_ccs_classwise']:.2f})", OI_BLUE, "s", -0.07),
        ("F_ccs_uniform", f"WorstBest: CCS-U (max {pacs_max_reg['F_ccs_uniform']:.2f})", OI_ORANGE, "^", 0.07),
        ("C_private_bn_mpcr", f"Alg. 1: PBN+MP (max {pacs_max_reg['C_private_bn_mpcr']:.2f})", OI_GREEN, "D", 0.21),
    ]
    xd = np.arange(len(pacs_doms))
    for d_idx in [1, 3]:
        ax_b.axvspan(d_idx - 0.48, d_idx + 0.48, color="#F8FAFC", zorder=0)
    ax_b.axhline(0.0, color=OI_DARK, lw=0.7)
    alg1_cap = pacs_max_reg["C_private_bn_mpcr"]
    macro_art_loss = env["art_painting"] - pacs_mat["G_ccs_classwise"]["art_painting"]
    ax_b.axhline(alg1_cap, color=OI_GREEN, lw=0.95, ls="--", zorder=2)
    ax_b.text(3.42, alg1_cap + 0.08, f"Alg. 1 global max regret: {alg1_cap:.2f} pp", ha="right", va="bottom", fontsize=6.5, color=OI_GREEN, fontweight="bold")
    for arm, lbl, col, mk, dx in show_arms:
        regs = [env[d] - pacs_mat[arm][d] for d in pacs_doms]
        for j, rv in enumerate(regs):
            ax_b.plot([xd[j] + dx, xd[j] + dx], [0.0, rv], color=col, lw=1.25, alpha=0.72, zorder=3)
        ax_b.scatter(xd + dx, regs, color=col, edgecolors=OI_DARK, linewidths=0.45, marker=mk, s=38, zorder=5, label=lbl)
    ax_b.annotate(f"MacroBest shortfall on\nArt Painting (${macro_art_loss:.2f}$ pp)", xy=(-0.07, macro_art_loss + 0.03), xytext=(0.35, 3.18),
                  fontsize=6.5, fontweight="bold", color=OI_BLUE,
                  arrowprops={"arrowstyle": "->", "color": OI_BLUE, "lw": 0.85})
    ax_b.set_xticks(xd)
    ax_b.set_xticklabels(pacs_lbls, fontsize=7.6)
    ax_b.set_xlim(-0.5, 3.5)
    ax_b.set_ylim(-0.18, 3.95)
    ax_b.set_xlabel("PACS Site / Domain (Development VAL Only)")
    ax_b.set_ylabel("Site Shortfall $u_k - a_{m,k}$ (pp, $\\downarrow$)")
    ax_b.set_title("(b) Development-Only Divergence (PACS): Site Shortfalls", fontweight="bold")
    ax_b.grid(axis="y", zorder=1)
    ax_b.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.95, fontsize=6.4)

    # -------------------------------------------------------------------------
    # Panel (c): Dual Held-Out TEST Confirmation: Macro Acc (up) + Max Regret (down)
    # -------------------------------------------------------------------------
    ax_c1 = fig.add_subplot(gs_bot[0, 0])
    ax_c2 = fig.add_subplot(gs_bot[0, 1])

    # Left subpanel (c1): Held-Out TEST Macro Accuracy (%) with 3-seed SD error bars & delta badge
    # Dynamically derived from locked_selection_manifest.json & SCHEME2A_BLIND_HOLDOUT_TEST_REPORT.json
    xb = np.arange(2)
    bw_c = 0.24
    ds_keys = ["nicopp", "terraincognita"]
    arm_short = {
        "B_private_bn": "PBN",
        "C_mpcr": "PBN+MP",
        "D_fedper": "FedPer",
        "E_fedper_mpcr": "FedPer+MP",
        "F_ccs_uniform": "CCS-U",
        "G_ccs_classwise": "CCS-C",
        "H_fedprox_bn": "PBN+Prox",
    }
    fedper_mac, fedper_sd = [], []
    alg1_mac, alg1_sd = [], []
    pbn_static_mac, pbn_static_sd = [], []
    fixed_reg, alg1_reg, orac_reg = [], [], []
    picked_short, mac_badges, reg_badges = [], [], []

    for ds in ds_keys:
        m_sel = manifest["blind_holdout_datasets"][ds]["algorithm1_selection"]
        b_ds = blind_report["datasets"][ds]
        pool_arms = sorted(m_sel["candidate_summaries"])
        anchor_arm = m_sel["anchor_arm"]
        chosen_arm = m_sel["selected_by_rule"]["algorithm1_minimax_regret_ours"]
        picked_short.append(arm_short[chosen_arm])

        sites = sorted(m_sel["candidate_summaries"][pool_arms[0]]["per_silo_acc"])
        scores = 100.0 * np.array([
            [[b_ds["per_arm_seed_test_results"][a][str(s)]["per_domain_accuracy"][k] for k in sites] for s in (45, 46, 47)]
            for a in pool_arms
        ])
        seed_macros = scores.mean(axis=2)
        arm_means = seed_macros.mean(axis=1)
        arm_sds = seed_macros.std(axis=1, ddof=1)
        site_means = scores.mean(axis=1)
        arm_regs = (site_means.max(axis=0) - site_means).max(axis=1)

        idx_anc = pool_arms.index(anchor_arm)
        idx_alg = pool_arms.index(chosen_arm)
        idx_pbn = pool_arms.index("B_private_bn")

        fedper_mac.append(float(arm_means[idx_anc]))
        fedper_sd.append(float(arm_sds[idx_anc]))
        alg1_mac.append(float(arm_means[idx_alg]))
        alg1_sd.append(float(arm_sds[idx_alg]))
        pbn_static_mac.append(float(arm_means[idx_pbn]))
        pbn_static_sd.append(float(arm_sds[idx_pbn]))

        fixed_reg.append(float(arm_regs[idx_anc]))
        alg1_reg.append(float(arm_regs[idx_alg]))
        orac_reg.append(float(arm_regs.min()))

        ci_m = b_ds["paired_bootstrap_ci"]["alg1_minus_fixed_d_macro_pp"]
        ci_r = b_ds["paired_bootstrap_ci"]["fixed_d_minus_alg1_max_regret_reduction_pp"]
        dm = float(arm_means[idx_alg] - arm_means[idx_anc])
        dr = float(arm_regs[idx_anc] - arm_regs[idx_alg])
        if ci_m["ci95_lo_pp"] > 0:
            mac_badges.append((f"Beats FedPer ${dm:+.2f}$ pp\nCI $[{ci_m['ci95_lo_pp']:+.2f},{ci_m['ci95_hi_pp']:+.2f}]$", True))
        else:
            mac_badges.append((f"${dm:+.2f}$ pp vs. FedPer\nCI $[{ci_m['ci95_lo_pp']:+.2f},{ci_m['ci95_hi_pp']:+.2f}]$", False))
        if ci_r["ci95_lo_pp"] > 0:
            reg_badges.append((f"Cuts loss ${arm_regs[idx_anc]:.2f} \\rightarrow {arm_regs[idx_alg]:.2f}$ pp\nCI $[{ci_r['ci95_lo_pp']:+.2f},{ci_r['ci95_hi_pp']:+.2f}]$", True))
        else:
            reg_badges.append((f"Inconclusive ($\\Delta R^*={dr:+.2f}$ pp)\nCI $[{ci_r['ci95_lo_pp']:+.2f},{ci_r['ci95_hi_pp']:+.2f}]$", False))

    ax_c1.bar(xb - bw_c, fedper_mac, width=bw_c, yerr=fedper_sd, capsize=2.0, color=OI_GRAY, edgecolor=OI_DARK, linewidth=0.45,
              alpha=0.86, label="Fixed-FedPer", error_kw={"lw": 0.75})
    ax_c1.bar(xb, pbn_static_mac, width=bw_c, yerr=pbn_static_sd, capsize=2.0, color=OI_SKY, edgecolor=OI_DARK, linewidth=0.45,
              alpha=0.86, label="Static PBN", error_kw={"lw": 0.75})
    ax_c1.bar(xb + bw_c, alg1_mac, width=bw_c, yerr=alg1_sd, capsize=2.0, color=OI_GREEN, edgecolor=OI_DARK, linewidth=0.45,
              alpha=0.90, label="Common Choice (3 Rules)", error_kw={"lw": 0.75})

    for idx_b, (yv, (txt, is_sig)) in enumerate(zip([67.45, 79.25], mac_badges)):
        ax_c1.text(
            float(idx_b), yv, txt, ha="center", va="center", fontsize=6.1,
            color=OI_GREEN if is_sig else OI_DARK,
            fontweight="bold" if is_sig else "normal",
            bbox={"boxstyle": "round,pad=0.14", "fc": "#ECFDF5" if is_sig else "#F8FAFC", "ec": OI_GREEN if is_sig else OI_GRAY, "lw": 0.55},
        )
    ax_c1.set_xticks(xb)
    ax_c1.set_xticklabels([f"NICO++\n(Picked: {picked_short[0]})", f"Terra Inc.\n(Picked: {picked_short[1]})"], fontsize=7.1)
    ax_c1.set_ylim(60.0, 82.9)
    ax_c1.set_ylabel("Held-Out TEST Macro $\\pm$ SD (%, $\\uparrow$)")
    ax_c1.set_title("(c-i) Held-Out TEST Accuracy", fontweight="bold", fontsize=8.8)
    ax_c1.grid(axis="y", zorder=1)
    ax_c1.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.95, fontsize=6.15)

    # Right subpanel (c2): Held-Out TEST Max Regret (pp, down)
    b1 = ax_c2.bar(xb - bw_c, fixed_reg, width=bw_c, color=OI_GRAY, edgecolor=OI_DARK, linewidth=0.45, alpha=0.86, label="Fixed-FedPer")
    b2 = ax_c2.bar(xb, alg1_reg, width=bw_c, color=OI_GREEN, edgecolor=OI_DARK, linewidth=0.45, alpha=0.90, label="Common Choice (3 Rules)")
    b3 = ax_c2.bar(xb + bw_c, orac_reg, width=bw_c, color=OI_PINK, edgecolor=OI_DARK, linewidth=0.45, alpha=0.84, label="Pool Oracle")
    for bar_grp in (b1, b2, b3):
        for bi in bar_grp:
            hv = bi.get_height()
            ax_c2.text(bi.get_x() + bi.get_width() / 2.0, hv + 0.06, f"{hv:.2f}", ha="center", va="bottom", fontsize=6.3, color=OI_DARK)

    for idx_b, (txt, is_sig) in enumerate(reg_badges):
        ax_c2.text(
            float(idx_b), 3.30, txt, ha="center", va="center", fontsize=5.95,
            color=OI_GREEN if is_sig else OI_DARK,
            fontweight="bold" if is_sig else "normal",
            bbox={"boxstyle": "round,pad=0.14", "fc": "#ECFDF5" if is_sig else "#F8FAFC", "ec": OI_GREEN if is_sig else OI_GRAY, "lw": 0.55},
        )
    ax_c2.set_xticks(xb)
    ax_c2.set_xticklabels(["NICO++\n(TEST)", "Terra Inc.\n(TEST)"], fontsize=7.3)
    ax_c2.set_ylim(0.0, 4.38)
    ax_c2.set_ylabel("Worst-Site Loss $R_{\\mathrm{test}}^*$ (pp, $\\downarrow$)")
    ax_c2.set_title("(c-ii) Held-Out TEST Worst-Site Loss", fontweight="bold", fontsize=8.8)
    ax_c2.grid(axis="y", zorder=1)
    ax_c2.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.95, fontsize=6.3)

    # -------------------------------------------------------------------------
    # Panel (d): Clean Half-Violin + Offset White-Core Boxplot (ZERO black smudge!)
    # -------------------------------------------------------------------------
    ax_d = fig.add_subplot(gs_bot[0, 2])
    positions = [0.0, 1.0, 2.35, 3.35]
    scaled_data = []
    raw_maxes = []
    fill_cols = [OI_SKY, OI_BLUE, OI_ORANGE, OI_VERMILION]

    interior_sizes = []
    for ds in ["nicopp", "terraincognita"]:
        pool = manifest["blind_holdout_datasets"][ds]["algorithm1_selection"]["deduplicated_pool"]
        cand_v = manifest["blind_holdout_datasets"][ds]["algorithm1_selection"]["candidate_summaries"]
        rep_t = blind_report["datasets"][ds]["per_arm_3seed_test_summary"]
        silos = sorted(cand_v["D_fedper"]["per_silo_acc"].keys())
        vs = {m: {k: (100.0 * v if v <= 1.05 else v) for k, v in cand_v[m]["per_silo_acc"].items()} for m in pool}
        ts = {m: {k: (100.0 * v if v <= 1.05 else v) for k, v in rep_t[m]["per_domain_mean"].items()} for m in pool}
        eps_raw = [abs(vs[m][k] - ts[m][k]) for k in silos for m in pool]
        del_raw = [
            abs((vs[m1][k] - vs[m2][k]) - (ts[m1][k] - ts[m2][k]))
            for k in silos
            for i, m1 in enumerate(pool)
            for m2 in pool[i + 1:]
        ]
        anc_v = float(np.mean(list(vs["D_fedper"].values())))
        anc_t = float(np.mean(list(ts["D_fedper"].values())))
        d_mac = max(abs((float(np.mean(list(vs[m].values()))) - anc_v) - (float(np.mean(list(ts[m].values()))) - anc_t)) for m in pool)
        s_int = {"D_fedper"} | {m for m in pool if float(np.mean(list(ts[m].values()))) - anc_t >= d_mac}
        interior_sizes.append(len(s_int))
        raw_maxes.extend([max(eps_raw), max(del_raw)])
        scaled_data.extend([np.array(eps_raw) * 4.0, np.array(del_raw) * 2.0])

    ax_d.axvspan(1.68, 3.95, color="#F8FAFC", alpha=0.90, zorder=0)
    ax_d.axvline(1.68, color=OI_GRAY, lw=0.85, ls="--", zorder=1)

    rng = np.random.default_rng(42)
    for idx, (pos, arr, col) in enumerate(zip(positions, scaled_data, fill_cols)):
        # Half-violin clipped strictly to the LEFT of pos - 0.04
        parts = ax_d.violinplot([arr], positions=[pos - 0.06], widths=0.52, showmeans=False, showextrema=False, showmedians=False)
        for pc in parts["bodies"]:
            m_path = pc.get_paths()[0]
            m_path.vertices[:, 0] = np.minimum(m_path.vertices[:, 0], pos - 0.06)
            pc.set_facecolor(col)
            pc.set_edgecolor(col)
            pc.set_alpha(0.32)
            pc.set_zorder(2)
        # Light translucent jittered points strictly on the left side [pos - 0.23, pos - 0.09]
        jit = rng.uniform(-0.23, -0.09, size=len(arr))
        pt_alpha = 0.48 if len(arr) < 60 else 0.26
        ax_d.scatter(pos + jit, arr, s=9, color=col, edgecolors="none", alpha=pt_alpha, zorder=3)
        # Crisp unobstructed white-core boxplot shifted slightly right at pos + 0.11!
        bp = ax_d.boxplot(
            [arr],
            positions=[pos + 0.11],
            widths=0.20,
            patch_artist=True,
            showfliers=False,
            whis=(0, 100),  # exact min-to-max whiskers so worst-case bound is visually exact!
            medianprops={"color": col, "lw": 1.6},
            boxprops={"facecolor": "white", "edgecolor": OI_DARK, "lw": 0.85},
            whiskerprops={"color": OI_DARK, "lw": 0.8},
            capprops={"color": OI_DARK, "lw": 0.85},
            zorder=5,
        )

    # Downward bound-reduction annotations (computed dynamically from observed tables)
    n_e4, n_d2 = 4.0 * raw_maxes[0], 2.0 * raw_maxes[1]
    t_e4, t_d2 = 4.0 * raw_maxes[2], 2.0 * raw_maxes[3]
    ax_d.annotate("", xy=(1.11, n_d2 + 0.2), xytext=(0.11, n_e4),
                  arrowprops={"arrowstyle": "->", "color": OI_BLUE, "lw": 1.1, "ls": "--"}, zorder=6)
    ax_d.text(0.54, n_e4 + 1.3, f"${n_e4:.1f} \\to {n_d2:.1f}$ pp ($|\\mathcal{{S}}|={interior_sizes[0]}$)", ha="center", fontsize=6.65, fontweight="bold", color=OI_BLUE)

    ax_d.annotate("", xy=(3.46, t_d2 + 0.2), xytext=(2.46, t_e4),
                  arrowprops={"arrowstyle": "->", "color": OI_VERMILION, "lw": 1.1, "ls": "--"}, zorder=6)
    ax_d.text(2.86, t_e4 + 1.3, f"${t_e4:.1f} \\to {t_d2:.1f}$ pp ($|\\mathcal{{S}}|={interior_sizes[1]}$)", ha="center", fontsize=6.65, fontweight="bold", color=OI_VERMILION)

    ax_d.set_xticks(positions)
    ax_d.set_xticklabels(["NICO++\nNaive ($4\\hat{\\epsilon}$)", "NICO++\nPaired ($2\\hat{\\delta}$)", "Terra\nNaive ($4\\hat{\\epsilon}$)", "Terra\nPaired ($2\\hat{\\delta}$)"], fontsize=7.0)
    ax_d.set_xlim(-0.48, 3.82)
    ax_d.set_ylim(-0.6, 27.8)
    ax_d.set_ylabel("Post-Test Table Error (pp, $\\downarrow$)")
    ax_d.set_title("(d) Post-Test Table Discrepancies ($4\\hat{\\epsilon}$ vs. $2\\hat{\\delta}$)", fontweight="bold", fontsize=8.8)
    ax_d.grid(axis="y", zorder=1)

    _save(fig, out_dir, "Fig4_Consortium_Regret_and_Blind_Confirmation")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ledger-json", type=Path, required=True)
    parser.add_argument("--manifest-json", type=Path, required=True)
    parser.add_argument("--blind-test-report", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    _setup_style()
    runs = json.loads(args.ledger_json.read_text(encoding="utf-8"))
    manifest = json.loads(args.manifest_json.read_text(encoding="utf-8"))
    blind_report = json.loads(args.blind_test_report.read_text(encoding="utf-8"))

    built_fig1 = build_fig1_framework(args.out_dir)
    build_fig2_localization(runs, args.out_dir)
    build_fig3_rq3(runs, args.out_dir)
    build_fig4_regret_and_blind(runs, manifest, blind_report, args.out_dir)
    outputs = "Fig1 PDF and Fig2-Fig4 PDF+PNG" if built_fig1 else "Fig2-Fig4 PDF+PNG"
    print(f"[FIGURES READY] {outputs} in {args.out_dir}")


if __name__ == "__main__":
    main()
