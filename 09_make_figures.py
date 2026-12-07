
# -*- coding: utf-8 -*-
"""
Publication-quality figures for Water Research revision.
Input: CSV files only.
Output: PNG (600 dpi) + PDF (vector format).
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ============================================================
# 1. PATHS
# ============================================================

OUT = os.path.abspath("./revision_outputs")   # written by 08_revision_analyses.py
FIG = os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)

NAMES = {
    "XGBoost": "Optimized XGBoost",
    "CatBoost": "Optimized CatBoost"
}

COL = {
    "XGBoost": "tab:blue",
    "CatBoost": "tab:orange"
}

# ============================================================
# 2. GLOBAL PUBLICATION STYLE
# ============================================================

plt.rcParams.update({

    # Font
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 11,

    # Axis labels
    "axes.labelsize": 12,
    "axes.labelweight": "normal",

    # Titles
    "axes.titlesize": 12,
    "axes.titleweight": "bold",

    # Tick labels
    "xtick.labelsize": 10.5,
    "ytick.labelsize": 10.5,

    # Legend
    "legend.fontsize": 10,
    "legend.title_fontsize": 10,

    # Lines
    "lines.linewidth": 1.8,
    "lines.markersize": 6,

    # Axes
    "axes.linewidth": 1.0,
    "xtick.major.width": 1.0,
    "ytick.major.width": 1.0,
    "xtick.major.size": 4,
    "ytick.major.size": 4,
    "xtick.direction": "out",
    "ytick.direction": "out",

    # Grid
    "grid.linewidth": 0.6,
    "grid.alpha": 0.25,

    # Figure
    "figure.dpi": 150,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,

    # Background
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white"
})


def need(name):
    p = os.path.join(OUT, name)

    if not os.path.exists(p):
        raise SystemExit(
            f"Missing {p}. Run 08_revision_analyses.py first."
        )

    return pd.read_csv(p)


def style_axis(ax):
    """Apply consistent publication styling to an axis."""

    ax.tick_params(
        axis="both",
        which="major",
        direction="out",
        length=4,
        width=1,
        pad=5
    )

    for spine in ax.spines.values():
        spine.set_linewidth(1.0)

    ax.grid(
        True,
        linestyle="-",
        alpha=0.22,
        linewidth=0.6
    )

    ax.set_axisbelow(True)


def save_figure(fig, filename):
    """Save both high-resolution PNG and vector PDF."""

    png_path = os.path.join(FIG, filename + ".png")
    pdf_path = os.path.join(FIG, filename + ".pdf")

    fig.savefig(
        png_path,
        dpi=600,
        bbox_inches="tight",
        facecolor="white"
    )

    fig.savefig(
        pdf_path,
        format="pdf",
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)

    print("Saved:", filename)


# ============================================================
# 3. FIGURE 4: TEST CALIBRATION
# ============================================================

def figure4(L1):

    fig, ax = plt.subplots(figsize=(6.2, 6.0))

    for m in NAMES:

        c = L1[
            (L1.scope == "test") &
            (L1.model == m)
        ].dropna(subset=["mean_pred"])

        c = c.sort_values("mean_pred")

        ax.plot(
            c.mean_pred,
            c.obs_freq,
            "o-",
            color=COL[m],
            linewidth=2.0,
            markersize=6,
            markeredgecolor="white",
            markeredgewidth=0.6,
            label=NAMES[m]
        )

        ax.fill_between(
            c.mean_pred,
            c.ci_lo,
            c.ci_hi,
            color=COL[m],
            alpha=0.16,
            linewidth=0
        )

    ax.plot(
        [0, 1],
        [0, 1],
        "--",
        color="black",
        linewidth=1.5,
        label="Perfect calibration"
    )

    ax.set_xlabel("Mean predicted probability", labelpad=8)
    ax.set_ylabel("Observed frequency", labelpad=8)

    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.03, 1.03)

    ax.set_title("Calibration on the test set", pad=12)

    ax.legend(
        loc="upper left",
        frameon=False,
        handlelength=2.5,
        labelspacing=0.7
    )

    style_axis(ax)

    fig.tight_layout()

    save_figure(
        fig,
        "Figure4_calibration_test"
    )


# ============================================================
# 4. FIGURE 5: THRESHOLD OPTIMIZATION AND BOOTSTRAP
# ============================================================

def figure5(st, dr, L3):

    fig, ax = plt.subplots(
        2, 2,
        figsize=(12.5, 10.0)
    )

    # --------------------------------------------------------
    # Panel (a): Threshold optimization
    # --------------------------------------------------------

    for m in NAMES:

        ax[0, 0].plot(
            L3.threshold,
            L3[f"{m}_F1"],
            color=COL[m],
            linewidth=2.2,
            label=NAMES[m]
        )

    ax[0, 0].set_title(
        "(a) Validation threshold optimization",
        pad=10
    )

    ax[0, 0].set_xlabel("Probability threshold", labelpad=7)
    ax[0, 0].set_ylabel("F1-score", labelpad=7)

    ax[0, 0].legend(
        frameon=False,
        loc="best"
    )

    # --------------------------------------------------------
    # Panels (b) and (c): Bootstrap uncertainty
    # --------------------------------------------------------

    for a, metric, lab, title in (

        (
            ax[0, 1],
            "PR_AUC",
            "PR-AUC",
            "(b) Bootstrap PR-AUC uncertainty"
        ),

        (
            ax[1, 0],
            "ROC_AUC",
            "ROC-AUC",
            "(c) Bootstrap ROC-AUC uncertainty"
        )
    ):

        for k, m in enumerate(NAMES):

            h = st[
                (st.metric == f"{m}_{metric}") &
                (st.bootstrap == "catchment + month-block")
            ].iloc[0]

            nv = st[
                (st.metric == f"{m}_{metric}") &
                (st.bootstrap == "naive day-level")
            ].iloc[0]

            # Hierarchical block bootstrap
            a.errorbar(
                k - 0.07,
                h.point,
                yerr=[
                    [h.point - h.CI_lo],
                    [h.CI_hi - h.point]
                ],
                fmt="o",
                color=COL[m],
                markersize=7,
                capsize=5,
                capthick=1.4,
                elinewidth=1.6,
                label=(
                    "Hierarchical block bootstrap"
                    if k == 0 else None
                )
            )

            # Naive bootstrap
            a.errorbar(
                k + 0.07,
                nv.point,
                yerr=[
                    [nv.point - nv.CI_lo],
                    [nv.CI_hi - nv.point]
                ],
                fmt="s",
                color="grey",
                markersize=6,
                capsize=5,
                capthick=1.2,
                elinewidth=1.4,
                label=(
                    "Naive day-level bootstrap"
                    if k == 0 else None
                )
            )

        a.set_xticks([0, 1])

        a.set_xticklabels(
            list(NAMES.values()),
            rotation=20,
            ha="right"
        )

        a.set_xlim(-0.5, 1.5)
        a.set_ylabel(lab, labelpad=7)
        a.set_title(title, pad=10)

    ax[0, 1].legend(
        fontsize=9.5,
        frameon=False,
        loc="lower center"
    )

    # --------------------------------------------------------
    # Panel (d): Paired bootstrap comparison
    # --------------------------------------------------------

    d = dr["PR_AUC_diff"].dropna().values

    lo, hi = np.percentile(
        d,
        [2.5, 97.5]
    )

    p2 = 2 * min(
        (d <= 0).mean(),
        (d >= 0).mean()
    )

    ax[1, 1].hist(
        d,
        bins=40,
        color="tab:blue",
        edgecolor="white",
        linewidth=0.5,
        alpha=0.85
    )

    ax[1, 1].axvline(
        0,
        linestyle="--",
        color="black",
        linewidth=1.5
    )

    ax[1, 1].set_title(
        "(d) Paired bootstrap comparison",
        pad=10
    )

    ax[1, 1].set_xlabel(
        "PR-AUC difference (XGBoost - CatBoost)",
        labelpad=7
    )

    ax[1, 1].set_ylabel(
        "Frequency",
        labelpad=7
    )

    annotation = (
        f"Mean = {d.mean():.3f}\n"
        f"95% CI [{lo:.3f}, {hi:.3f}]\n"
        f"Two-sided p = {p2:.3f}"
    )

    ax[1, 1].text(
        0.97,
        0.95,
        annotation,
        transform=ax[1, 1].transAxes,
        ha="right",
        va="top",
        fontsize=10,
        linespacing=1.5
    )

    # --------------------------------------------------------
    # Apply consistent styling
    # --------------------------------------------------------

    for a in ax.flat:
        style_axis(a)

    fig.tight_layout(
        pad=2.0,
        h_pad=2.5,
        w_pad=2.0
    )

    save_figure(
        fig,
        "Figure5_threshold_bootstrap"
    )


# ============================================================
# 5. FIGURE 9: TRANSFER CALIBRATION
# ============================================================

def figure9(L1, L2):

    fig, ax = plt.subplots(
        1, 3,
        figsize=(17.0, 5.8)
    )

    # --------------------------------------------------------
    # Panel (a): Pooled transfer calibration
    # --------------------------------------------------------

    for m in NAMES:

        c = L1[
            (L1.scope == "transfer") &
            (L1.model == m)
        ].dropna(subset=["mean_pred"])

        c = c.sort_values("mean_pred")

        ax[0].plot(
            c.mean_pred,
            c.obs_freq,
            "o-",
            color=COL[m],
            linewidth=2.0,
            markersize=5,
            label=f"{NAMES[m]} (transfer)"
        )

        ax[0].fill_between(
            c.mean_pred,
            c.ci_lo,
            c.ci_hi,
            color=COL[m],
            alpha=0.15,
            linewidth=0
        )

        t = L1[
            (L1.scope == "test") &
            (L1.model == m)
        ].dropna(subset=["mean_pred"])

        t = t.sort_values("mean_pred")

        ax[0].plot(
            t.mean_pred,
            t.obs_freq,
            "--",
            color=COL[m],
            alpha=0.65,
            linewidth=1.5,
            label=f"{NAMES[m]} (test)"
        )

    ax[0].plot(
        [0, 1],
        [0, 1],
        ":",
        color="black",
        linewidth=1.5,
        label="Perfect calibration"
    )

    ax[0].set_title(
        "(a) Pooled transfer calibration",
        pad=10
    )

    ax[0].legend(
        fontsize=9,
        frameon=False,
        loc="upper left",
        labelspacing=0.5
    )

    # --------------------------------------------------------
    # Panels (b) and (c): Per-gauge calibration
    # --------------------------------------------------------

    cmap = plt.get_cmap("tab10")

    gauges = sorted(L2.gauge.unique())

    for a, m, lab in (

        (
            ax[1],
            "XGBoost",
            "(b) Optimized XGBoost"
        ),

        (
            ax[2],
            "CatBoost",
            "(c) Optimized CatBoost"
        )
    ):

        for k, g in enumerate(gauges):

            c = L2[
                (L2.model == m) &
                (L2.gauge == g)
            ].sort_values("bin_lo")

            if len(c):

                a.plot(
                    c.mean_pred,
                    c.obs_freq,
                    "o-",
                    color=cmap(k % 10),
                    markersize=4.5,
                    linewidth=1.5,
                    label=str(int(g))
                )

        a.plot(
            [0, 1],
            [0, 1],
            ":",
            color="black",
            linewidth=1.5
        )

        a.set_title(
            lab,
            pad=10
        )

        a.legend(
            title="Gauge",
            fontsize=9,
            title_fontsize=10,
            frameon=False,
            loc="upper left"
        )

    # --------------------------------------------------------
    # Common formatting
    # --------------------------------------------------------

    for a in ax:

        a.set_xlabel(
            "Mean predicted probability",
            labelpad=7
        )

        a.set_ylabel(
            "Observed frequency",
            labelpad=7
        )

        a.set_xlim(-0.03, 1.03)
        a.set_ylim(-0.03, 1.03)

        style_axis(a)

    fig.tight_layout(
        pad=1.8,
        w_pad=2.0
    )

    save_figure(
        fig,
        "Figure9_calibration_transfer"
    )


# ============================================================
# 6. LOAD DATA AND GENERATE FIGURES
# ============================================================

L1 = need("L1_reliability_pooled.csv")
L2 = need("L2_reliability_per_gauge.csv")
L3 = need("L3_f1_vs_threshold.csv")

st = need("D_bootstrap_test.csv")
dr = need("D_bootstrap_draws_test.csv")

figure4(L1)
figure5(st, dr, L3)
figure9(L1, L2)

print("\nAll figures generated successfully.")
print("Output directory:", FIG)

print("\nGenerated files:")

for f in sorted(os.listdir(FIG)):
    print(" -", f)
