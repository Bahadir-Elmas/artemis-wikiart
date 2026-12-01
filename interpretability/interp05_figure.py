"""Interpretability study, step 2: main figure for the artist-direction removal (reads saved results only).

(a), (b)  SigLIP2 So400m/16: movement accuracy against the share of feature variance removed, for artist directions
          and for the same number of top principal directions (PCA); random directions and LEACE as reference points.
          (a) trained linear classifier, (b) 10-NN vote. 95% CIs: artist-level cluster bootstrap.
(c), (d)  all 10 encoders: artist 128 minus variance-matched PCA (primary comparison), (c) linear classifier,
          (d) 10-NN; same horizontal scale in both panels. 95% CIs: paired artist-level bootstrap (10,000).

Input  results/interpretability/interp03_probe.xlsx, results/interpretability/interp04_stats.xlsx
Output results/interpretability/interp05_removal_figure.png (and .pdf)
Usage  python interpretability/interp05_figure.py
"""
import argparse
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ARTIST, PCA, RANDOM, INK, MUTED = "#2a78d6", "#eb6834", "#9a9893", "#0b0b0b", "#52514e"
GROUPS = [("ImageNet", ["ResNet50", "ConvNeXt-L IN-22k"]),
          ("Self-supervised", ["DINOv2 ViT-L/14", "DINOv3 ViT-L/16"]),
          ("Image\u2013text", ["CLIP ViT-L/14", "CLIP ViT-H/14", "ConvNeXt-L CLIP", "ConvNeXt-L CLIP 320",
                              "SigLIP2 224", "SigLIP2 So400m/16"])]
EXAMPLE = "SigLIP2 So400m/16"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("ARTEMIS_ROOT", "."))
    a = ap.parse_args()
    d = Path(a.root).resolve() / "results" / "interpretability"
    rem = pd.read_excel(d / "interp03_probe.xlsx", sheet_name="removal")
    prim = pd.read_excel(d / "interp04_stats.xlsx", sheet_name="primary")

    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(7.2, 7.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.25], hspace=0.42, wspace=0.32)

    # (a), (b) example encoder curves
    r = rem[rem.encoder == EXAMPLE].set_index("setting")
    for k, (m, title) in enumerate([("linear", "(a) Linear readout"), ("knn10", "(b) 10-NN vote")]):
        ax = fig.add_subplot(gs[0, k])
        for kind, col, lab in [("artist", ARTIST, "artist directions"), ("pca", PCA, "top principal directions")]:
            s = pd.concat([r.loc[["none"]], r[r.kind == kind]]).sort_values("removed_variance_pct")
            ax.plot(s.removed_variance_pct, s[m], "-", color=col, lw=2, label=lab, zorder=2)
            ax.errorbar(s.removed_variance_pct, s[m], yerr=[s[m] - s[m + "_lo"], s[m + "_hi"] - s[m]], fmt="o",
                        ms=4.5, color=col, mec="white", mew=1, capsize=0, elinewidth=1, zorder=3)
            for st, row in (s.iloc[1:].iterrows() if k == 0 else []):
                ax.annotate(st.split()[-1], (row.removed_variance_pct, row[m]), xytext=(-14, -11) if kind == "pca" else (4, 4),
                            textcoords="offset points", fontsize=6.5, color=MUTED)
        rr = r[r.kind == "random"]
        ax.plot(rr.removed_variance_pct, rr[m], "^", ms=5, color=RANDOM, label="random directions", zorder=3)
        le = r.loc["movement LEACE"]
        ax.plot(le.removed_variance_pct, le[m], "X", ms=7, color=INK, mec="white", mew=0.8,
                label="LEACE (movement erased)", zorder=4)
        ax.set_title(f"{title}: {EXAMPLE}", fontsize=8, loc="left", color=INK)
        ax.set_xlabel("feature variance removed (%)")
        ax.set_ylabel("artist-disjoint movement accuracy (%)")
        ax.set_xlim(-3, 95)
        ax.set_ylim(15, 62)
        ax.grid(axis="y", color="#e6e5e0", lw=0.6)
        if k == 1:
            ax.legend(frameon=False, fontsize=6.5, loc="lower left")

    # (c), (d) primary comparison for all encoders
    order = [e for _, es in GROUPS for e in es]
    ypos, y, labels = {}, 0, []
    for g, es in GROUPS:
        for e in es:
            ypos[e] = y
            y -= 1
        y -= 0.8
    for k, (meas, title) in enumerate([("linear movement acc.", "(c) Linear readout"),
                                       ("10-NN movement acc.", "(d) 10-NN vote")]):
        ax = fig.add_subplot(gs[1, k])
        p = prim[(prim.measure == meas) & prim.comparison.str.startswith("artist 128")].set_index("encoder")
        for e in order:
            row = p.loc[e]
            ax.errorbar(row.difference, ypos[e], xerr=[[row.difference - row.ci_lo], [row.ci_hi - row.difference]],
                        fmt="o", ms=5, color=ARTIST, mec="white", mew=1, elinewidth=1.4, capsize=0)
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.set_xlim(-5, 21)
        ax.set_yticks([ypos[e] for e in order], order if k == 0 else [])
        for g, es in GROUPS:
            if k == 0:
                ax.text(-0.02, ypos[es[0]] + 0.75, g, transform=ax.get_yaxis_transform(), ha="right", fontsize=7,
                        color=INK, fontweight="bold")
        ax.set_title(title, fontsize=8, loc="left", color=INK)
        ax.set_xlabel("artist 128 minus variance-matched PCA\n(movement accuracy, points)")
        ax.grid(axis="x", color="#e6e5e0", lw=0.6)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    fig.savefig(d / "interp05_removal_figure.png", dpi=300, bbox_inches="tight")
    fig.savefig(d / "interp05_removal_figure.pdf", bbox_inches="tight")
    print("written:", d / "interp05_removal_figure.png")


if __name__ == "__main__":
    main()
