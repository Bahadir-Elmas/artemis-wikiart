"""Interpretability study: Figure 1, artist-inclusive and artist-disjoint 10-NN movement accuracy (reads saved results only).

Input  results/interpretability/interp01_neighbours.xlsx (sheet "summary")
Output results/interpretability/interp13_figure1.png (and .pdf)
Usage  python interpretability/interp13_figure1.py
"""
import argparse
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

INCL, DISJ, INK, MUTED = "#c0504d", "#1f4e79", "#0b0b0b", "#52514e"
ORDER = ["ResNet50", "ConvNeXt-L IN-22k", "DINOv2 ViT-L/14", "DINOv3 ViT-L/16", "CLIP ViT-L/14", "CLIP ViT-H/14",
         "ConvNeXt-L CLIP", "ConvNeXt-L CLIP 320", "SigLIP2 224", "SigLIP2 So400m/16"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("ARTEMIS_ROOT", "."))
    a = ap.parse_args()
    d = Path(a.root).resolve() / "results" / "interpretability"
    s = pd.read_excel(d / "interp01_neighbours.xlsx", sheet_name="summary").set_index("encoder").loc[ORDER]
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 8, "axes.edgecolor": MUTED,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(6.0, 4.2))
    y = list(range(len(ORDER)))[::-1]
    for col, c, lab, dy in [("knn_acc_leaky", INCL, "same-artist neighbors allowed (artist-inclusive)", 0.12),
                            ("knn_acc_artist_disjoint", DISJ, "same-artist neighbors excluded (artist-disjoint)", -0.12)]:
        v, lo, hi = s[col], s[col + "_lo"], s[col + "_hi"]
        ax.errorbar(v, [yy + dy for yy in y], xerr=[v - lo, hi - v], fmt="o", ms=5, color=c, mec="white", mew=0.8,
                    elinewidth=1.3, capsize=2, label=lab)
    ax.set_yticks(y, ORDER)
    ax.set_xlabel("10-NN movement accuracy (%), 95% CI (artist-level cluster bootstrap)")
    ax.set_xlim(30, 80)
    ax.grid(axis="x", color="#e6e5e0", lw=0.6)
    ax.tick_params(axis="y", length=0)
    ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=1)
    fig.savefig(d / "interp13_figure1.png", dpi=300, bbox_inches="tight")
    fig.savefig(d / "interp13_figure1.pdf", bbox_inches="tight")
    print("written:", d / "interp13_figure1.png")


if __name__ == "__main__":
    main()
