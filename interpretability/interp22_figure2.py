"""Interpretability study: Figure 2 of the revised paper (reads saved results only).

Author: Bahadır Elmas

Movement accuracy against the share of the feature variance removed, for the five readouts (ridge, logistic
regression, RBF kernel ridge, neural network, 10-NN vote) and five kinds of removed directions (artist directions,
top principal directions, movement-centred principal components, shuffled-label directions, random directions),
r = 16, 32, 64, 128 and 256. One model (SigLIP2 So400m/16) with 95% confidence bands (artist-level cluster
bootstrap); with --mean, the mean of the ten models without bands (Table S6 of the Supplementary Materials gives
these means).

Input   results/interpretability/interp22_readouts_W.xlsx (sheet "W_sweep", written by interp22_readouts.py
        --parts W)
Output  results/interpretability/interp22_figure2[_mean][_tr].png (and .pdf)
Usage   python interpretability/interp22_figure2.py [--lang tr] [--mean]
"""
import argparse
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ORDER = ["ResNet50", "ConvNeXt-L IN-22k", "DINOv2 ViT-L/14", "DINOv3 ViT-L/16", "CLIP ViT-L/14", "CLIP ViT-H/14",
         "ConvNeXt-L CLIP", "ConvNeXt-L CLIP 320", "SigLIP2 224", "SigLIP2 So400m/16"]
COL = {"artist": "#2a78d6", "pca": "#eb6834", "wmpca": "#1f9e6e", "shuffle": "#8a5cc2", "random": "#9a9893"}
MK = {"artist": "o", "pca": "o", "wmpca": "s", "shuffle": "D", "random": "^"}
LB = {"en": {"artist": "artist directions", "pca": "top principal directions", "wmpca": "movement-centered PCA",
             "shuffle": "shuffled-label directions", "random": "random directions",
             "x": "feature variance removed (%)", "y": "artist-disjoint movement accuracy (%)",
             "mean": "mean of the models"},
      "tr": {"artist": "ressam yönleri", "pca": "en büyük varyans yönleri", "wmpca": "akım merkezli PCA",
             "shuffle": "karıştırılmış etiket yönleri", "random": "rastgele yönler",
             "x": "silinen özellik varyansı (%)", "y": "ressam ayrık akım doğruluğu (%)",
             "mean": "modellerin ortalaması"}}
TT = {"en": {"linear": "Linear (ridge)", "logreg": "Logistic regression", "krr": "Kernel ridge (RBF)",
             "mlp": "Neural network", "knn10": "10-NN vote"},
      "tr": {"linear": "Doğrusal (ridge)", "logreg": "Lojistik regresyon", "krr": "Çekirdekli ridge (RBF)",
             "mlp": "Sinir ağı", "knn10": "10-NN oylaması"}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("ARTEMIS_ROOT", "."))
    ap.add_argument("--results", default=None,
                    help="folder with interp22_readouts_W.xlsx (default results/interpretability)")
    ap.add_argument("--lang", choices=("en", "tr"), default="en")
    ap.add_argument("--mean", action="store_true", help="mean of the ten models instead of SigLIP2 So400m/16")
    a = ap.parse_args()
    d = Path(a.results) if a.results else Path(a.root).resolve() / "results" / "interpretability"
    lb, tt = LB[a.lang], TT[a.lang]
    sw = pd.read_excel(d / "interp22_readouts_W.xlsx", sheet_name="W_sweep")
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    reads = [r for r in ("linear", "logreg", "krr", "mlp", "knn10") if r in set(sw.readout)]
    models = [m for m in ORDER if m in set(sw.encoder)]
    ex = "SigLIP2 So400m/16" if "SigLIP2 So400m/16" in models else models[-1]
    fig, grid = plt.subplots(2, 3, figsize=(7.2, 5.0), sharey=True)
    axs = grid.ravel()[:len(reads)]
    for extra in grid.ravel()[len(reads):]:
        extra.axis("off")
    for ax, rd in zip(axs, reads):
        for kind in ("artist", "pca", "wmpca", "shuffle", "random"):
            if a.mean:
                g = sw[(sw.readout == rd) & (sw.kind.isin([kind, "none"]))]
                g = g.groupby("r").agg(x=("removed_total_pct", "mean"), y=("overall", "mean")).reset_index()
                g = g.sort_values("x")
                ax.plot(g.x, g.y, "-", marker=MK[kind], ms=3, color=COL[kind], lw=1.4, label=lb[kind])
            else:
                g = sw[(sw.encoder == ex) & (sw.readout == rd) & (sw.kind.isin([kind, "none"]))].sort_values(
                    "removed_total_pct")
                ax.fill_between(g.removed_total_pct, g.overall_lo, g.overall_hi, color=COL[kind], alpha=0.15, lw=0)
                ax.plot(g.removed_total_pct, g.overall, "-", marker=MK[kind], ms=3, color=COL[kind], lw=1.4,
                        label=lb[kind])
        ax.set_title(tt[rd], fontsize=8.5)
        ax.set_xlabel(lb["x"])
        ax.set_xlim(-3, 103)
        ax.grid(axis="y", color="#e4e3df", lw=0.6)
    for ax in grid[:, 0]:
        ax.set_ylabel(lb["y"])
    h, l_ = axs[0].get_legend_handles_labels()
    grid.ravel()[-1].legend(h, l_, loc="center", frameon=False, fontsize=8,
                            title=(lb["mean"] if a.mean else ex), title_fontsize=8)
    fig.tight_layout()
    stem = "interp22_figure2" + ("_mean" if a.mean else "") + ("_tr" if a.lang == "tr" else "")
    fig.savefig(d / f"{stem}.png", dpi=300, bbox_inches="tight", metadata={"Author": "Bahadır Elmas"})
    fig.savefig(d / f"{stem}.pdf", bbox_inches="tight", metadata={"Author": "Bahadır Elmas"})
    plt.close(fig)
    print("written:", d / f"{stem}.png")


if __name__ == "__main__":
    main()
