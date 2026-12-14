"""Interpretability study: Figure 3 of the revised paper (reads saved results only).

Author: Bahadır Elmas

Removal of the 128 artist directions minus removal of each control, in all ten models and for three readouts:
(a) linear readout, (b) 10-NN vote, (c) neural network. Controls: variance-matched principal components (primary
comparison), movement-centred principal components and shuffled-label directions. Overall accuracy in points, 95%
confidence intervals (artist-level paired cluster bootstrap).

Input   results/interpretability/interp16_controls.xlsx (sheet "contrasts", written by interp16_controls.py)
Output  results/interpretability/interp16_figure3[_tr].png (and .pdf)
Usage   python interpretability/interp16_figure3.py [--lang tr]
"""
import argparse
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

PCA, MC, SH, INK, MUTED, GRID = "#eb6834", "#1f9e6e", "#8a5cc2", "#0b0b0b", "#52514e", "#e6e5e0"
TXT = {"en": dict(a="(a) Linear readout", b="(b) 10-NN vote", c="(c) Neural network",
                  xd="artist 128 minus control\n(movement accuracy, points)",
                  vp="vs. variance-matched PCA", vm="vs. movement-centered PCA", vs="vs. shuffled labels",
                  groups=["ImageNet", "Self-supervised", "Image–text"]),
       "tr": dict(a="(a) Doğrusal okuyucu", b="(b) 10-NN oylaması", c="(c) Sinir ağı",
                  xd="ressam 128 eksi kontrol\n(akım doğruluğu, puan)",
                  vp="varyansı eşitlenmiş PCA'ya göre", vm="akım merkezli PCA'ya göre",
                  vs="karıştırılmış etiketlere göre",
                  groups=["ImageNet", "Öz denetimli", "Görüntü–metin"])}
MODELS = [["ResNet50", "ConvNeXt-L IN-22k"],
          ["DINOv2 ViT-L/14", "DINOv3 ViT-L/16"],
          ["CLIP ViT-L/14", "CLIP ViT-H/14", "ConvNeXt-L CLIP", "ConvNeXt-L CLIP 320", "SigLIP2 224",
           "SigLIP2 So400m/16"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("ARTEMIS_ROOT", "."))
    ap.add_argument("--results", default=None,
                    help="folder with interp16_controls.xlsx (default results/interpretability)")
    ap.add_argument("--lang", choices=("en", "tr"), default="en")
    a = ap.parse_args()
    d = Path(a.results) if a.results else Path(a.root).resolve() / "results" / "interpretability"
    T = TXT[a.lang]
    groups = list(zip(T["groups"], MODELS))
    con = pd.read_excel(d / "interp16_controls.xlsx", sheet_name="contrasts")
    con = con[con.measure == "overall"]
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "pdf.fonttype": 42})
    ypos, y = {}, 0.0
    for _, es in groups:
        for e in es:
            ypos[e] = y
            y -= 1
        y -= 0.8
    order = [e for _, es in groups for e in es]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 4.4), sharey=True)
    for ax, cm, title in zip(axs, ("D_linear", "D_knn10", "D_mlp"), (T["a"], T["b"], T["c"])):
        for i, e in enumerate(order):
            for ctrl, col, mk, off, lab in (("pca_matched", PCA, "o", 0.25, T["vp"]),
                                            ("wmpca_matched", MC, "s", 0.0, T["vm"]),
                                            ("shuffled128", SH, "D", -0.25, T["vs"])):
                q = con[(con.encoder == e) & (con.control == ctrl) & (con.contrast == cm)].iloc[0]
                ax.errorbar(q.estimate, ypos[e] + off, xerr=[[q.estimate - q.lo], [q.hi - q.estimate]], fmt=mk,
                            ms=4, color=col, mec="white", mew=0.8, elinewidth=1.2, capsize=0,
                            label=lab if i == 0 else None)
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.set_xlim(-13, 21)
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_title(title, fontsize=8.5, loc="left", color=INK)
        ax.set_xlabel(T["xd"])
        ax.tick_params(axis="y", length=0)
    axs[0].set_yticks([ypos[e] for e in order], order)
    for g, es in groups:
        axs[0].text(-0.02, ypos[es[0]] + 0.75, g, transform=axs[0].get_yaxis_transform(), ha="right", fontsize=7,
                    color=INK, fontweight="bold")
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.55, 1.03), fontsize=7.5)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    stem = "interp16_figure3" + ("_tr" if a.lang == "tr" else "")
    fig.savefig(d / f"{stem}.png", dpi=300, bbox_inches="tight", metadata={"Author": "Bahadır Elmas"})
    fig.savefig(d / f"{stem}.pdf", bbox_inches="tight", metadata={"Author": "Bahadır Elmas"})
    plt.close(fig)
    print("written:", d / f"{stem}.png")


if __name__ == "__main__":
    main()
