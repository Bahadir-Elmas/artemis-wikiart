"""Interpretability study: Figure 1, artist-inclusive and artist-disjoint 10-NN movement accuracy (reads saved results only).

Author: Bahadır Elmas

Revised layout (December 2026): models grouped by pretraining type (ImageNet, self-supervised, image-text), the two accuracies of a
model joined by a line, the leakage gap (Table 1) written next to each pair, legend inside the plot; English and
Turkish versions.

Input  results/interpretability/interp01_neighbours.xlsx (sheet "summary")
Output results/interpretability/interp13_figure1[_tr].png (and .pdf)
Usage  python interpretability/interp13_figure1.py [--lang tr]
"""
import argparse
import os
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.transforms as mtransforms  # noqa: E402
import pandas as pd  # noqa: E402

INCL, DISJ, INK, MUTED, LINE = "#c0504d", "#1f4e79", "#0b0b0b", "#52514e", "#bdbcb7"
GROUPS = [("ImageNet", ["ResNet50", "ConvNeXt-L IN-22k"]),
          ("Self-supervised", ["DINOv2 ViT-L/14", "DINOv3 ViT-L/16"]),
          ("Image–text", ["CLIP ViT-L/14", "CLIP ViT-H/14", "ConvNeXt-L CLIP", "ConvNeXt-L CLIP 320", "SigLIP2 224",
                          "SigLIP2 So400m/16"])]
TXT = {"en": {"groups": {"ImageNet": "ImageNet", "Self-supervised": "Self-supervised", "Image–text": "Image–text"},
              "incl": "artist-inclusive",
              "disj": "artist-disjoint",
              "gap": "number: gap (points)",
              "x": "10-NN movement accuracy (%), 95% CI (artist-level cluster bootstrap)"},
       "tr": {"groups": {"ImageNet": "ImageNet", "Self-supervised": "Öz denetimli", "Image–text": "Görüntü–metin"},
              "incl": "ressam dahil",
              "disj": "ressam ayrık",
              "gap": "sayı: fark (puan)",
              "x": "10-NN akım doğruluğu (%), %95 güven aralığı (ressam düzeyinde küme bootstrap)"}}


def one_dec(x, lang):
    s = str(Decimal(repr(float(x))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))
    return s.replace(".", ",") if lang == "tr" else s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("ARTEMIS_ROOT", "."))
    ap.add_argument("--results", default=None, help="folder with interp01_neighbours.xlsx (default results/interpretability)")
    ap.add_argument("--lang", choices=("en", "tr"), default="en")
    a = ap.parse_args()
    d = Path(a.results) if a.results else Path(a.root).resolve() / "results" / "interpretability"
    T = TXT[a.lang]
    s = pd.read_excel(d / "interp01_neighbours.xlsx", sheet_name="summary").set_index("encoder")
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 8, "axes.edgecolor": MUTED,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False})
    # rows from the top: a header row for each group, then its models
    rows, y = [], 0.0
    for g, models in GROUPS:
        rows.append(("h", g, y))
        y -= 0.85
        for m in models:
            rows.append(("m", m, y))
            y -= 1.0
        y -= 0.25
    fig, ax = plt.subplots(figsize=(6.0, 4.9))
    tr = mtransforms.blended_transform_factory(ax.transAxes, ax.transData)
    for kind, name, yy in rows:
        if kind == "h":
            ax.text(-0.012, yy, T["groups"][name], transform=tr, ha="right", va="center", fontsize=8,
                    fontweight="bold", color=INK)
            ax.axhline(yy + 0.5, color="#e6e5e0", lw=0.6, zorder=0) if yy < 0 else None
            continue
        r = s.loc[name]
        inc, dis = r["knn_acc_leaky"], r["knn_acc_artist_disjoint"]
        ax.plot([dis, inc], [yy, yy], color=LINE, lw=2.2, solid_capstyle="round", zorder=1)
        for v, lo, hi, c, dy in ((inc, r["knn_acc_leaky_lo"], r["knn_acc_leaky_hi"], INCL, 0.0),
                                 (dis, r["knn_acc_artist_disjoint_lo"], r["knn_acc_artist_disjoint_hi"], DISJ, 0.0)):
            ax.errorbar(v, yy + dy, xerr=[[v - lo], [hi - v]], fmt="o", ms=5, color=c, mec="white", mew=0.8,
                        elinewidth=1.1, capsize=1.8, zorder=3)
        ax.text(r["knn_acc_leaky_hi"] + 0.8, yy, one_dec(r["leakage_gap"], a.lang), va="center", ha="left",
                fontsize=7.5, color=MUTED)
    ax.set_yticks([yy for k, _, yy in rows if k == "m"], [n for k, n, _ in rows if k == "m"])
    ax.set_ylim(y + 0.4, 0.6)
    ax.set_xlabel(T["x"])
    ax.set_xlim(30, 85)
    ax.grid(axis="x", color="#e6e5e0", lw=0.6)
    ax.tick_params(axis="y", length=0, pad=4)
    for lab in ax.get_yticklabels():
        lab.set_color(INK)
    hs = [ax.errorbar([], [], xerr=[], fmt="o", ms=5, color=c, mec="white", mew=0.8, elinewidth=1.1, capsize=1.8)
          for c in (INCL, DISJ)]
    ax.legend(hs, [T["incl"], T["disj"]], frameon=True, framealpha=1, edgecolor="#e6e5e0", fontsize=7,
              loc="upper right", title=T["gap"], title_fontsize=7, alignment="left")
    stem = "interp13_figure1" + ("_tr" if a.lang == "tr" else "")
    fig.savefig(d / f"{stem}.png", dpi=300, bbox_inches="tight", metadata={"Author": "Bahadır Elmas"})
    fig.savefig(d / f"{stem}.pdf", bbox_inches="tight", metadata={"Author": "Bahadır Elmas"})
    print("written:", d / f"{stem}.png")


if __name__ == "__main__":
    main()
