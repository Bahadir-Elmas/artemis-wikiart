"""Interpretability study, step 2 follow-up (CPU, minutes): direct test of the readout interaction.

Table 5 tests "artist 128 minus pca matched" separately for each readout. A significant
difference in one readout and a non-significant one in another does not by itself show that the two differences
differ. The paper's main claim is that they do. This script tests that claim directly, on the per-painting
results already saved by interp11 (no new training, same settings as Table 5):

  D_R  = acc(R, artist 128) - acc(R, pca matched)          for every readout R (linear, 10-NN, MLP)
  I1   = D_linear - D_10NN                                  primary
  I2   = D_linear - D_MLP                                   primary
  I3   = D_10NN  - D_MLP                                    exploratory
  L_R  = acc(R, LEACE) - acc(R, none)
  J1   = L_linear - L_10NN,  J2 = L_linear - L_MLP          exploratory
All contrasts for overall accuracy and for balanced accuracy (balanced: exploratory).
Uncertainty: artist-level paired cluster bootstrap, B = 10,000, seed 42 (the same resampled artists as interp11,
shared by all readouts and settings, so every contrast is paired). p = min(1, 2 min(P(d <= 0), P(d >= 0)) + 1/B).
Holm: one family for the primary tests (I1 and I2, overall accuracy, 10 models = 20 tests); exploratory contrasts
are reported with unadjusted p and, for information, Holm within contrast x measure over the models.

Input   results/interpretability/interp11_correct.npz  (written by interp11_mlp_readout.py)
        data/metadata/image_list.csv.gz
Output  results/interpretability/interp14_readout_interaction.xlsx   sheets interaction, settings
Usage (Anaconda Prompt, artemis environment, from the repository folder):
    python interpretability/interp14_readout_interaction.py
    python interpretability/interp14_readout_interaction.py --pilot       # reads interp11_correct_pilot.npz, B = 300
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from interp01_neighbours import ENCODERS  # noqa: E402
from interp02_tests import holm  # noqa: E402
from interp03_probe import boot_weights, boot_mean, ci, p_two_sided  # noqa: E402
from interp07_perturb_analysis import macro_boot  # noqa: E402

SETTINGS = ("none", "artist128", "pca_matched", "leace")
READOUTS = ("linear", "knn10", "mlp")
PRIMARY = ("I1", "I2")


def contrasts(A):
    """A[(setting, readout)] -> value (point or bootstrap vector). Returns dict name -> (formula, value)."""
    D = {r: A[("artist128", r)] - A[("pca_matched", r)] for r in READOUTS}
    L = {r: A[("leace", r)] - A[("none", r)] for r in READOUTS}
    return {
        "D_linear": ("artist128 - pca_matched, linear", D["linear"]),
        "D_knn10": ("artist128 - pca_matched, 10-NN", D["knn10"]),
        "D_mlp": ("artist128 - pca_matched, MLP", D["mlp"]),
        "I1": ("D_linear - D_10NN", D["linear"] - D["knn10"]),
        "I2": ("D_linear - D_MLP", D["linear"] - D["mlp"]),
        "I3": ("D_10NN - D_MLP", D["knn10"] - D["mlp"]),
        "J1": ("L_linear - L_10NN (L = LEACE - none)", L["linear"] - L["knn10"]),
        "J2": ("L_linear - L_MLP (L = LEACE - none)", L["linear"] - L["mlp"]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("ARTEMIS_ROOT", "."))
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--pilot", action="store_true")
    a = ap.parse_args()
    root = Path(a.root).resolve()
    t0 = time.time()
    npz_name = "interp11_correct_pilot.npz" if a.pilot else "interp11_correct.npz"
    if a.pilot:
        a.boot = 300
    path = root / "results" / "interpretability" / npz_name
    if not path.exists():
        sys.exit(f"Not found: {path}\nRun interpretability/interp11_mlp_readout.py first (it writes this file).")
    Z = np.load(path)
    meta = pd.read_csv(root / "data" / "metadata" / "image_list.csv.gz")
    artist = pd.factorize(meta["artist"])[0]
    movs = sorted(meta["movement"].unique())
    nc = len(movs)
    y = meta["movement"].map({m: i for i, m in enumerate(movs)}).to_numpy()

    rows = []
    for name, tag in ENCODERS:
        keys = [f"{tag}__{s}__{r}" for s in SETTINGS for r in READOUTS]
        if not all(k in Z for k in keys):
            print(f"  {name:22s} not in {npz_name}, skipped")
            continue
        R = {(s, r): Z[f"{tag}__{s}__{r}"].astype(float) for s in SETTINGS for r in READOUTS}
        done = ~np.isnan(R[("none", "linear")])
        assert all((~np.isnan(v[done])).all() for v in R.values()), "incomplete predictions"
        assert len(R[("none", "linear")]) == len(meta), "row order differs from image_list.csv.gz"
        W, gi = boot_weights(artist[done], a.boot)
        yd = y[done]
        pt = {"overall": {}, "balanced": {}}
        bd = {"overall": {}, "balanced": {}}
        for k, v in R.items():
            v = v[done]
            pt["overall"][k], bd["overall"][k] = 100 * v.mean(), boot_mean(v, W, gi)
            pt["balanced"][k], bd["balanced"][k] = macro_boot(v, yd, W, gi, nc)
        for meas in ("overall", "balanced"):
            cp, cb = contrasts(pt[meas]), contrasts(bd[meas])
            for c, (formula, val) in cp.items():
                d = cb[c][1]
                lo, hi = ci(d)
                rows.append({"encoder": name, "contrast": c, "formula": formula, "measure": meas,
                             "estimate": val, "lo": lo, "hi": hi,
                             "p": np.nan if c.startswith("D_") else p_two_sided(d, a.boot),
                             "family": ("primary" if (c in PRIMARY and meas == "overall") else
                                        "component" if c.startswith("D_") else "exploratory")})
        print(f"  {name:22s} " + "  ".join(f"{c} {contrasts(pt['overall'])[c][1]:6.2f}" for c in
                                            ("D_linear", "D_knn10", "D_mlp", "I1", "I2")), flush=True)
    if not rows:
        sys.exit("No model found in the npz file.")
    df = pd.DataFrame(rows)
    df["p_holm"] = np.nan
    prim = df["family"] == "primary"
    df.loc[prim, "p_holm"] = holm(df.loc[prim, "p"].to_numpy())
    for _, g in df[df["family"] == "exploratory"].groupby(["contrast", "measure"]):
        df.loc[g.index, "p_holm"] = holm(g["p"].to_numpy())

    out = root / "results" / "interpretability"
    stem = "interp14_readout_interaction" + ("_pilot" if a.pilot else "")
    with pd.ExcelWriter(out / f"{stem}.xlsx") as w:
        df.round(4).to_excel(w, sheet_name="interaction", index=False)
        pd.Series({"input": npz_name, "bootstrap": a.boot, "bootstrap_unit": "artist (paired over readouts and settings)",
                   "seed": 42, "p": "min(1, 2 min(P(d<=0), P(d>=0)) + 1/B)",
                   "primary": "I1 and I2, overall accuracy; Holm over 2 contrasts x models",
                   "exploratory": "I3, J1, J2 and all balanced-accuracy contrasts; Holm within contrast x measure",
                   "minutes": round((time.time() - t0) / 60, 1)}).to_frame("value").to_excel(w, sheet_name="settings")
    print(f"\nWritten: {out / (stem + '.xlsx')}  ({(time.time() - t0) / 60:.1f} min)")
    for c in ("I1", "I2", "I3"):
        g = df[(df.contrast == c) & (df.measure == "overall")]
        print(f"  {c} ({g.formula.iloc[0]}): {g.estimate.min():.1f} to {g.estimate.max():.1f} points; "
              f"Holm p < 0.05 in {int((g.p_holm < 0.05).sum())}/{len(g)} models")


if __name__ == "__main__":
    main()
