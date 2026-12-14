"""Reviewer 3, comment 1: principal angles between the removed subspaces and the movement-mean subspace.

Author: Bahadır Elmas

On every one of the 10 artist-disjoint folds of the paper, with everything learned on the training paintings:
  M        the subspace spanned by the movement means minus the overall mean (19 dimensions)
  removed subspaces   artist 128 (the paper's artist directions), pca matched (top-r principal components with the
           removed total variance of artist 128), wmpca matched and wmpca 128 (movement-centred principal components:
           the top eigenvectors of the overall within-movement scatter, the control asked for by Reviewer 3),
           shuffled 128 (artist estimator after shuffling the artist labels within movements) and random 128
For every removed subspace U and M: the cosines of the 19 principal angles; summarised as
  mean_cos2       mean of the squared cosines = the share of M (each of its directions counted once) inside U
  max_cos, min_cos, median_cos
  between_share   share of the between-movement scatter (movement means weighted by their sizes) inside U
And between artist 128 and each control subspace: the mean squared cosine over min(128, r) angles (how much the
two subspaces overlap; 1 = the same subspace). The expected mean squared cosine of a random 128-dimensional subspace
with M is 128 / d.
No readouts; CPU only, a few minutes in total.

Output  results/interpretability/interp20_angles.xlsx   sheets summary (mean over folds), folds, settings
Usage   python interpretability/interp20_angles.py [--pilot]
"""
import argparse
import warnings
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", message="Mean of empty slice")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from interp_r3_common import (ENCODERS, load_features, load_meta, load_splits, Removals, principal_cos,  # noqa
                              orth, excel_writer)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("ARTEMIS_ROOT", "."))
    ap.add_argument("--encoders", nargs="*")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--gpu", action="store_true", help="accepted for job chains; not used")
    ap.add_argument("--threads", type=int, default=0, help="accepted for job chains; not used")
    ap.add_argument("--stop-after", type=float, default=0, help="accepted for job chains; this analysis is short")
    a = ap.parse_args()
    root = Path(a.root).resolve()
    meta, files, artist, movs, y = load_meta(root)
    sp = load_splits(root, files)
    folds = [f"kfold_{i:02d}" for i in range(1, 11)]
    todo = [e for e in ENCODERS if not a.encoders or e[1] in a.encoders]
    sfx = "_pilot" if a.pilot else ""
    if a.pilot:
        folds = folds[:2]
        if not a.encoders:
            todo = [e for e in ENCODERS if e[1] in ("dinov2_vitl14", "siglip2_so400m")]
    t0 = time.time()
    rows = []
    for name, tag in todo:
        F = load_features(root, tag, files)
        if F is None:
            print(f"  {name:22s} features not found, skipped", flush=True)
            continue
        d = F.shape[1]
        for fi, col in enumerate(folds, start=1):
            v = sp[col].to_numpy()
            tr = np.where(v == "train")[0]
            rem = Removals(F, tr, artist, y, seed=42 + fi)
            target = rem.var_art(rem.get("artist", 128))
            r_pca, r_wm = rem.matched_r("pca", target), rem.matched_r("wmpca", target)
            present = np.unique(y[tr])
            mu = rem.Ft.mean(0)
            Mdev = (rem.mov_mean[present] - mu).astype(np.float64)
            n_c = np.bincount(y[tr], minlength=rem.C)[present].astype(np.float64)
            M = orth(Mdev.T)                                            # d x 19
            Mw = np.sqrt(n_c)[:, None] * Mdev                           # weighted movement deviations
            U = {"artist128": rem._dirs("artist")[:, :128], "pca_matched": rem._dirs("pca")[:, :r_pca],
                 "wmpca_matched": rem._dirs("wmpca")[:, :r_wm], "wmpca128": rem._dirs("wmpca")[:, :128],
                 "shuffled128": rem._dirs("shuffle")[:, :128],
                 "random128": orth(np.random.default_rng(1000 + fi).standard_normal((d, 128)))}
            for s, Us in U.items():
                c = principal_cos(Us, M)
                proj = Mw @ Us.astype(np.float64)
                rows.append({"encoder": name, "tag": tag, "dim": d, "fold": fi, "subspace": s, "r": Us.shape[1],
                             "mean_cos2_with_M": float((c ** 2).mean()), "max_cos": float(c.max()),
                             "min_cos": float(c.min()), "median_cos": float(np.median(c)),
                             "between_share_in_U": float((proj ** 2).sum() / (Mw ** 2).sum()),
                             "expected_mean_cos2_random": Us.shape[1] / d,
                             "overlap_with_artist128_mean_cos2":
                                 float((principal_cos(U["artist128"], Us) ** 2).mean()) if s != "artist128" else 1.0})
        print(f"  {name:22s} dim {d}: done ({time.time() - t0:.0f} s)", flush=True)
        del F
    if not rows:
        sys.exit("No features found.")
    df = pd.DataFrame(rows)
    num = [c for c in df.columns if c not in ("encoder", "tag", "fold", "subspace")]
    summ = df.groupby(["encoder", "subspace"], sort=False)[num].agg(["mean", "min", "max"])
    summ.columns = [f"{c}_{s}" if s != "mean" else c for c, s in summ.columns]
    summ = summ.reset_index()
    out = root / "results" / "interpretability"
    out.mkdir(parents=True, exist_ok=True)
    stem = "interp20_angles" + sfx
    with excel_writer(out / f"{stem}.xlsx") as w:
        summ.round(4).to_excel(w, sheet_name="summary", index=False)
        df.round(4).to_excel(w, sheet_name="folds", index=False)
        pd.Series({"M": "span of the movement means minus the overall mean (training paintings of the fold)",
                   "mean_cos2_with_M": "mean squared cosine of the principal angles between U and M",
                   "between_share_in_U": "share of the size-weighted between-movement scatter lying in U",
                   "overlap_with_artist128_mean_cos2": "mean squared cosine of the principal angles between U and "
                                                       "artist 128 (min(r, 128) angles)",
                   "folds": len(folds), "minutes": round((time.time() - t0) / 60, 1)}).to_frame("value").to_excel(
            w, sheet_name="settings")
    print(f"\nWritten: {out / (stem + '.xlsx')}")
    s = summ[summ.subspace.isin(["artist128", "pca_matched", "wmpca_matched", "shuffled128"])]
    print(s[["encoder", "subspace", "mean_cos2_with_M", "between_share_in_U"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
