"""Interpretability study, step 1: nearest-neighbour analysis of the stored WikiArt features (no training, CPU only).

Questions
  Q1  How strongly does each encoder group the paintings of one artist together?
      For every painting, its k nearest paintings (cosine similarity) are found. We count how many of them
      are by the same artist and how many are in the same movement.
  Q2  How much does artist leakage help a classifier that needs no training?
      Movement is predicted by a majority vote of the k nearest paintings, in two ways:
        (a) all other paintings may be neighbours (same-artist paintings allowed  -> "leaky")
        (b) paintings by the same artist are excluded               (artist-disjoint -> "fair")
      The gap (a) - (b) is a training-free estimate of artist leakage.
  For every value, a 95% confidence interval is computed by resampling artists (cluster bootstrap).

Input  (under the ARTEMIS folder, the same files as for notebook 03)
  data/metadata/image_list.csv.gz                    file name, movement, artist
  cache/embeddings/gpu/wikiart_<model>_full.npy       features (images x views x dim), L2-normalised
  cache/embeddings/gpu/wikiart_<model>_full_index.parquet
  cache/embeddings/embeddings.npy + embedding_index.parquet   (ResNet50, optional)
Output
  results/interpretability/interp01_neighbours.xlsx            summary, per movement, settings
  results/interpretability/interp01_neighbours.png             figure

Usage (in the Jupyter/TensorFlow environment, from the ARTEMIS folder):
    python interpretability/interp01_neighbours.py --pilot      # 3,000 paintings, 2 encoders: about 1 minute
    python interpretability/interp01_neighbours.py              # all 65,998 paintings, all encoders found
Options: --root <folder>  --k 10  --encoders siglip2_so400m clip_vitl14 ...  --boot 1000
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ENCODERS = [  # (short name in the paper, file tag)
    ("ResNet50", "resnet50"),
    ("DINOv2 ViT-L/14", "dinov2_vitl14"),
    ("ConvNeXt-L IN-22k", "convnext_l_in22k"),
    ("DINOv3 ViT-L/16", "dinov3_vitl16"),
    ("CLIP ViT-L/14", "clip_vitl14"),
    ("ConvNeXt-L CLIP", "convnext_l_clip"),
    ("ConvNeXt-L CLIP 320", "convnext_l_clip_320"),
    ("SigLIP2 224", "siglip2_so400m_224"),
    ("CLIP ViT-H/14", "clip_vith14"),
    ("SigLIP2 So400m/16", "siglip2_so400m"),
]


def load_features(root, tag, files):
    """Returns an (n_images x dim) float32 matrix, L2-normalised, rows in the order of `files`."""
    if tag == "resnet50":
        d = root / "cache" / "embeddings"
        X, idx = d / "embeddings.npy", d / "embedding_index.parquet"
    else:
        d = root / "cache" / "embeddings" / "gpu"
        X, idx = d / f"wikiart_{tag}_full.npy", d / f"wikiart_{tag}_full_index.parquet"
    if not X.exists() or not idx.exists():
        return None
    arr = np.load(X, mmap_mode="r")
    ind = pd.read_parquet(idx)
    fcol = "filename" if "filename" in ind.columns else ind.columns[0]
    rcol = "row" if "row" in ind.columns else None
    rows = ind[rcol].to_numpy() if rcol else np.arange(len(ind))
    pos = pd.Series(rows, index=ind[fcol].astype(str).to_numpy())
    pos = pos[~pos.index.duplicated()]
    take = pos.reindex(files)
    if take.isna().any():
        raise SystemExit(f"[{tag}] {int(take.isna().sum())} paintings of image_list are missing in the index.")
    F = np.asarray(arr[take.to_numpy().astype(int)], dtype=np.float32)
    if F.ndim == 3:            # images x views x dim -> the first view is the full image
        F = F[:, 0, :]
    F /= np.linalg.norm(F, axis=1, keepdims=True) + 1e-12
    return F


def neighbours(F, artist, k, exclude_artist, chunk=1024):
    """Indices of the k nearest paintings of every painting (the painting itself is always excluded)."""
    n = F.shape[0]
    out = np.empty((n, k), dtype=np.int32)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        S = F[s:e] @ F.T                                   # cosine similarity
        S[np.arange(e - s), np.arange(s, e)] = -np.inf     # not itself
        if exclude_artist:
            S[artist[s:e, None] == artist[None, :]] = -np.inf
        part = np.argpartition(-S, k, axis=1)[:, :k]
        order = np.argsort(-np.take_along_axis(S, part, axis=1), axis=1)
        out[s:e] = np.take_along_axis(part, order, axis=1)
    return out


def knn_vote(nb, y, n_cls):
    """Majority vote of the neighbours; ties go to the nearer neighbour (weights 1 + tiny rank bonus)."""
    k = nb.shape[1]
    w = 1.0 + (k - np.arange(k)) * 1e-6
    votes = np.zeros((nb.shape[0], n_cls))
    for j in range(k):
        np.add.at(votes, (np.arange(nb.shape[0]), y[nb[:, j]]), w[j])
    return votes.argmax(1)


def cluster_boot(values, artist, B, seed=42):
    """Mean of per-painting values with a 95% CI from resampling artists (cluster bootstrap)."""
    a_codes, a = np.unique(artist, return_inverse=True)
    sums = np.bincount(a, weights=values)
    cnts = np.bincount(a)
    rng = np.random.default_rng(seed)
    m = len(a_codes)
    est = np.empty(B)
    for b in range(B):
        pick = rng.integers(0, m, m)
        est[b] = sums[pick].sum() / cnts[pick].sum()
    return values.mean(), np.percentile(est, 2.5), np.percentile(est, 97.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("ARTEMIS_ROOT", "."))
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--encoders", nargs="*")
    ap.add_argument("--pilot", action="store_true")
    a = ap.parse_args()
    root = Path(a.root).resolve()

    meta = pd.read_csv(root / "data" / "metadata" / "image_list.csv.gz")
    if a.pilot:      # 3,000 paintings from whole artists (keeps the artist structure)
        rng = np.random.default_rng(0)
        arts = rng.permutation(np.asarray(meta["artist"].unique(), dtype=object))
        keep, tot = [], 0
        cnt = meta["artist"].value_counts()
        for x in arts:
            if tot >= 3000:
                break
            keep.append(x)
            tot += cnt[x]
        meta = meta[meta["artist"].isin(keep)].reset_index(drop=True)
        a.boot = min(a.boot, 200)
    files = meta["filename"].astype(str).to_numpy()
    artist = pd.factorize(meta["artist"])[0]
    movs = sorted(meta["movement"].unique())
    y = meta["movement"].map({m: i for i, m in enumerate(movs)}).to_numpy()
    print(f"{len(meta):,} paintings, {artist.max() + 1} artists, {len(movs)} movements, k = {a.k}", flush=True)

    todo = [e for e in ENCODERS if not a.encoders or e[1] in a.encoders]
    if a.pilot and not a.encoders:
        todo = [e for e in ENCODERS if e[1] in ("dinov2_vitl14", "siglip2_so400m")]

    rows, per_mov = [], []
    for name, tag in todo:
        t0 = time.time()
        F = load_features(root, tag, files)
        if F is None:
            print(f"  {name:22s} features not found, skipped", flush=True)
            continue
        nb_all = neighbours(F, artist, a.k, exclude_artist=False)
        nb_fair = neighbours(F, artist, a.k, exclude_artist=True)
        same_art = (artist[nb_all] == artist[:, None]).mean(1)          # Q1
        same_mov = (y[nb_all] == y[:, None]).mean(1)
        same_mov_fair = (y[nb_fair] == y[:, None]).mean(1)
        acc_leaky = (knn_vote(nb_all, y, len(movs)) == y).astype(float)   # Q2
        acc_fair = (knn_vote(nb_fair, y, len(movs)) == y).astype(float)
        r = {"encoder": name}
        for key, v in [("same_artist_share", same_art), ("same_movement_share", same_mov),
                       ("same_movement_share_other_artists", same_mov_fair),
                       ("knn_acc_leaky", acc_leaky), ("knn_acc_artist_disjoint", acc_fair),
                       ("leakage_gap", acc_leaky - acc_fair)]:
            m, lo, hi = cluster_boot(v, artist, a.boot)
            r[key], r[key + "_lo"], r[key + "_hi"] = 100 * m, 100 * lo, 100 * hi
        rows.append(r)
        for i, mv in enumerate(movs):
            s = y == i
            per_mov.append({"encoder": name, "movement": mv, "n": int(s.sum()),
                            "same_artist_share": 100 * same_art[s].mean(),
                            "knn_acc_leaky": 100 * acc_leaky[s].mean(),
                            "knn_acc_artist_disjoint": 100 * acc_fair[s].mean()})
        print(f"  {name:22s} same artist {r['same_artist_share']:5.1f}%  kNN leaky {r['knn_acc_leaky']:5.1f}%  "
              f"artist-disjoint {r['knn_acc_artist_disjoint']:5.1f}%  gap {r['leakage_gap']:4.1f}  "
              f"({time.time() - t0:.0f} s)", flush=True)

    if not rows:
        sys.exit("No features found. Check --root (the folder that contains cache/ and data/).")
    out = root / "results" / "interpretability"
    out.mkdir(parents=True, exist_ok=True)
    stem = "interp01_neighbours" + ("_pilot" if a.pilot else "")
    summ = pd.DataFrame(rows)
    with pd.ExcelWriter(out / f"{stem}.xlsx") as w:
        summ.round(2).to_excel(w, sheet_name="summary", index=False)
        pd.DataFrame(per_mov).round(2).to_excel(w, sheet_name="per_movement", index=False)
        pd.DataFrame([{"paintings": len(meta), "artists": int(artist.max() + 1), "k": a.k,
                       "bootstrap": a.boot, "bootstrap_unit": "artist", "seed": 42,
                       "similarity": "cosine, full-image view"}]).to_excel(w, sheet_name="settings", index=False)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        s = summ.sort_values("knn_acc_artist_disjoint")
        fig, ax = plt.subplots(figsize=(7.5, 0.45 * len(s) + 1.2))
        yy = np.arange(len(s))
        for col, lab, c in [("knn_acc_leaky", "same-artist neighbours allowed", "#c0504d"),
                            ("knn_acc_artist_disjoint", "artist-disjoint", "#1f4e79")]:
            ax.errorbar(s[col], yy, xerr=[s[col] - s[col + "_lo"], s[col + "_hi"] - s[col]],
                        fmt="o", color=c, label=lab, capsize=3)
        ax.set_yticks(yy, s["encoder"])
        ax.set_xlabel(f"{a.k}-NN movement accuracy (%), 95% CI (artist bootstrap)")
        ax.legend(loc="lower right", frameon=False)
        ax.grid(axis="x", alpha=0.3)
        fig.tight_layout()
        fig.savefig(out / f"{stem}.png", dpi=200)
    except Exception as ex:
        print("figure skipped:", ex)
    print(f"written: {out / (stem + '.xlsx')}")


if __name__ == "__main__":
    main()
