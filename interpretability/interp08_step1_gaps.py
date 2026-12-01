"""Interpretability study, step 1 gaps (CPU): k sensitivity of Section 4.1 and per-movement 95% CIs for Table 2 / Table B1.

(a) k sensitivity  For k = 5, 10, 20: same-artist share among the k nearest paintings, k-NN movement accuracy with
                   same-artist neighbours allowed ("leaky") and excluded (artist-disjoint), and the leakage gap.
                   k = 10 reproduces interp01 (Table 1). Also: does the ordering of the models change with k
                   (Spearman correlation of the artist-disjoint accuracies with those at k = 10)?
(b) per movement   For k = 10, every model and movement: the same measures with 95% CIs (bootstrap over the
                   artists of that movement).
Neighbours are searched once per model with k = 20 (one similarity pass for both neighbour sets); smaller k are the
first k of these. 95% CIs: artist-level cluster bootstrap (B = 10,000, seed 42).

Output  results/interpretability/interp08_step1_gaps.xlsx  (sheets k_sensitivity, k_ranking, per_movement_ci, settings)

Usage (Anaconda Prompt, base environment, ARTEMIS folder):
    python interpretability/interp08_step1_gaps.py --pilot             # 2 models, 3,000 paintings, ~1 min
    python interpretability/interp08_step1_gaps.py                     # all models
    python interpretability/interp08_step1_gaps.py --threads 6         # fewer CPU cores (less heat, slower)
"""
import os
import sys

if "--threads" in sys.argv:                       # must be set before numpy is imported
    _n = sys.argv[sys.argv.index("--threads") + 1]
    for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[_v] = _n

import argparse  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from interp01_neighbours import ENCODERS, load_features, knn_vote  # noqa: E402
from interp03_probe import boot_weights, boot_mean, ci  # noqa: E402

KS = (5, 10, 20)


def neighbours_both(F, artist, k, chunk=1024):
    """k nearest paintings (itself excluded) and k nearest paintings by OTHER artists, from one similarity pass."""
    n = F.shape[0]
    nb_all = np.empty((n, k), dtype=np.int32)
    nb_fair = np.empty((n, k), dtype=np.int32)

    def topk(S):
        part = np.argpartition(-S, k, axis=1)[:, :k]
        order = np.argsort(-np.take_along_axis(S, part, axis=1), axis=1)
        return np.take_along_axis(part, order, axis=1)

    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        S = F[s:e] @ F.T
        S[np.arange(e - s), np.arange(s, e)] = -np.inf
        nb_all[s:e] = topk(S)
        S[artist[s:e, None] == artist[None, :]] = -np.inf
        nb_fair[s:e] = topk(S)
    return nb_all, nb_fair


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("ARTEMIS_ROOT", "."))
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--encoders", nargs="*")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    root = Path(a.root).resolve()

    meta = pd.read_csv(root / "data" / "metadata" / "image_list.csv.gz")
    if a.pilot:                                   # same pilot subset as interp01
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
        a.boot = min(a.boot, 500)
    files = meta["filename"].astype(str).to_numpy()
    artist = pd.factorize(meta["artist"])[0]
    movs = sorted(meta["movement"].unique())
    y = meta["movement"].map({m: i for i, m in enumerate(movs)}).to_numpy()
    todo = [e for e in ENCODERS if not a.encoders or e[1] in a.encoders]
    if a.pilot and not a.encoders:
        todo = [e for e in ENCODERS if e[1] in ("dinov2_vitl14", "siglip2_so400m")]
    print(f"{len(meta):,} paintings, {artist.max() + 1} artists, k = {KS}, bootstrap {a.boot}"
          + (f", {a.threads} threads" if a.threads else ""), flush=True)

    W, gi = boot_weights(artist, a.boot)
    mov_w = {i: boot_weights(artist[y == i], a.boot, seed=42 + i) for i in range(len(movs)) if (y == i).any()}
    krows, pmrows = [], []
    for name, tag in todo:
        t0 = time.time()
        F = load_features(root, tag, files)
        if F is None:
            print(f"  {name:22s} features not found, skipped", flush=True)
            continue
        nb_all, nb_fair = neighbours_both(F, artist, max(KS))
        del F
        per_k = {}
        for k in KS:
            v = {"same_artist_share": (artist[nb_all[:, :k]] == artist[:, None]).mean(1),
                 "knn_acc_leaky": (knn_vote(nb_all[:, :k], y, len(movs)) == y).astype(float),
                 "knn_acc_artist_disjoint": (knn_vote(nb_fair[:, :k], y, len(movs)) == y).astype(float)}
            v["leakage_gap"] = v["knn_acc_leaky"] - v["knn_acc_artist_disjoint"]
            per_k[k] = v
        for k in KS:
            v = per_k[k]
            r = {"encoder": name, "k": k}
            for key, val in v.items():
                r[key] = 100 * val.mean()
                r[key + "_lo"], r[key + "_hi"] = ci(boot_mean(val, W, gi))
            for key in ("knn_acc_artist_disjoint", "leakage_gap"):      # paired change versus k = 10
                d = boot_mean(v[key], W, gi) - boot_mean(per_k[10][key], W, gi)
                r[key + "_vs_k10"] = 100 * (v[key].mean() - per_k[10][key].mean())
                r[key + "_vs_k10_lo"], r[key + "_vs_k10_hi"] = ci(d)
            krows.append(r)
        v = per_k[10]
        for i, mv in enumerate(movs):
            s = y == i
            if not s.any():
                continue
            Wm, gm = mov_w[i]
            r = {"encoder": name, "movement": mv, "n": int(s.sum()), "artists": len(np.unique(artist[s]))}
            for key in ("same_artist_share", "knn_acc_leaky", "knn_acc_artist_disjoint", "leakage_gap"):
                r[key] = 100 * v[key][s].mean()
                r[key + "_lo"], r[key + "_hi"] = ci(boot_mean(v[key][s], Wm, gm))
            pmrows.append(r)
        line = "   ".join(f"k={k}: disjoint {100 * per_k[k]['knn_acc_artist_disjoint'].mean():4.1f}, gap "
                           f"{100 * per_k[k]['leakage_gap'].mean():4.1f}" for k in KS)
        print(f"  {name:22s} {line}  ({time.time() - t0:.0f} s)", flush=True)

    if not krows:
        sys.exit("No features found. Check --root (the folder that contains cache/ and data/).")
    kdf = pd.DataFrame(krows)
    rank = []
    piv = kdf.pivot(index="encoder", columns="k", values="knn_acc_artist_disjoint")
    gpiv = kdf.pivot(index="encoder", columns="k", values="leakage_gap")
    for k in KS:
        rank.append({"k": k,
                     "spearman_disjoint_vs_k10": piv[k].rank().corr(piv[10].rank()),
                     "spearman_gap_vs_k10": gpiv[k].rank().corr(gpiv[10].rank()),
                     "gap_min": gpiv[k].min(), "gap_max": gpiv[k].max(),
                     "best_model_disjoint": piv[k].idxmax()})
    out = root / "results" / "interpretability"
    out.mkdir(parents=True, exist_ok=True)
    stem = "interp08_step1_gaps" + ("_pilot" if a.pilot else "")
    with pd.ExcelWriter(out / f"{stem}.xlsx") as w:
        kdf.round(3).to_excel(w, sheet_name="k_sensitivity", index=False)
        pd.DataFrame(rank).round(4).to_excel(w, sheet_name="k_ranking", index=False)
        pd.DataFrame(pmrows).round(3).to_excel(w, sheet_name="per_movement_ci", index=False)
        pd.Series({"paintings": len(meta), "artists": int(artist.max() + 1), "k": ", ".join(map(str, KS)),
                   "bootstrap": a.boot, "bootstrap_unit": "artist (paired over k)", "seed": 42,
                   "per_movement": "k = 10; bootstrap over the artists of the movement",
                   "similarity": "cosine, full-image view (same as interp01)"}).to_frame("value").to_excel(
            w, sheet_name="settings")
    print(f"written: {out / (stem + '.xlsx')}")


if __name__ == "__main__":
    main()
