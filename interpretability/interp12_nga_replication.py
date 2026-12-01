"""Interpretability study (CPU): does the main result of Section 4.4 hold on another collection (National Gallery of Art, NGA)?

Everything is learned on WikiArt and applied, unchanged, to the 1,223 NGA paintings of the external validation of
the previous paper (Elmas 2026, Section 4.9):
  removals   artist 128 (the 128 artist directions), pca matched (top-r PCA directions with the same removed
             variance), movement LEACE, none; all learned on the WikiArt training paintings
  readouts   linear (ridge, strength chosen on validation artists), 10-NN (vote from the WikiArt training
             paintings), MLP (as in interp11: 512 ReLU, dropout 0.2, early stopping on validation artists)
WikiArt training / validation paintings: the "val" artists of fold kfold_01 are the validation artists, all other
WikiArt paintings are training paintings (the readouts predict the 20 WikiArt movements, as in the paper).
Primary subset: the NGA paintings whose artist is NOT among the WikiArt artists (693 paintings in the paper; the
same name matching and hand corrections as analysis/external_validation.py), so that no artist is shared.
Secondary: all NGA paintings.
Tests (pre-specified): for every readout, artist 128 minus pca matched and LEACE minus none; cluster bootstrap over
the NGA artist attributions (B = 10,000); Holm over the 10 models within readout x comparison x subset.

Input  data/external_nga/nga_metadata.parquet; cache/embeddings/gpu/nga_<model>_full.npy (+ _index.parquet,
       _info.json); cache/embeddings/external_nga_resnet50.npy (ResNet50, written by notebook 03); WikiArt files
Output results/interpretability/interp12_nga_replication.xlsx (sheets accuracy, contrasts, collection, variance_matching,
       prediction_spread, settings). prediction_spread: how many different movements a readout predicts on the
       primary subset and the share of the most predicted one (after LEACE a linear readout predicts almost a
       single movement, so its NGA accuracy is the share of that movement in NGA, not a measure of information)
Usage (Anaconda Prompt, ARTEMIS folder; PyTorch needed, runs on the CPU):
    python interpretability/interp12_nga_replication.py --pilot      # 2 models, quick test
    python interpretability/interp12_nga_replication.py              # all 10 models (about an hour)
"""
import argparse
import json
import os
import re
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from interp01_neighbours import ENCODERS, load_features, knn_vote  # noqa: E402
from interp02_tests import holm  # noqa: E402
from interp03_probe import (TopK, boot_weights, boot_mean, ci, p_two_sided, ridge_select_predict,  # noqa: E402
                            make_removal, unit)
from interp07_perturb_analysis import macro_boot  # noqa: E402
from interp11_mlp_readout import mlp_predict  # noqa: E402

SETTINGS = ("none", "artist128", "pca_matched", "leace")
READOUTS = ("linear", "knn10", "mlp")
NOT_IN_WIKIART = {"Joseph Wright"}          # hand corrections of analysis/external_validation.py
IN_WIKIART = {"Sir Edwin Landseer"}


def norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z]+", " ", s).strip()


def match_artist(name, wiki):
    t = norm(name).split()
    if not t or re.search(r"century|anonymous|unknown|school|follower|style of|after ", norm(name)):
        return None
    for a, u in wiki.items():
        if u and t[-1] == u[-1] and (set(u) <= set(t) or set(t) <= set(u)):
            return a
    return None


def load_nga(root, tag, ext):
    """NGA features (unit length) in the row order of ext; None if missing. Returns (X, keep mask)."""
    if tag == "resnet50":
        p = root / "cache" / "embeddings" / "external_nga_resnet50.npy"
        if not p.exists():
            return None
        X = np.load(p).astype(np.float32)
        if len(X) != len(ext):
            print(f"    ResNet50 NGA features have {len(X)} rows, metadata {len(ext)}: skipped", flush=True)
            return None
        keep = np.ones(len(ext), bool)
    else:
        stem = root / "cache" / "embeddings" / "gpu" / f"nga_{tag}_full"
        if not Path(f"{stem}.npy").exists():
            return None
        idx = pd.read_parquet(f"{stem}_index.parquet")
        if "load_ok" in idx.columns:
            idx = idx[idx["load_ok"]]
        vi = 0
        if Path(f"{stem}_info.json").exists():
            vi = json.load(open(f"{stem}_info.json", encoding="utf-8")).get("view_names", ["full"]).index("full")
        rows = pd.Series(idx["embedding_index"].to_numpy(), index=idx["filename"].astype(str)).reindex(
            ext["filename"].astype(str))
        keep = rows.notna().to_numpy()
        arr = np.load(f"{stem}.npy", mmap_mode="r")
        X = np.zeros((len(ext), arr.shape[-1]), np.float32)
        A = np.asarray(arr[rows[keep].astype(int).to_numpy()])
        X[keep] = A[:, vi] if A.ndim == 3 else A
    return unit(X), keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("ARTEMIS_ROOT", "."))
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--encoders", nargs="*")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--pilot", action="store_true")
    a = ap.parse_args()
    import torch
    if a.threads:
        torch.set_num_threads(a.threads)
    root = Path(a.root).resolve()
    topk = TopK(False)

    meta = pd.read_csv(root / "data" / "metadata" / "image_list.csv.gz")
    files = meta["filename"].astype(str).to_numpy()
    artist = pd.factorize(meta["artist"])[0]
    movs = sorted(meta["movement"].unique())
    nc = len(movs)
    y = meta["movement"].map({m: i for i, m in enumerate(movs)}).to_numpy()
    sp = pd.read_csv(root / "splits" / "splits_artist_disjoint_L20.csv.gz").set_index("filename").reindex(files)
    va = np.where(sp["kfold_01"].to_numpy() == "val")[0]
    tr = np.where(sp["kfold_01"].to_numpy() != "val")[0]

    ext = pd.read_parquet(root / "data" / "external_nga" / "nga_metadata.parquet")
    ext = ext[ext["movement"].isin(movs)].reset_index(drop=True)
    y_ext = ext["movement"].map({m: i for i, m in enumerate(movs)}).to_numpy()
    wiki = {w: norm(w).split() for w in meta["artist"].unique()}
    names = ext["artist"].astype(str).to_numpy(dtype=object)
    mt = {n: match_artist(n, wiki) for n in np.unique(names)}
    for n in NOT_IN_WIKIART:
        mt[n] = None
    seen = np.array([(mt[n] is not None) or (n in IN_WIKIART) for n in names])
    attr = pd.factorize(pd.Series(names))[0]
    print(f"WikiArt: {len(tr):,} training and {len(va):,} validation paintings; NGA: {len(ext):,} paintings, "
          f"{len(np.unique(y_ext))} movements, {int((~seen).sum())} by artists not in WikiArt "
          f"({len(np.unique(names[~seen]))} attributions)", flush=True)

    todo = [e for e in ENCODERS if not a.encoders or e[1] in a.encoders]
    if a.pilot:
        if not a.encoders:
            todo = [e for e in ENCODERS if e[1] in ("dinov2_vitl14", "siglip2_so400m")]
        a.boot = 300
    models, t_start, var_rows, spread_rows = [], time.time(), [], []
    for name, tag in todo:
        G = load_nga(root, tag, ext)
        if G is None:
            print(f"  {name:22s} NGA features not found, skipped", flush=True)
            continue
        Xn, keep = G
        F = load_features(root, tag, files)
        if F is None:
            continue
        t0 = time.time()
        rng = np.random.default_rng(42)
        Ft = F[tr]
        tot_var = Ft.var(0).sum()
        f_art, _ = make_removal(F, tr, artist, y, "artist", min(128, F.shape[1] - 1), rng)
        var_art = 1 - f_art(Ft).var(0).sum() / tot_var
        Xc = (Ft - Ft.mean(0)).astype(np.float64)
        ev, V = np.linalg.eigh(Xc.T @ Xc)
        ev, V = ev[::-1], V[:, ::-1]
        cum = np.cumsum(ev) / ev.sum()
        r_pca = int(np.argmin(np.abs(cum - var_art))) + 1
        U = V[:, :r_pca].astype(np.float32)
        funcs = {"none": lambda X: X, "artist128": f_art, "pca_matched": lambda X, U=U: X - (X @ U) @ U.T,
                 "leace": make_removal(F, tr, artist, y, "leace", 19, rng)[0]}
        var_rows.append({"encoder": name, "artist128_var_pct": 100 * var_art, "pca_r": r_pca,
                         "pca_var_pct": 100 * cum[r_pca - 1], "nga_paintings_with_features": int(keep.sum())})
        res = {s: {} for s in SETTINGS}
        preds = {s: {} for s in SETTINGS}
        for s in SETTINGS:
            g = funcs[s]
            Gtr, Gva, Gn = unit(g(F[tr])), unit(g(F[va])), unit(g(Xn))
            preds[s]["linear"] = ridge_select_predict(Gtr, y[tr], Gva, y[va], Gn, nc)
            preds[s]["knn10"] = knn_vote(tr[topk(Gn, Gtr, 10)], y, nc)
            preds[s]["mlp"], _ = mlp_predict(torch, Gtr, y[tr], Gva, y[va], Gn, nc, seed=1000 + SETTINGS.index(s))
            for r in READOUTS:
                res[s][r] = preds[s][r] == y_ext
                pr = preds[s][r][keep & ~seen]
                vc = pd.Series(pr).value_counts()
                spread_rows.append({"encoder": name, "setting": s, "readout": r, "distinct_predicted_movements":
                                    int(len(vc)), "most_predicted_movement": movs[int(vc.index[0])],
                                    "share_of_most_predicted_pct": 100 * vc.iloc[0] / len(pr)})
        line = "   ".join(f"{s}: " + "/".join(f"{100 * res[s][r][keep & ~seen].mean():.1f}" for r in READOUTS)
                           for s in SETTINGS)
        print(f"  {name:22s} pca r = {r_pca} ({100 * cum[r_pca - 1]:.1f}% vs artist {100 * var_art:.1f}%)  "
              f"({time.time() - t0:.0f} s)\n    artists not in WikiArt, linear/10-NN/MLP  {line}", flush=True)
        models.append((name, tag, res, keep))
        del F

    if not models:
        sys.exit("No NGA features found.")
    acc_rows, con_rows = [], []
    for name, tag, res, keep in models:
        for subset, mask in (("artists_not_in_wikiart", keep & ~seen), ("all_nga", keep)):
            W, gi = boot_weights(attr[mask], a.boot)
            ym = y_ext[mask]
            dist = {}
            for s in SETTINGS:
                for r in READOUTS:
                    v = res[s][r][mask].astype(float)
                    d_o = boot_mean(v, W, gi)
                    pt_b, d_b = macro_boot(v, ym, W, gi, nc)
                    dist[(s, r, "overall")] = (100 * v.mean(), d_o)
                    dist[(s, r, "balanced")] = (pt_b, d_b)
                    acc_rows.append({"encoder": name, "subset": subset, "setting": s, "readout": r,
                                     "paintings": int(mask.sum()), "acc": 100 * v.mean(), "acc_lo": ci(d_o)[0],
                                     "acc_hi": ci(d_o)[1], "balanced": pt_b})
            for r in READOUTS:
                for comp, s1, s0 in (("artist128 minus pca_matched", "artist128", "pca_matched"),
                                     ("leace minus none", "leace", "none")):
                    for meas in ("overall", "balanced"):
                        (p1, d1), (p0, d0) = dist[(s1, r, meas)], dist[(s0, r, meas)]
                        dd = d1 - d0
                        con_rows.append({"encoder": name, "subset": subset, "readout": r, "comparison": comp,
                                         "measure": meas, "difference": p1 - p0, "lo": ci(dd)[0], "hi": ci(dd)[1],
                                         "p": p_two_sided(dd, a.boot)})
    con = pd.DataFrame(con_rows)
    con["p_holm"] = np.nan
    for _, g in con.groupby(["subset", "readout", "comparison", "measure"]):
        con.loc[g.index, "p_holm"] = holm(g["p"].to_numpy())
    con["family"] = np.where((con["subset"] == "artists_not_in_wikiart") & (con["measure"] == "overall"),
                             "primary (Holm over models)", "secondary / exploratory")

    out = root / "results" / "interpretability"
    out.mkdir(parents=True, exist_ok=True)
    stem = "interp12_nga_replication" + ("_pilot" if a.pilot else "")
    coll = ext.assign(artist_in_wikiart=seen).groupby("movement").agg(
        paintings=("filename", "size"), artists_not_in_wikiart_paintings=("artist_in_wikiart", lambda s: int((~s).sum())))
    with pd.ExcelWriter(out / f"{stem}.xlsx") as w:
        pd.DataFrame(acc_rows).round(3).to_excel(w, sheet_name="accuracy", index=False)
        con.round(4).to_excel(w, sheet_name="contrasts", index=False)
        coll.to_excel(w, sheet_name="collection")
        pd.DataFrame(var_rows).round(3).to_excel(w, sheet_name="variance_matching", index=False)
        pd.DataFrame(spread_rows).round(2).to_excel(w, sheet_name="prediction_spread", index=False)
        pd.Series({"bootstrap": a.boot, "bootstrap_unit": "NGA artist attribution",
                   "wikiart_training": "all WikiArt paintings except the validation artists of kfold_01",
                   "wikiart_validation": "validation artists of kfold_01 (ridge strength, MLP early stopping)",
                   "nga_paintings": len(ext), "nga_not_in_wikiart": int((~seen).sum()),
                   "holm": "over models, within subset x readout x comparison x measure",
                   "minutes": round((time.time() - t_start) / 60, 1)}).to_frame("value").to_excel(
            w, sheet_name="settings")
    print(f"\nWritten: {out / (stem + '.xlsx')}  ({(time.time() - t_start) / 60:.1f} min)")
    for r in READOUTS:
        for comp in ("artist128 minus pca_matched", "leace minus none"):
            g = con[(con.subset == "artists_not_in_wikiart") & (con.readout == r) & (con.comparison == comp)
                    & (con.measure == "overall")]
            print(f"  NGA, artists not in WikiArt  {r:6s} {comp:28s}: {g.difference.min():6.1f} to "
                  f"{g.difference.max():6.1f} points, significant (Holm) in {int((g.p_holm < 0.05).sum())}/{len(g)}")


if __name__ == "__main__":
    main()
