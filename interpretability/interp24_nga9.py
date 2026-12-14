"""Reviewer 3, comments 7 and 8: the NGA replication as a 9-movement problem, with the same class balance on WikiArt.

Author: Bahadır Elmas

The NGA set contains paintings of 9 of the 20 movements. Readouts that choose among 20 movements are therefore not
the right tool; here everything is rebuilt as a 9-movement problem.

Part N (NGA).
  nga9     PRIMARY. Removals and readouts learned on the WikiArt paintings of the 9 NGA movements only, with 9
           classes: training = all such WikiArt paintings except the validation artists of kfold_01, which are used
           for the ridge strength, penalties, kernel width and early stopping (as in the paper's NGA analysis);
           applied unchanged to the NGA paintings. Main measure: balanced accuracy on the paintings by artists with
           no works in WikiArt; also overall accuracy and all NGA paintings.
  nga20r   SECONDARY. The 20-movement pipeline of the paper's NGA analysis, with the predicted movement restricted to
           the 9 NGA movements.
  Settings none, artist128, pca_matched, leace (movement LEACE with the classes of the pipeline), shuffled128,
  wmpca_matched; readouts linear (ridge), 10-NN, logistic regression, RBF kernel ridge, MLP, Lin-CE.
Part W (WikiArt with the same movements). The 10 artist-disjoint folds of the paper restricted to the paintings of
  the 9 NGA movements, with the 9-movement pipeline; measures overall accuracy, balanced accuracy and
  "nga_weighted" accuracy: the per-movement accuracies weighted by the movement shares of the NGA paintings by artists
  not in WikiArt, i.e. WikiArt evaluated with the class balance of the NGA set.
Contrasts (both parts): D(c) = artist128 - c (c = pca_matched, shuffled128, wmpca_matched), L = leace - none, their
components for every readout and the readout interactions (I1, I2, I4, I5, K1-K3). Cluster bootstrap over NGA artist
attributions (part N) or WikiArt artists (part W), B = 10,000; Holm over the 10 models within
part x subset x contrast x family x measure. Sheet groups: for every contrast, the number of image-text models and
of other models whose estimate is significant (Holm) and has the same sign on NGA (nga9, artists not in WikiArt,
balanced accuracy) and on WikiArt (part W, balanced accuracy).

Output  results/interpretability/interp24_nga9.xlsx   sheets N_accuracy, N_contrasts, W_accuracy, W_contrasts,
        groups, composition, settings;  results/interpretability/interp24_correct.npz
Usage   python interpretability/interp24_nga9.py --gpu [--parts N W] [--pilot]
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
from interp_r3_common import (ENCODERS, TopK, load_features, load_meta, load_splits, Removals, build_settings,  # noqa
                              run_fold, seed_of, FoldStore, TimeBudget, torch_or_exit, pick_device, measure_table,
                              accuracy_rows, contrast_rows, contrast_specs, holm_by, excel_writer, boot_weights, ci,
                              READOUTS_ALL, IMAGE_TEXT)
from interp12_nga_replication import norm, match_artist, load_nga, NOT_IN_WIKIART, IN_WIKIART  # noqa: E402

SPEC = [("none", "none", 0), ("artist128", "artist", 128), ("pca_matched", "pca", "match"), ("leace", "leace", 0),
        ("shuffled128", "shuffle", 128), ("wmpca_matched", "wmpca", "match")]
SETTINGS = [s[0] for s in SPEC]
FAMILIES = [(f"D({c})", {"plus": "artist128", "minus": c}) for c in ("pca_matched", "shuffled128", "wmpca_matched")] + \
           [("L", {"plus": "leace", "minus": "none"})]


def weighted_boot(R, done, groups, yc, weights, B, seed=42):
    """Per-movement accuracies weighted by `weights` (sum 1, over the classes of yc); point and bootstrap."""
    W, gi = boot_weights(groups[done], B, seed=seed)
    yd = yc[done]
    pt, bd = {}, {}
    for key, v in R.items():
        v = v[done].astype(float)
        p_, d_ = 0.0, np.zeros(B)
        for c, w in weights.items():
            m = yd == c
            if not m.any() or w == 0:
                continue
            s = np.bincount(gi[m], weights=v[m], minlength=W.shape[1])
            n = np.bincount(gi[m], minlength=W.shape[1]).astype(float)
            p_ += w * 100 * v[m].mean()
            d_ += w * 100 * (W @ s) / np.maximum(W @ n, 1e-12)
        pt[(key, "nga_weighted")], bd[(key, "nga_weighted")] = p_, d_
    return pt, bd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("ARTEMIS_ROOT", "."))
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--parts", nargs="*", default=["N", "W"])
    ap.add_argument("--encoders", nargs="*")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--stop-after", type=float, default=0, help="minutes; for job chains (exit code 3)")
    ap.add_argument("--pilot", action="store_true")
    a = ap.parse_args()
    torch = torch_or_exit(a.threads)
    dev = pick_device(torch, a.gpu)
    root = Path(a.root).resolve()
    topk = TopK(a.gpu)
    meta, files, artist, movs, y = load_meta(root)
    nc = len(movs)
    sp = load_splits(root, files)
    folds = [f"kfold_{i:02d}" for i in range(1, 11)]
    ext = pd.read_parquet(root / "data" / "external_nga" / "nga_metadata.parquet")
    ext = ext[ext["movement"].isin(movs)].reset_index(drop=True)
    y_ext20 = ext["movement"].map({m: i for i, m in enumerate(movs)}).to_numpy()
    m9 = np.unique(y_ext20)                                     # the movements present in NGA
    allowed = np.isin(np.arange(nc), m9)
    to9 = -np.ones(nc, int)
    to9[m9] = np.arange(len(m9))
    y9, y_ext9 = to9[y], to9[y_ext20]
    in9 = y9 >= 0
    wiki = {w: norm(w).split() for w in meta["artist"].unique()}
    names = ext["artist"].astype(str).to_numpy(dtype=object)
    mt = {n_: match_artist(n_, wiki) for n_ in np.unique(names)}
    for n_ in NOT_IN_WIKIART:
        mt[n_] = None
    seen = np.array([(mt[n_] is not None) or (n_ in IN_WIKIART) for n_ in names])
    attr = pd.factorize(pd.Series(names))[0]
    share = pd.Series(y_ext9[~seen]).value_counts(normalize=True).to_dict()      # NGA class balance (not in WikiArt)
    va = np.where(sp["kfold_01"].to_numpy() == "val")[0]
    tr = np.where(sp["kfold_01"].to_numpy() != "val")[0]
    print(f"NGA: {len(ext):,} paintings in {len(m9)} movements ({', '.join(np.array(movs)[m9])}); "
          f"{int((~seen).sum())} by artists not in WikiArt; WikiArt paintings of these movements: {int(in9.sum()):,}",
          flush=True)

    todo = [e for e in ENCODERS if not a.encoders or e[1] in a.encoders]
    sfx = "_pilot" if a.pilot else ""
    if a.pilot:
        if not a.encoders:
            todo = [e for e in ENCODERS if e[1] in ("dinov2_vitl14", "siglip2_so400m")]
        folds, a.boot = folds[:2], 300
    out = root / "results" / "interpretability"
    ck = out / "rev_ckpt"
    t_start = time.time()
    tb = TimeBudget(a.stop_after)
    stores = {}
    for name, tag in todo:
        F, G = None, None
        for part in a.parts:
            n_rows = len(ext) if part == "N" else len(y)
            store = FoldStore(ck / f"interp24_{part}_{tag}{sfx}.npz", n_rows, a.fresh)
            keys = ["nga9", "nga20r"] if part == "N" else folds
            if all(store.done(k) for k in keys):
                print(f"  {name:22s} part {part}: from checkpoint", flush=True)
                stores[(part, tag)] = (name, store)
                continue
            if F is None:
                F = load_features(root, tag, files)
                G = load_nga(root, tag, ext) if F is not None else None
                if F is None or (part == "N" and G is None):
                    print(f"  {name:22s} features not found, skipped", flush=True)
                    break
                print(f"  {name:22s} dim {F.shape[1]}", flush=True)
            stores[(part, tag)] = (name, store)
            t0 = time.time()
            if part == "N":
                Xn, keep = G
                store.info["has_features"] = keep.astype(int).tolist()
                for key in keys:
                    if store.done(key):
                        continue
                    tb.before()
                    if key == "nga9":
                        trk, vak, yk, nk, alw = tr[in9[tr]], va[in9[va]], y9, len(m9), None
                    else:
                        trk, vak, yk, nk, alw = tr, va, y, nc, allowed
                    rem = Removals(F, trk, artist, yk, seed=42)
                    funcs, rs, _ = build_settings(rem, SPEC)
                    # run_fold needs F rows for the test set: stack the NGA rows after the WikiArt rows
                    Fx = np.concatenate([F, Xn])
                    yx = np.concatenate([yk, np.zeros(len(Xn), int)])
                    te = len(F) + np.arange(len(Xn))
                    preds, sel = run_fold(Fx, yx, trk, vak, te, funcs, READOUTS_ALL, nk, torch, dev, topk,
                                          {"krr": seed_of(24, 1), "mlp": seed_of(24, 2), "linsgd": seed_of(24, 3)},
                                          allowed=alw)
                    yt = y_ext9 if key == "nga9" else y_ext20
                    for (s, r), p in preds.items():
                        store.put(f"{key}__{s}__{r}", np.arange(len(ext)), (p == yt).astype(np.float32))
                    store.finish_fold(key, [{"kind": "selection", "pipeline": key, "r": rs.get(x["setting"]), **x}
                                            for x in sel])
                    tb.after()
                    m = keep & ~seen
                    print(f"    {key}: balanced accuracy, artists not in WikiArt, lin/10NN/MLP  " + "  ".join(
                        f"{s} " + "/".join(f"{100 * np.mean([(preds[(s, r)] == yt)[m & (yt == c)].mean() for c in np.unique(yt[m])]):.0f}"
                                           for r in ("linear", "knn10", "mlp")) for s in SETTINGS) +
                          f"  ({time.time() - t0:.0f} s)", flush=True)
            else:
                for fi, col in enumerate(folds, start=1):
                    if store.done(col):
                        continue
                    tb.before()
                    v = sp[col].to_numpy()
                    trk, vak, te = (np.where((v == s) & in9)[0] for s in ("train", "val", "test"))
                    rem = Removals(F, trk, artist, y9, seed=42 + fi)
                    funcs, rs, _ = build_settings(rem, SPEC)
                    preds, sel = run_fold(F, y9, trk, vak, te, funcs, READOUTS_ALL, len(m9), torch, dev, topk,
                                          {"krr": seed_of(24, fi, 11), "mlp": seed_of(24, fi, 12),
                                           "linsgd": seed_of(24, fi, 13)})
                    for (s, r), p in preds.items():
                        store.put(f"{s}__{r}", te, (p == y9[te]).astype(np.float32))
                    store.finish_fold(col, [{"kind": "selection", "fold": fi, "r": rs.get(x["setting"]), **x}
                                            for x in sel])
                    tb.after()
                    print(f"    W fold {fi:2d} done ({time.time() - t0:.0f} s)", flush=True)
        del F, G

    tb.before_summary()
    specs = contrast_specs(READOUTS_ALL, FAMILIES)
    nacc, ncon, wacc, wcon, sel_rows = [], [], [], [], []
    for (part, tag), (name, store) in stores.items():
        A = store.arrays
        sel_rows += [{"encoder": name, "part": part, **{k: v for k, v in r.items() if k != "kind"}}
                     for r in store.info["records"]]
        if part == "N":
            keep = np.array(store.info.get("has_features", [1] * len(ext)), bool)
            for key, yt in (("nga9", y_ext9), ("nga20r", y_ext20)):
                if not store.done(key):
                    continue
                R = {(s, r): A[f"{key}__{s}__{r}"] for s in SETTINGS for r in READOUTS_ALL}
                for subset, mask in (("artists_not_in_wikiart", keep & ~seen), ("all_nga", keep)):
                    pt, bd = measure_table(R, mask, attr, yt, int(yt.max()) + 1, a.boot, ("overall", "balanced"))
                    extra = {"encoder": name, "group": "image-text" if tag in IMAGE_TEXT else "other",
                             "pipeline": key, "subset": subset, "paintings": int(mask.sum())}
                    nacc += accuracy_rows(pt, bd, list(R), ("overall", "balanced"), extra)
                    for cname, formula, coef, kind, fam in specs:
                        ncon += contrast_rows(pt, bd, [(cname, formula, coef, kind)], ("overall", "balanced"),
                                              a.boot, {**extra, "contrast_family": fam})
        else:
            R = {(s, r): A[f"{s}__{r}"] for s in SETTINGS for r in READOUTS_ALL}
            done = ~np.isnan(A["none__linear"])
            pt, bd = measure_table(R, done, artist, np.where(in9, y9, 0), len(m9), a.boot, ("overall", "balanced"))
            p2, b2 = weighted_boot(R, done, artist, np.where(in9, y9, 0), share, a.boot)
            pt.update(p2)
            bd.update(b2)
            extra = {"encoder": name, "group": "image-text" if tag in IMAGE_TEXT else "other"}
            meas = ("overall", "balanced", "nga_weighted")
            wacc += accuracy_rows(pt, bd, list(R), meas, extra)
            for cname, formula, coef, kind, fam in specs:
                wcon += contrast_rows(pt, bd, [(cname, formula, coef, kind)], meas, a.boot,
                                      {**extra, "contrast_family": fam})
    ncon = holm_by(pd.DataFrame(ncon), ["pipeline", "subset", "contrast", "contrast_family", "measure"]) \
        if ncon else pd.DataFrame()
    wcon = holm_by(pd.DataFrame(wcon), ["contrast", "contrast_family", "measure"]) if wcon else pd.DataFrame()
    groups = []
    if len(ncon) and len(wcon):
        n_ = ncon[(ncon.pipeline == "nga9") & (ncon.subset == "artists_not_in_wikiart") & (ncon.measure == "balanced")]
        w_ = wcon[wcon.measure == "balanced"]
        j = n_.merge(w_, on=["encoder", "group", "contrast", "contrast_family"], suffixes=("_nga", "_wiki"))
        for (fam, cname, grp), g in j.groupby(["contrast_family", "contrast", "group"]):
            groups.append({"contrast_family": fam, "contrast": cname, "group": grp, "models": len(g),
                           "significant_wikiart": int((g.p_holm_wiki < 0.05).sum()),
                           "significant_nga": int((g.p_holm_nga < 0.05).sum()),
                           "same_sign": int((np.sign(g.estimate_nga) == np.sign(g.estimate_wiki)).sum()),
                           "significant_both_same_sign": int(((g.p_holm_wiki < 0.05) & (g.p_holm_nga < 0.05) &
                                                              (np.sign(g.estimate_nga) == np.sign(g.estimate_wiki))).sum()),
                           "mean_estimate_wikiart": g.estimate_wiki.mean(), "mean_estimate_nga": g.estimate_nga.mean()})
    comp = []
    for subset, mask in (("artists_not_in_wikiart", ~seen), ("all_nga", np.ones(len(ext), bool))):
        vc = pd.Series(np.array(movs)[y_ext20[mask]]).value_counts()
        comp += [{"subset": subset, "movement": mv, "paintings": int(k), "share_pct": 100 * k / mask.sum()}
                 for mv, k in vc.items()]
    out.mkdir(parents=True, exist_ok=True)
    stem = "interp24_nga9" + sfx
    with excel_writer(out / f"{stem}.xlsx") as w:
        for nm, df in (("N_accuracy", pd.DataFrame(nacc)), ("N_contrasts", ncon), ("W_accuracy", pd.DataFrame(wacc)),
                       ("W_contrasts", wcon), ("groups", pd.DataFrame(groups)), ("composition", pd.DataFrame(comp)),
                       ("selection", pd.DataFrame(sel_rows))):
            if len(df):
                (df if nm == "selection" else df.round(4)).to_excel(w, sheet_name=nm, index=False)
        pd.Series({"movements": ", ".join(np.array(movs)[m9]), "bootstrap": a.boot,
                   "nga9": "removals and readouts learned on the WikiArt paintings of the 9 NGA movements (9 classes)",
                   "nga20r": "20-class pipeline of the paper's NGA analysis, predictions restricted to the 9 movements",
                   "wikiart_part": "10 artist-disjoint folds restricted to the 9 movements; nga_weighted = per-movement "
                                   "accuracies weighted by the NGA class shares (artists not in WikiArt)",
                   "primary": "nga9, artists not in WikiArt, balanced accuracy",
                   "holm": "over models within pipeline x subset x contrast x family x measure (part N) and "
                           "contrast x family x measure (part W)",
                   "device": dev, "minutes_this_run": round((time.time() - t_start) / 60, 1)}).to_frame(
            "value").to_excel(w, sheet_name="settings")
    np.savez_compressed(out / f"interp24_correct{sfx}.npz", y_ext9=y_ext9, y_ext20=y_ext20, attribution=attr,
                        in_wikiart=seen, **{f"{part}__{tag}__{k}": v for (part, tag), (_, st) in stores.items()
                                            for k, v in st.arrays.items()})
    print(f"\nWritten: {out / (stem + '.xlsx')}  ({(time.time() - t_start) / 60:.1f} min)")
    if len(groups):
        g = pd.DataFrame(groups)
        print(g[g.contrast.isin(["I1", "I2"])].to_string(index=False))


if __name__ == "__main__":
    main()
