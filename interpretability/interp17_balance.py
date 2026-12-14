"""Revision analysis F (reviewer 1, point 6): do prolific artists and large movements drive the result?

Author: Bahadır Elmas

Three changes, each of which removes one source of imbalance, on the 10 artist-disjoint folds of the paper:
  artist-balanced directions   artist_bal 128: the artist directions with every artist given the same total weight
                               (weight n_g / n_artist instead of n_g); pca_matched_bal: top-r PCA directions with the
                               variance of artist_bal 128
  class-weighted readouts      linear_cw (ridge with class weights, strength by balanced accuracy), knn10_cw (votes
                               weighted by inverse class size), mlp_cw (class-weighted cross-entropy, early stopping
                               on balanced accuracy); the unweighted linear and 10-NN readouts are run as well
  artist-level evaluation      artist-balanced accuracy (mean over artists of the per-artist accuracy) next to
                               overall and movement-balanced accuracy
Settings: none, artist 128, pca matched, artist_bal 128, pca_matched_bal, movement LEACE.
Contrasts (overall, balanced, artist-balanced): D_R = artist128 - pca_matched and D_R(bal) = artist128_bal -
pca_matched_bal for every readout; interactions I1 = D_linear - D_10NN, I1cw = D_linear_cw - D_knn10_cw and
I2cw = D_linear_cw - D_mlp_cw, for both weightings; L_R = LEACE - none and J2cw = L_linear_cw - L_mlp_cw.
Artist-level paired cluster bootstrap (B = 10,000); Holm over models within contrast x directions x measure.

Output  results/interpretability/interp17_balance.xlsx   sheets accuracy, contrasts, removed, settings
        results/interpretability/interp17_correct.npz;  checkpoints in results/interpretability/rev_ckpt/
Usage (Anaconda Prompt, artemis-gpu environment, from the repository folder):
    python interpretability/interp17_balance.py --pilot
    python interpretability/interp17_balance.py            # all models (about 3 to 4 hours on the CPU)
Options: --gpu   --threads N   --fresh
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from interp_rev_common import (ENCODERS, TopK, load_features, load_meta, load_splits, Removals,  # noqa: E402
                               build_settings, unit, knn_vote, knn_vote_cw, ridge_select_predict, ridge_cw_predict,
                               class_weights, torch_predict, measure_table, contrast_rows, add_holm, accuracy_rows,
                               ckpt_load, ckpt_save, TimeBudget, torch_or_exit, pick_device, excel_writer)

SPEC = [("none", "none", 0), ("artist128", "artist", 128), ("pca_matched", "pca", "match"),
        ("artist128_bal", "artist_bal", 128), ("pca_matched_bal", "pca", "match:artist_bal"), ("leace", "leace", 0)]
SETTINGS = [s[0] for s in SPEC]
READOUTS = ("linear", "knn10", "linear_cw", "knn10_cw", "mlp_cw")
MEASURES = ("overall", "balanced", "artist_macro")


def run_model(F, artist, y, sp, folds, nc, torch, dev, topk, t0):
    n = len(y)
    res = {f"{s}__{r}": np.full(n, np.nan, np.float32) for s in SETTINGS for r in READOUTS}
    rows = []
    for fi, col in enumerate(folds, start=1):
        v = sp[col].to_numpy()
        tr, va, te = (np.where(v == s)[0] for s in ("train", "val", "test"))
        rem = Removals(F, tr, artist, y, seed=42 + fi)
        funcs, rs, targets = build_settings(rem, SPEC)
        cw = class_weights(y[tr], nc)
        for si, s in enumerate(SETTINGS):
            g = funcs[s]
            Gtr, Gva, Gte = unit(g(F[tr])), unit(g(F[va])), unit(g(F[te]))
            yt = y[te]
            res[f"{s}__linear"][te] = ridge_select_predict(Gtr, y[tr], Gva, y[va], Gte, nc) == yt
            res[f"{s}__linear_cw"][te] = ridge_cw_predict(Gtr, y[tr], Gva, y[va], Gte, nc) == yt
            nb = tr[topk(Gte, Gtr, 10)]
            res[f"{s}__knn10"][te] = knn_vote(nb, y, nc) == yt
            res[f"{s}__knn10_cw"][te] = knn_vote_cw(nb, y, nc, cw) == yt
            p, _ = torch_predict(torch, Gtr, y[tr], Gva, y[va], Gte, nc, seed=7000 * fi + si, cw=cw, device=dev)
            res[f"{s}__mlp_cw"][te] = p == yt
        rows.append({"fold": fi, "removed_artist128_pct": 100 * targets["artist"],
                     "removed_artist128_bal_pct": 100 * targets["artist_bal"],
                     **{f"r_{k}": v_ for k, v_ in rs.items() if k != "none"}})
        line = "  ".join(f"{s} " + "/".join(f"{100 * np.nanmean(res[f'{s}__{r}'][te]):.0f}" for r in
                                             ("linear_cw", "knn10_cw", "mlp_cw")) for s in SETTINGS)
        print(f"    fold {fi:2d}: lin_cw/10NN_cw/MLP_cw  {line}  ({time.time() - t0:.0f} s)", flush=True)
    return res, {"removed": rows}


def contrasts():
    C = []
    for w, a_, p_ in (("paper", "artist128", "pca_matched"), ("balanced", "artist128_bal", "pca_matched_bal")):
        D = {r: {(a_, r): 1, (p_, r): -1} for r in READOUTS}
        for r in READOUTS:
            C.append((f"D_{r}", f"{a_} - {p_}, {r}", D[r], "component", w))
        for name, x, z in (("I1", "linear", "knn10"), ("I1cw", "linear_cw", "knn10_cw"), ("I2cw", "linear_cw", "mlp_cw")):
            coef = dict(D[x])
            for k, v in D[z].items():
                coef[k] = coef.get(k, 0) - v
            C.append((name, f"D_{x} - D_{z} (D = {a_} - {p_})", coef, "interaction", w))
    L = {r: {("leace", r): 1, ("none", r): -1} for r in READOUTS}
    for r in READOUTS:
        C.append((f"L_{r}", f"leace - none, {r}", L[r], "component", "leace"))
    coef = dict(L["linear_cw"])
    for k, v in L["mlp_cw"].items():
        coef[k] = coef.get(k, 0) - v
    C.append(("J2cw", "L_linear_cw - L_mlp_cw (L = leace - none)", coef, "interaction", "leace"))
    return C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("ARTEMIS_ROOT", "."))
    ap.add_argument("--boot", type=int, default=10000)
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
    todo = [e for e in ENCODERS if not a.encoders or e[1] in a.encoders]
    sfx = "_pilot" if a.pilot else ""
    if a.pilot:
        if not a.encoders:
            todo = [e for e in ENCODERS if e[1] in ("dinov2_vitl14", "siglip2_so400m")]
        folds, a.boot = folds[:2], 300
    out = root / "results" / "interpretability"
    ck = out / "rev_ckpt"
    print(f"{len(meta):,} paintings, {len(todo)} models, {len(folds)} folds", flush=True)

    t_start = time.time()
    tb = TimeBudget(a.stop_after)
    results = {}
    for name, tag in todo:
        path = ck / f"interp17_{tag}{sfx}.npz"
        got = None if a.fresh else ckpt_load(path)
        if got is not None:
            print(f"  {name:22s} from checkpoint", flush=True)
            results[tag] = (name, got[0], got[1])
            continue
        F = load_features(root, tag, files)
        if F is None:
            print(f"  {name:22s} features not found, skipped", flush=True)
            continue
        print(f"  {name:22s} dim {F.shape[1]}", flush=True)
        tb.before()
        t0 = time.time()
        res, info = run_model(F, artist, y, sp, folds, nc, torch, dev, topk, t0)
        info["minutes"] = round((time.time() - t0) / 60, 1)
        ckpt_save(path, res, info)
        tb.after()
        results[tag] = (name, res, info)
        del F

    tb.before_summary()
    if not results:
        sys.exit("No features found.")
    acc_rows, con_rows, rem_rows = [], [], []
    for tag, (name, res, info) in results.items():
        done = ~np.isnan(res["none__linear"])
        R = {(s, r): res[f"{s}__{r}"] for s in SETTINGS for r in READOUTS}
        pt, bd = measure_table(R, done, artist, y, nc, a.boot, MEASURES)
        acc_rows += accuracy_rows(pt, bd, list(R), MEASURES, {"encoder": name})
        for cname, formula, coef, fam, w in contrasts():
            con_rows += contrast_rows(pt, bd, [(cname, formula, coef, fam)], MEASURES, a.boot,
                                      {"encoder": name, "directions": w})
        rem_rows += [{"encoder": name, **r} for r in info["removed"]]
    con = add_holm(pd.DataFrame(con_rows), ["contrast", "directions", "measure"])
    con.loc[con["family"] == "component", "p_holm"] = np.nan

    out.mkdir(parents=True, exist_ok=True)
    stem = "interp17_balance" + sfx
    with excel_writer(out / f"{stem}.xlsx") as w:
        pd.DataFrame(acc_rows).round(3).to_excel(w, sheet_name="accuracy", index=False)
        con.round(4).to_excel(w, sheet_name="contrasts", index=False)
        pd.DataFrame(rem_rows).round(3).to_excel(w, sheet_name="removed", index=False)
        pd.Series({"bootstrap": a.boot, "bootstrap_unit": "artist (paired over settings and readouts)", "seed": 42,
                   "folds": len(folds), "settings": ", ".join(SETTINGS),
                   "artist128_bal": "artist directions with weight n_g / n_artist (every artist has total weight 1)",
                   "pca_matched_bal": "top-r PCA directions with the removed variance of artist128_bal",
                   "readouts": "linear (ridge, paper); knn10 (paper); linear_cw (class-weighted ridge, strength by "
                               "balanced accuracy); knn10_cw (votes weighted by inverse class size); mlp_cw "
                               "(class-weighted cross-entropy, early stopping on balanced accuracy)",
                   "measures": "overall; balanced = mean over movements; artist_macro = mean over artists",
                   "holm": "over models within contrast x directions x measure (components without Holm)",
                   "device": dev, "minutes_this_run": round((time.time() - t_start) / 60, 1)}).to_frame(
            "value").to_excel(w, sheet_name="settings")
    np.savez_compressed(out / f"interp17_correct{sfx}.npz",
                        **{f"{tag}__{k}": v for tag, (_, res, _) in results.items() for k, v in res.items()})
    print(f"\nWritten: {out / (stem + '.xlsx')}  ({(time.time() - t_start) / 60:.1f} min)")
    for w_ in ("paper", "balanced"):
        for cname in ("I1", "I1cw", "I2cw"):
            g = con[(con.contrast == cname) & (con.directions == w_) & (con.measure == "overall")]
            if len(g):
                print(f"  {w_:8s} {cname:5s} ({g.formula.iloc[0]}): {g.estimate.min():6.1f} to {g.estimate.max():6.1f};"
                      f" Holm p < 0.05 in {int((g.p_holm < 0.05).sum())}/{len(g)}")


if __name__ == "__main__":
    main()
