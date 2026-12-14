"""Reviewer 3, comment 6: Table 4 (primary comparisons) with the ACTUAL variance-matched PCA removal.

Author: Bahadır Elmas

The paper's primary family (interp03 Part B + interp04): for every model, on the 10 artist-disjoint folds,
  P1-P3  artist 128 minus variance-matched PCA for the same-artist share among the 10 nearest test paintings,
         10-NN movement accuracy and linear (ridge) movement accuracy
  P4-P5  movement LEACE minus no removal for 10-NN and linear movement accuracy
with the artist-level paired cluster bootstrap (B = 10,000, the resampling of interp04) and Holm's correction
jointly over the 50 tests.
In the first version the PCA value was interpolated painting by painting between the two PCA settings that bracket
the removed variance of artist 128 (r = 32 and 128). Here the PCA value is the actual removal: on every fold the
number of principal components whose removed share of the training variance is closest to that of artist 128
(as in Tables 5 and 7). The interpolated values are recomputed as well, as a check that this script reproduces
Table 4 of the first version, and for Appendix C.
Everything is deterministic (ridge, nearest neighbours, PCA, artist directions, LEACE); no neural network.

Per movement (exploratory, the old Table 6, now in Appendix B): artist 128 minus variance-matched PCA (linear,
10-NN) and the effect of LEACE on 10-NN, averaged over the models painting by painting, with the movement-wise
cluster bootstrap of interp04; both with the actual and with the interpolated PCA.

Output  results/interpretability/interp25_table4.xlsx   sheets actual (new Table 4), interpolated (old Table 4),
        matching (r* and w per model), per_movement, settings;  results/interpretability/interp25_correct.npz
Usage   python interpretability/interp25_table4.py [--gpu] [--pilot]
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from interp_r3_common import (ENCODERS, TopK, load_features, load_meta, load_splits, unit, knn_vote,  # noqa
                              FoldStore, TimeBudget, excel_writer, holm, Removals)
from interp03_probe import make_removal, ridge_select_predict  # noqa: E402

SETTINGS = [("none", "none", 0), ("artist128", "artist", 128), ("pca8", "pca", 8), ("pca32", "pca", 32),
            ("pca128", "pca", 128), ("pca256", "pca", 256), ("leace", "leace", 19)]
MEAS = ("same_artist", "knn10", "linear")


def run_model(F, artist, y, sp, folds, topk, store, tb, t0):
    nc = int(y.max()) + 1
    for fi, col in enumerate(folds, start=1):
        if store.done(col):
            continue
        tb.before()
        v = sp[col].to_numpy()
        tr, va, te = (np.where(v == s)[0] for s in ("train", "val", "test"))
        rng = np.random.default_rng(42 + fi)
        tot_var = F[tr].var(0).sum()
        rec = {"fold": fi}
        funcs = {}
        for lab, kind, r in SETTINGS:                         # as interp03 Part B (old Table 4)
            f, _ = make_removal(F, tr, artist, y, kind, min(r, F.shape[1] - 1), rng)
            funcs[lab] = f
        Ft = F[tr]
        v_art = 1 - funcs["artist128"](Ft).var(0).sum() / tot_var
        # actual variance-matched PCA exactly as in Tables 5 and 7 (interp16: Removals, float64 eigendecomposition)
        rem = Removals(F, tr, artist, y, seed=42 + fi)
        r_star = rem.matched_r("pca", rem.var_art(rem.get("artist", 128)))
        funcs["pca_matched"] = rem.get("pca", r_star)
        rec.update({"v_artist128": float(v_art), "r_star": r_star,
                    "v_pca_matched": float(1 - funcs["pca_matched"](Ft).var(0).sum() / tot_var)})
        for lab, g in funcs.items():
            Gtr_raw = g(F[tr])
            rec[f"v_{lab}"] = float(1 - Gtr_raw.var(0).sum() / tot_var)
            Gtr, Gva, Gte = unit(Gtr_raw), unit(g(F[va])), unit(g(F[te]))
            nb = topk(Gte, Gte, 10, self_cols=np.arange(len(te)))
            store.put(f"{lab}__same_artist", te, (artist[te][nb] == artist[te][:, None]).mean(1).astype(np.float32))
            nb = tr[topk(Gte, Gtr, 10)]
            store.put(f"{lab}__knn10", te, (knn_vote(nb, y, nc) == y[te]).astype(np.float32))
            store.put(f"{lab}__linear", te,
                      (ridge_select_predict(Gtr, y[tr], Gva, y[va], Gte, nc) == y[te]).astype(np.float32))
        store.finish_fold(col, [rec])
        tb.after()
        print(f"    fold {fi:2d}: r* = {r_star}, removed variance artist {100 * v_art:.2f}% / pca "
              f"{100 * rec['v_pca_matched']:.2f}%  ({time.time() - t0:.0f} s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("ARTEMIS_ROOT", "."))
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--encoders", nargs="*")
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--threads", type=int, default=0, help="accepted for job chains")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--stop-after", type=float, default=0)
    ap.add_argument("--pilot", action="store_true")
    a = ap.parse_args()
    root = Path(a.root).resolve()
    topk = TopK(a.gpu)
    meta, files, artist, movs, y = load_meta(root)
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
    tb = TimeBudget(a.stop_after)
    t_start = time.time()
    stores = {}
    for name, tag in todo:
        store = FoldStore(ck / f"interp25_{tag}{sfx}.npz", len(y), a.fresh)
        stores[tag] = (name, store)
        if all(store.done(c) for c in folds):
            print(f"  {name:22s}: from checkpoint", flush=True)
            continue
        F = load_features(root, tag, files)
        if F is None:
            stores.pop(tag)
            print(f"  {name:22s} features not found, skipped", flush=True)
            continue
        print(f"  {name:22s} dim {F.shape[1]}", flush=True)
        run_model(F, artist, y, sp, folds, topk, store, tb, time.time())
        del F
    tb.before_summary()

    # bootstrap exactly as interp04: artists = sorted unique artist names, rng 42
    names_art = meta["artist"].to_numpy()
    _, gi = np.unique(names_art, return_inverse=True)
    m = gi.max() + 1
    cnt = np.bincount(gi, minlength=m).astype(float)
    rng = np.random.default_rng(42)
    W = np.zeros((a.boot, m), np.float32)
    for b in range(a.boot):
        np.add.at(W[b], rng.integers(0, m, m), 1.0)

    def test(d, mask):
        dd = np.where(mask, d, 0.0)
        c = np.bincount(gi, weights=mask.astype(float), minlength=m)
        dist = 100 * (W @ np.bincount(gi, weights=dd, minlength=m)) / (W @ c)
        est = 100 * d[mask].mean()
        p = min(1.0, 2 * min((dist <= 0).mean(), (dist >= 0).mean()) + 1.0 / a.boot)
        return est, np.percentile(dist, 2.5), np.percentile(dist, 97.5), p

    rows_act, rows_int, match, pm = [], [], [], {}
    for tag, (name, store) in stores.items():
        A = store.arrays
        mask = ~np.isnan(A["none__linear"])
        rec = pd.DataFrame(store.info["records"])
        vmean = {lab: rec[f"v_{lab}"].mean() for lab, _, _ in SETTINGS}
        v_art = vmean["artist128"]
        pcas = sorted([("none", 0.0)] + [(f"pca{r}", vmean[f"pca{r}"]) for r in (8, 32, 128, 256)], key=lambda t: t[1])
        xs = np.array([t[1] for t in pcas])
        j = int(np.clip(np.searchsorted(xs, v_art), 1, len(xs) - 1))
        w = float(np.clip((v_art - xs[j - 1]) / (xs[j] - xs[j - 1]), 0, 1))
        lo_s, hi_s = pcas[j - 1][0], pcas[j][0]
        match.append({"encoder": name, "removed_artist128_pct": 100 * v_art,
                      "r_star_min": int(rec.r_star.min()), "r_star_max": int(rec.r_star.max()),
                      "removed_pca_matched_pct": 100 * rec.v_pca_matched.mean(),
                      "max_abs_gap_points": 100 * (rec.v_pca_matched - rec.v_artist128).abs().max(),
                      "interpolation": f"{lo_s} / {hi_s}", "w": w})
        for meas in MEAS:
            art = A[f"artist128__{meas}"].astype(np.float64)
            act = A[f"pca_matched__{meas}"].astype(np.float64)
            itp = (1 - w) * A[f"{lo_s}__{meas}"].astype(np.float64) + w * A[f"{hi_s}__{meas}"].astype(np.float64)
            if meas in ("knn10", "linear"):                    # per painting, for the per-movement table
                pm.setdefault(("act", meas), []).append(art - act)
                pm.setdefault(("itp", meas), []).append(art - itp)
                pm.setdefault(("leace", meas), []).append(A[f"leace__{meas}"].astype(np.float64)
                                                         - A[f"none__{meas}"].astype(np.float64))
                pm.setdefault(("none", meas), []).append(A[f"none__{meas}"].astype(np.float64))
            for rows, ref in ((rows_act, act), (rows_int, itp)):
                est, lo, hi, p = test(np.nan_to_num(art - ref), mask)
                rows.append({"encoder": name, "comparison": "artist128 - PCA (variance-matched)", "measure": meas,
                             "artist_value": 100 * art[mask].mean(), "pca_value": 100 * ref[mask].mean(),
                             "difference": est, "ci_lo": lo, "ci_hi": hi, "p_boot": p})
        for meas in ("knn10", "linear"):
            d = A[f"leace__{meas}"].astype(np.float64) - A[f"none__{meas}"].astype(np.float64)
            est, lo, hi, p = test(np.nan_to_num(d), mask)
            row = {"encoder": name, "comparison": "movement LEACE - none", "measure": meas,
                   "difference": est, "ci_lo": lo, "ci_hi": hi, "p_boot": p}
            rows_act.append(dict(row))
            rows_int.append(dict(row))
    act, itp = pd.DataFrame(rows_act), pd.DataFrame(rows_int)

    # per movement, exactly as interp04 (mean over the models per painting; movement-wise cluster bootstrap)
    mi = np.asarray(y)
    M = len(movs)
    cell = gi * M + mi
    full = np.all([~np.isnan(st.arrays["none__linear"]) for _, st in stores.values()], axis=0)
    denM = W @ np.bincount(cell, weights=full.astype(float), minlength=m * M).reshape(m, M).astype(np.float32)
    pm_rows = []
    dists = {}
    for k_, vs in pm.items():
        davg = np.nan_to_num(np.mean(vs, axis=0))
        Sd = np.bincount(cell, weights=np.where(full, davg, 0.0), minlength=m * M).reshape(m, M).astype(np.float32)
        with np.errstate(invalid="ignore", divide="ignore"):
            dists[k_] = (100 * (W @ Sd) / denM, davg)
    for j, mv in enumerate(movs):
        sel = full & (mi == j)
        row = {"movement": mv, "paintings": int((mi == j).sum()), "artists": int(len(np.unique(gi[mi == j]))),
               "models": len(stores)}
        for (kind, meas), (perm, davg) in dists.items():
            if kind == "none":
                row[f"none_{meas}"] = 100 * davg[sel].mean()
                continue
            dist = perm[:, j]
            dist = dist[np.isfinite(dist)]
            col = {"act": "artist128_vs_pca_actual_", "itp": "artist128_vs_pca_interpolated_",
                   "leace": "leace_"}[kind] + meas
            row[col] = 100 * davg[sel].mean()
            row[col + "_lo"], row[col + "_hi"] = np.percentile(dist, 2.5), np.percentile(dist, 97.5)
        pm_rows.append(row)
    pm_tab = pd.DataFrame(pm_rows)
    for df in (act, itp):
        df["p_holm"] = holm(df["p_boot"].to_numpy())          # jointly over the 50 tests, as in the paper
    out.mkdir(parents=True, exist_ok=True)
    stem = "interp25_table4" + sfx
    with excel_writer(out / f"{stem}.xlsx") as wr:
        act.round(4).to_excel(wr, sheet_name="actual", index=False)
        itp.round(4).to_excel(wr, sheet_name="interpolated", index=False)
        pd.DataFrame(match).round(4).to_excel(wr, sheet_name="matching", index=False)
        pm_tab.round(4).to_excel(wr, sheet_name="per_movement", index=False)
        pd.Series({"bootstrap": a.boot, "bootstrap_unit": "artist (as interp04: sorted artist names, rng 42)",
                   "holm": "jointly over the 50 primary tests (10 models x 5)",
                   "actual": "PCA with the r* whose removed training variance is closest to artist 128 (per fold)",
                   "interpolated": "first version: painting-wise linear interpolation between the bracketing PCA "
                                   "settings at the fold-averaged removed variance (interp04)",
                   "minutes": round((time.time() - t_start) / 60, 1)}).to_frame("value").to_excel(
            wr, sheet_name="settings")
    np.savez_compressed(out / f"interp25_correct{sfx}.npz",
                        **{f"{tag}__{k}": v for tag, (_, st) in stores.items() for k, v in st.arrays.items()})
    print(f"\nWritten: {out / (stem + '.xlsx')}")
    print(act[act.comparison.str.contains("PCA")].pivot(index="encoder", columns="measure",
                                                         values="difference").round(1).to_string())


if __name__ == "__main__":
    main()
