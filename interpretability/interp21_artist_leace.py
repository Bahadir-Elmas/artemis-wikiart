"""Reviewer 3, comment 2: erasure of ARTIST identity with LEACE, and movement accuracy afterwards.

Author: Bahadır Elmas

LEACE removes the K - 1 dimensions through which K artist labels are linearly decodable. A fold has 753-765 training
artists, and the smallest feature dimension is 768, so with all artists almost the whole space would be erased.
Three levels are therefore used (artists counted on the training paintings of each fold):
  aleace50    artists with at least 50 training paintings (221-242 artists, about 80% of the training paintings)
              PRIMARY
  aleace20    artists with at least 20 training paintings (467-482 artists, about 94%)
  aleaceall   all training artists (the reviewer's literal request; interpreted only where the dimension allows)
LEACE is estimated on the training paintings of the selected artists and applied to all paintings; the readouts are
trained on all training paintings, as everywhere in the paper. Neutral control at every level (*_shuf): the same
LEACE after shuffling the artist labels within movements (every artist keeps its number of paintings per movement):
the same number of dimensions is erased, but not artist identity. Because a pseudo-artist keeps the movement
composition of a real artist, this control also erases the movement-mean structure; the contrast "real minus
shuffled" therefore isolates the artist-specific directions. A second control at the primary level
(aleace50_rand) shuffles the labels across all selected paintings: same rank, no movement structure.
More than half of the WikiArt artists (498 of 936) have paintings in more than one movement, so erasing artist
identity does not by construction erase movement information.

Part M (movement): settings none, aleace{50,20,all} and their *_shuf controls; readouts linear (ridge), 10-NN,
  logistic regression, RBF kernel ridge, MLP and Lin-CE (interp_r3_common). Primary contrast: E50_R =
  acc(R, aleace50) - acc(R, aleace50_shuf) for every readout R, and its readout interactions (I1, I2, K1-K3, ...).
  Artist-level paired cluster bootstrap (B = 10,000); Holm over the 10 models within contrast x family x measure.
Part V (checks of the erasure), for every level:
  seen     artists of the level with at least 10 training paintings: their training paintings split 80/20 within
           artist; linear (ridge) and 10-NN artist recognition on the 20% (LEACE was fitted on these paintings)
  unseen   test artists with at least 10 test paintings, recognised among themselves (interp15, Part U)
  same-artist share among the 10 nearest test paintings (Table 4 of the paper)

Output  results/interpretability/interp21_artist_leace.xlsx   sheets accuracy, contrasts, erasure, checks, selection,
        settings;  results/interpretability/interp21_correct.npz;  checkpoints in results/interpretability/rev_ckpt
Usage   python interpretability/interp21_artist_leace.py --gpu [--pilot] [--parts M V]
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
from interp_r3_common import (ENCODERS, TopK, load_features, load_meta, load_splits, unit, var_decomposition,  # noqa
                              artist_leace, run_fold, seed_of, FoldStore, TimeBudget, torch_or_exit, pick_device,
                              measure_table, accuracy_rows, contrast_rows, contrast_specs, holm_by, excel_writer,
                              ridge_refit_predict, knn_vote, READOUTS_ALL)

LEVELS = (("50", 50), ("20", 20), ("all", 1))
SETTINGS = ["none", "aleace50", "aleace50_shuf", "aleace50_rand"] + \
    [f"aleace{l}{s}" for l, _ in LEVELS[1:] for s in ("", "_shuf")]
MEASURES = ("overall", "balanced", "artist_macro")


def leace_settings(F, tr, artist, y, fi):
    funcs, info = {"none": lambda X: X}, []
    for lname, m in LEVELS:
        for shuf in ((False, "within", "all") if lname == "50" else (False, "within")):
            s = f"aleace{lname}" + {False: "", "within": "_shuf", "all": "_rand"}[shuf]
            f, inf = artist_leace(F, tr, artist, y, m, shuf, seed_of(21, fi, m, 0 if shuf != "all" else 1))
            funcs[s] = f
            b0, b1 = var_decomposition(F[tr], y[tr]), var_decomposition(f(F[tr]), y[tr])
            info.append({"fold": fi, "setting": s, "min_works": m, **inf, "dim": F.shape[1],
                         "erased_share_of_dim_pct": 100 * inf["rank"] / F.shape[1],
                         "removed_total_pct": 100 * (1 - b1[0] / b0[0]),
                         "removed_between_pct": 100 * (1 - b1[1] / b0[1]),
                         "removed_within_pct": 100 * (1 - b1[2] / b0[2])})
    return funcs, info


def part_movement(F, artist, y, sp, folds, nc, torch, dev, topk, store, tb, t0):
    for fi, col in enumerate(folds, start=1):
        if store.done(col):
            continue
        tb.before()
        v = sp[col].to_numpy()
        tr, va, te = (np.where(v == s)[0] for s in ("train", "val", "test"))
        funcs, info = leace_settings(F, tr, artist, y, fi)
        preds, sel = run_fold(F, y, tr, va, te, funcs, READOUTS_ALL, nc, torch, dev, topk,
                              {"krr": seed_of(21, fi, 1), "mlp": seed_of(21, fi, 2), "linsgd": seed_of(21, fi, 3)})
        for (s, r), p in preds.items():
            store.put(f"{s}__{r}", te, (p == y[te]).astype(np.float32))
        store.finish_fold(col, [{"kind": "erasure", **i} for i in info] +
                          [{"kind": "selection", "fold": fi, **x} for x in sel])
        tb.after()
        line = "  ".join(f"{s} " + "/".join(f"{100 * np.mean(preds[(s, r)] == y[te]):.0f}"
                                            for r in ("linear", "knn10", "mlp")) for s in SETTINGS)
        print(f"    M fold {fi:2d}: lin/10NN/MLP  {line}  ({time.time() - t0:.0f} s)", flush=True)


def part_checks(F, artist, y, sp, folds, topk, store, tb, t0, min_test=10):
    for fi, col in enumerate(folds, start=1):
        if store.done(col):
            continue
        tb.before()
        v = sp[col].to_numpy()
        tr, te = np.where(v == "train")[0], np.where(v == "test")[0]
        funcs, _ = leace_settings(F, tr, artist, y, fi)
        rec = []
        # unseen artists (interp15 Part U) and same-artist share
        cnt = np.bincount(artist[te], minlength=artist.max() + 1)
        selU = te[cnt[artist[te]] >= min_test]
        labU = pd.factorize(artist[selU])[0]
        rng = np.random.default_rng(42 + fi)
        half = np.zeros(len(selU), int)
        for a_ in range(labU.max() + 1):
            idx = np.where(labU == a_)[0]
            idx = idx[rng.permutation(len(idx))]
            half[idx[len(idx) // 2:]] = 1
        for s, g in funcs.items():
            Gte = unit(g(F[te]))
            nb = topk(Gte, Gte, 10, self_cols=np.arange(len(te)))
            same = (artist[te][nb] == artist[te][:, None]).mean(1)
            store.put(f"{s}__same_artist", te, same.astype(np.float32))
            GU = unit(g(F[selU]))
            for h in (0, 1):
                a_, b_ = np.where(half == h)[0], np.where(half != h)[0]
                pl = ridge_refit_predict(GU[a_], labU[a_], GU[b_], labU.max() + 1)
                pk = knn_vote(topk(GU[b_], GU[a_], 10), labU[a_], labU.max() + 1)
                store.put(f"{s}__unseen_linear", selU[b_], (pl == labU[b_]).astype(np.float32))
                store.put(f"{s}__unseen_knn10", selU[b_], (pk == labU[b_]).astype(np.float32))
        # seen artists of every level
        from sklearn.model_selection import train_test_split
        cntT = np.bincount(artist[tr], minlength=artist.max() + 1)
        for lname, m in LEVELS:
            selS = tr[(cntT[artist[tr]] >= max(m, 10))]
            labS = pd.factorize(artist[selS])[0]
            i1, i2 = train_test_split(np.arange(len(selS)), test_size=0.2, stratify=labS, random_state=42 + fi)
            for s in ("none", f"aleace{lname}", f"aleace{lname}_shuf"):
                G = unit(funcs[s](F[selS]))
                pl = ridge_refit_predict(G[i1], labS[i1], G[i2], labS.max() + 1)
                pk = knn_vote(topk(G[i2], G[i1], 10), labS[i1], labS.max() + 1)
                rec.append({"fold": fi, "level": lname, "setting": s, "artists": int(labS.max() + 1),
                            "test_paintings": int(len(i2)), "seen_linear_pct": 100 * float((pl == labS[i2]).mean()),
                            "seen_knn10_pct": 100 * float((pk == labS[i2]).mean()),
                            "chance_pct": 100 / (labS.max() + 1)})
        store.finish_fold(col, [{"kind": "seen", **r} for r in rec] +
                          [{"kind": "unseen_info", "fold": fi, "test_artists": int(labU.max() + 1),
                            "paintings": int(len(selU))}])
        tb.after()
        print(f"    V fold {fi:2d} done ({time.time() - t0:.0f} s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("ARTEMIS_ROOT", "."))
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--parts", nargs="*", default=["M", "V"])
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
    print(f"{len(meta):,} paintings, {len(todo)} models, {len(folds)} folds, parts {' '.join(a.parts)}", flush=True)
    t_start = time.time()
    tb = TimeBudget(a.stop_after)
    stores = {}
    for name, tag in todo:
        F = None
        for part in a.parts:
            store = FoldStore(ck / f"interp21_{part}_{tag}{sfx}.npz", len(y), a.fresh)
            stores[(part, tag)] = (name, store)
            if all(store.done(c) for c in folds):
                print(f"  {name:22s} part {part}: from checkpoint", flush=True)
                continue
            if F is None:
                F = load_features(root, tag, files)
                if F is None:
                    print(f"  {name:22s} features not found, skipped", flush=True)
                    stores.pop((part, tag))
                    break
                print(f"  {name:22s} dim {F.shape[1]}", flush=True)
            t0 = time.time()
            if part == "M":
                part_movement(F, artist, y, sp, folds, nc, torch, dev, topk, store, tb, t0)
            else:
                part_checks(F, artist, y, sp, folds, topk, store, tb, t0)
        del F

    tb.before_summary()
    acc_rows, con_rows, era_rows, chk_rows, sel_rows = [], [], [], [], []
    fams = [(f"E{l}", {"plus": f"aleace{l}", "minus": f"aleace{l}_shuf"}) for l, _ in LEVELS] + \
           [(f"T{l}", {"plus": f"aleace{l}", "minus": "none"}) for l, _ in LEVELS] + \
           [(f"S{l}", {"plus": f"aleace{l}_shuf", "minus": "none"}) for l, _ in LEVELS] + \
           [("R50", {"plus": "aleace50", "minus": "aleace50_rand"}), ("Q50", {"plus": "aleace50_rand", "minus": "none"})]
    specs = contrast_specs(READOUTS_ALL, fams)
    for (part, tag), (name, store) in stores.items():
        A, info = store.arrays, store.info
        if part == "M":
            done = ~np.isnan(A["none__linear"])
            R = {(s, r): A[f"{s}__{r}"] for s in SETTINGS for r in READOUTS_ALL}
            pt, bd = measure_table(R, done, artist, y, nc, a.boot, MEASURES)
            acc_rows += accuracy_rows(pt, bd, list(R), MEASURES, {"encoder": name})
            for cname, formula, coef, kind, fam in specs:
                con_rows += contrast_rows(pt, bd, [(cname, formula, coef, kind)], MEASURES, a.boot,
                                          {"encoder": name, "contrast_family": fam})
            for r in info["records"]:
                if r["kind"] == "erasure":
                    era_rows.append({"encoder": name, **{k: v for k, v in r.items() if k != "kind"}})
                elif r["kind"] == "selection":
                    sel_rows.append({"encoder": name, **{k: v for k, v in r.items() if k != "kind"}})
        else:
            for s in SETTINGS:
                row = {"encoder": name, "setting": s}
                for k in ("same_artist", "unseen_linear", "unseen_knn10"):
                    v = A.get(f"{s}__{k}")
                    row[k + "_pct"] = 100 * float(np.nanmean(v)) if v is not None else np.nan
                chk_rows.append({"check": "test paintings", **row})
            seen = pd.DataFrame([r for r in info["records"] if r["kind"] == "seen"])
            if len(seen):
                g = seen.groupby(["level", "setting"], sort=False).mean(numeric_only=True).reset_index()
                chk_rows += [{"check": "seen artists", "encoder": name, **x} for x in
                             g.drop(columns="fold").to_dict("records")]
    con = pd.DataFrame(con_rows)
    if len(con):
        con = holm_by(con, ["contrast", "contrast_family", "measure"])
    out.mkdir(parents=True, exist_ok=True)
    stem = "interp21_artist_leace" + sfx
    with excel_writer(out / f"{stem}.xlsx") as w:
        pd.DataFrame(acc_rows).round(3).to_excel(w, sheet_name="accuracy", index=False)
        con.round(4).to_excel(w, sheet_name="contrasts", index=False)
        era = pd.DataFrame(era_rows)
        if len(era):
            era.groupby(["encoder", "setting"], sort=False).mean(numeric_only=True).reset_index().drop(
                columns="fold").round(3).to_excel(w, sheet_name="erasure", index=False)
        pd.DataFrame(chk_rows).round(3).to_excel(w, sheet_name="checks", index=False)
        pd.DataFrame(sel_rows).to_excel(w, sheet_name="selection", index=False)
        pd.Series({"bootstrap": a.boot, "bootstrap_unit": "artist (paired over settings and readouts)",
                   "levels": "aleace50: >= 50 training paintings (primary); aleace20: >= 20; aleaceall: all artists",
                   "control": "*_shuf: artist labels shuffled within movements before LEACE (same rank and the same "
                              "movement composition per pseudo-artist); aleace50_rand: labels shuffled across all "
                              "selected paintings (same rank, no movement structure)",
                   "primary": "E50 = aleace50 - aleace50_shuf, every readout, overall accuracy",
                   "readouts": ", ".join(READOUTS_ALL), "holm": "over models within contrast x family x measure",
                   "folds": len(folds), "device": dev,
                   "minutes_this_run": round((time.time() - t_start) / 60, 1)}).to_frame("value").to_excel(
            w, sheet_name="settings")
    np.savez_compressed(out / f"interp21_correct{sfx}.npz",
                        **{f"{part}__{tag}__{k}": v for (part, tag), (_, st) in stores.items()
                           for k, v in st.arrays.items()})
    print(f"\nWritten: {out / (stem + '.xlsx')}  ({(time.time() - t_start) / 60:.1f} min)")
    if len(con):
        for r in ("linear", "knn10", "mlp"):
            g = con[(con.contrast == f"X_{r}") & (con.contrast_family == "E50") & (con.measure == "overall")]
            print(f"  E50 {r:7s}: {g.estimate.min():6.1f} to {g.estimate.max():6.1f}; "
                  f"Holm p < 0.05 in {int((g.p_holm < 0.05).sum())}/{len(g)}")


if __name__ == "__main__":
    main()
