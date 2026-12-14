"""Revision analyses B, C, D and E (reviewers 1 and 2, academic editor): neutral controls, dimensionality,
readout training and normalisation, on the 10 artist-disjoint folds of the paper (movement classification).

Author: Bahadır Elmas

Part M (main). Removals, learned on the training paintings of each fold:
  none, artist 128, pca matched, movement LEACE                  as in the paper (Tables 5 and 9, interp11)
  pca 128            top-128 PCA directions: the same NUMBER of directions as artist 128 (reviewer 1, point 5)
  shuffled 128       the artist-direction estimator after shuffling the artist labels within each movement (group
                     sizes kept): the neutral control asked for by the editor and both reviewers
  wmpca matched      top-r directions of the movement-centred training features (within-movement variation only,
                     like the artist directions), r chosen so that the removed variance matches artist 128
                     (reviewer 1, point 4: movement-centred PCA)
  *_nonorm           artist 128, pca matched and LEACE WITHOUT re-normalising the rows to unit length afterwards
                     (reviewer 2, point 4; the editor's "normalization")
  leace_rawinput     LEACE learned and applied on the stored features BEFORE their unit normalisation; only run when
                     the stored features are not already of unit length
  Readouts: linear (ridge, as in the paper), 10-NN (as in the paper), MLP (interp11, unchanged), and linsgd: a linear
  softmax readout trained exactly like the MLP (standardised inputs, cross-entropy, Adam, weight decay, early
  stopping), so that the linear-versus-MLP comparison is not confounded by input scaling, loss or regularisation
  (reviewer 2, point 3). For the *_nonorm settings the 10-NN result is that of the normalised setting (cosine
  similarity does not depend on the row length).
  For every removal the share of the training variance it takes away is reported in total, between movements and
  within movements (reviewer 2, point 2).
Part W (sweep, reviewer 1, point 5). Linear readout only: artist, pca, wmpca, shuffle and random directions with
  r = 16, 32, 64, 128, 256, so that accuracy can be read against both the number of directions and the removed
  (total and between-movement) variance.

Contrasts (Part M; overall accuracy, balanced accuracy and artist-balanced accuracy):
  D_R(c)  = acc(R, artist 128) - acc(R, c)    for every readout R and control c in {pca matched, pca 128,
            shuffled 128, wmpca matched}
  I1(c) = D_linear - D_10NN,  I2(c) = D_linear - D_MLP,  I4(c) = D_linsgd - D_MLP,  I5(c) = D_linear - D_linsgd
  the same with the *_nonorm settings (control pca matched): I1n, I2n, I4n
  L_R = acc(R, LEACE) - acc(R, none), and for LEACE_nonorm (Ln_R) and LEACE_rawinput (Lr_R);
  J1 = L_linear - L_10NN, J2 = L_linear - L_MLP, J4 = L_linsgd - L_MLP (and J*n, J*r);
  N_R = acc(R, LEACE_nonorm) - acc(R, LEACE)
Artist-level paired cluster bootstrap (B = 10,000, the same resampled artists for every setting and readout); Holm
over the 10 models within contrast x control x measure.

Output  results/interpretability/interp16_controls.xlsx   sheets accuracy, contrasts, variance, sweep, settings
        results/interpretability/interp16_correct.npz       per-painting results
        results/interpretability/rev_ckpt/                  one checkpoint per model and part
Usage (Anaconda Prompt, artemis-gpu environment, from the repository folder):
    python interpretability/interp16_controls.py --pilot      # 2 models, 2 folds: a test run
    python interpretability/interp16_controls.py              # all models (about 10 hours on the CPU)
Options: --parts M W   --gpu   --threads N   --fresh
Run without --gpu: on the CPU the MLP of the four interp11 settings is interp11's own code with its seeds, so the
paper's numbers are reproduced exactly (verified); on the GPU they differ slightly.
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from interp_rev_common import (ENCODERS, TopK, load_features, load_features_raw, stored_norms, load_meta,  # noqa
                               load_splits, Removals, build_settings, var_decomposition, unit, knn_vote,
                               ridge_select_predict, torch_predict, make_removal, measure_table, contrast_rows,
                               add_holm, accuracy_rows, ckpt_load, ckpt_save, TimeBudget, torch_or_exit, pick_device,
                               excel_writer, ci)

SPEC = [("none", "none", 0), ("artist128", "artist", 128), ("pca_matched", "pca", "match"),
        ("leace", "leace", 0), ("pca128", "pca", 128), ("shuffled128", "shuffle", 128),
        ("wmpca_matched", "wmpca", "match")]
NONORM = ("artist128", "pca_matched", "leace")
SETTINGS = [s[0] for s in SPEC] + [f"{s}_nonorm" for s in NONORM]
SEED11 = ("none", "artist128", "pca_matched", "leace")         # the seeds of interp11 for these settings
READOUTS = ("linear", "knn10", "mlp", "linsgd")
CONTROLS = ("pca_matched", "pca128", "shuffled128", "wmpca_matched")
MEASURES = ("overall", "balanced", "artist_macro")
SWEEP_KINDS = ("artist", "pca", "wmpca", "shuffle", "random")
SWEEP_R = (16, 32, 64, 128, 256)


def seed_for(fi, s, readout):
    j = SEED11.index(s) if s in SEED11 else 10 + SETTINGS.index(s)
    return 1000 * fi + j if readout == "mlp" else 5000 * fi + j


def part_main(F, Fraw, artist, y, sp, folds, nc, torch, dev, topk, t0):
    n = len(y)
    sets = SETTINGS + (["leace_rawinput"] if Fraw is not None else [])
    res = {f"{s}__{r}": np.full(n, np.nan, np.float32) for s in sets for r in READOUTS}
    var_rows = []
    for fi, col in enumerate(folds, start=1):
        v = sp[col].to_numpy()
        tr, va, te = (np.where(v == s)[0] for s in ("train", "val", "test"))
        rem = Removals(F, tr, artist, y, seed=42 + fi)
        funcs, rs, targets = build_settings(rem, SPEC)
        base = var_decomposition(F[tr], y[tr])
        for s in sets:
            nonorm = s.endswith("_nonorm")
            if s == "leace_rawinput":
                g = make_removal(Fraw, tr, artist, y, "leace", 19, np.random.default_rng(42 + fi))[0]
                Gtr, Gva, Gte = unit(g(Fraw[tr])), unit(g(Fraw[va])), unit(g(Fraw[te]))
                b0 = var_decomposition(Fraw[tr], y[tr])
                vd = var_decomposition(g(Fraw[tr]), y[tr])
            else:
                g = funcs[s.replace("_nonorm", "")]
                Rtr = g(F[tr])
                vd, b0 = var_decomposition(Rtr, y[tr]), base
                if nonorm:
                    Gtr, Gva, Gte = Rtr, g(F[va]), g(F[te])
                else:
                    Gtr, Gva, Gte = unit(Rtr), unit(g(F[va])), unit(g(F[te]))
            var_rows.append({"fold": fi, "setting": s, "r": rs.get(s.replace("_nonorm", ""), np.nan),
                             "removed_total_pct": 100 * (1 - vd[0] / b0[0]),
                             "removed_between_pct": 100 * (1 - vd[1] / b0[1]),
                             "removed_within_pct": 100 * (1 - vd[2] / b0[2]),
                             "between_share_of_removed_pct": 100 * (b0[1] - vd[1]) / max(b0[0] - vd[0], 1e-12)})
            res[f"{s}__linear"][te] = ridge_select_predict(Gtr, y[tr], Gva, y[va], Gte, nc) == y[te]
            if nonorm:
                res[f"{s}__knn10"][te] = res[f"{s.replace('_nonorm', '')}__knn10"][te]
            else:
                res[f"{s}__knn10"][te] = knn_vote(tr[topk(Gte, Gtr, 10)], y, nc) == y[te]
            for r, hidden in (("mlp", 512), ("linsgd", 0)):
                p, _ = torch_predict(torch, Gtr, y[tr], Gva, y[va], Gte, nc, seed_for(fi, s, r) if
                                     s != "leace_rawinput" else 9000 * fi + (0 if r == "mlp" else 1),
                                     hidden=hidden, device=dev)
                res[f"{s}__{r}"][te] = p == y[te]
        line = "  ".join(f"{s} " + "/".join(f"{100 * np.nanmean(res[f'{s}__{r}'][te]):.0f}" for r in READOUTS)
                         for s in ("none", "artist128", "pca_matched", "shuffled128", "wmpca_matched", "leace"))
        print(f"    M fold {fi:2d}: lin/10NN/MLP/linsgd  {line}  ({time.time() - t0:.0f} s)", flush=True)
    return res, {"variance": var_rows}


def part_sweep(F, artist, y, sp, folds, nc, t0):
    n = len(y)
    res = {f"{k}{r}__linear": np.full(n, np.nan, np.float32) for k in SWEEP_KINDS for r in SWEEP_R}
    res["none__linear"] = np.full(n, np.nan, np.float32)
    var_rows = []
    for fi, col in enumerate(folds, start=1):
        v = sp[col].to_numpy()
        tr, va, te = (np.where(v == s)[0] for s in ("train", "val", "test"))
        rem = Removals(F, tr, artist, y, seed=42 + fi)
        base = var_decomposition(F[tr], y[tr])
        res["none__linear"][te] = ridge_select_predict(F[tr], y[tr], F[va], y[va], F[te], nc) == y[te]
        for k in SWEEP_KINDS:
            for r in SWEEP_R:
                g = rem.get(k, min(r, F.shape[1] - 1))
                Rtr = g(F[tr])
                vd = var_decomposition(Rtr, y[tr])
                Gtr, Gva, Gte = unit(Rtr), unit(g(F[va])), unit(g(F[te]))
                res[f"{k}{r}__linear"][te] = ridge_select_predict(Gtr, y[tr], Gva, y[va], Gte, nc) == y[te]
                var_rows.append({"fold": fi, "kind": k, "r": r, "removed_total_pct": 100 * (1 - vd[0] / base[0]),
                                 "removed_between_pct": 100 * (1 - vd[1] / base[1]),
                                 "removed_within_pct": 100 * (1 - vd[2] / base[2])})
        print(f"    W fold {fi:2d} done ({time.time() - t0:.0f} s)", flush=True)
    return res, {"variance": var_rows}


def contrasts_main(has_raw):
    C = []
    for c in CONTROLS:
        D = {r: {("artist128", r): 1, (c, r): -1} for r in READOUTS}
        for r in READOUTS:
            C.append((f"D_{r}", f"artist128 - {c}, {r}", D[r], "component", c))
        for name, a_, b_ in (("I1", "linear", "knn10"), ("I2", "linear", "mlp"), ("I4", "linsgd", "mlp"),
                             ("I5", "linear", "linsgd")):
            coef = dict(D[a_])
            for k, v in D[b_].items():
                coef[k] = coef.get(k, 0) - v
            C.append((name, f"D_{a_} - D_{b_} (D = artist128 - {c})", coef, "interaction", c))
    Dn = {r: {("artist128_nonorm", r): 1, ("pca_matched_nonorm", r): -1} for r in READOUTS}
    for r in READOUTS:
        C.append((f"Dn_{r}", f"artist128_nonorm - pca_matched_nonorm, {r}", Dn[r], "component", "pca_matched"))
    for name, a_, b_ in (("I1n", "linear", "knn10"), ("I2n", "linear", "mlp"), ("I4n", "linsgd", "mlp")):
        coef = dict(Dn[a_])
        for k, v in Dn[b_].items():
            coef[k] = coef.get(k, 0) - v
        C.append((name, f"Dn_{a_} - Dn_{b_} (without re-normalisation)", coef, "interaction", "pca_matched"))
    variants = [("", "leace"), ("n", "leace_nonorm")] + ([("r", "leace_rawinput")] if has_raw else [])
    for sfx, s in variants:
        L = {r: {(s, r): 1, ("none", r): -1} for r in READOUTS}
        for r in READOUTS:
            C.append((f"L{sfx}_{r}", f"{s} - none, {r}", L[r], "component", "leace"))
        for name, a_, b_ in (("J1", "linear", "knn10"), ("J2", "linear", "mlp"), ("J4", "linsgd", "mlp")):
            coef = dict(L[a_])
            for k, v in L[b_].items():
                coef[k] = coef.get(k, 0) - v
            C.append((f"{name}{sfx}", f"L_{a_} - L_{b_} (L = {s} - none)", coef, "interaction", "leace"))
    for r in READOUTS:
        C.append((f"N_{r}", f"leace_nonorm - leace, {r}", {("leace_nonorm", r): 1, ("leace", r): -1},
                  "normalisation", "leace"))
    return C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("ARTEMIS_ROOT", "."))
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--parts", nargs="*", default=["M", "W"])
    ap.add_argument("--encoders", nargs="*")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--stop-after", type=float, default=0, help="minutes; for job chains (exit code 3)")
    ap.add_argument("--pilot", action="store_true")
    a = ap.parse_args()
    torch = torch_or_exit(a.threads) if "M" in a.parts else None
    dev = pick_device(torch, a.gpu) if torch is not None else "cpu"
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
    results, norm_rows = {}, []
    for name, tag in todo:
        F = None
        for part in a.parts:
            path = ck / f"interp16_{part}_{tag}{sfx}.npz"
            got = None if a.fresh else ckpt_load(path)
            if got is not None:
                print(f"  {name:22s} part {part}: from checkpoint", flush=True)
                results[(part, tag)] = (name, got[0], got[1])
                continue
            if F is None:
                F = load_features(root, tag, files)
                if F is None:
                    print(f"  {name:22s} features not found, skipped", flush=True)
                    break
                print(f"  {name:22s} dim {F.shape[1]}", flush=True)
            tb.before()
            t0 = time.time()
            if part == "M":
                nr = stored_norms(root, tag, files)
                unit_len = nr is not None and abs(nr[0] - 1) < 1e-3 and abs(nr[2] - 1) < 1e-3
                Fraw = None if unit_len else load_features_raw(root, tag, files)
                print(f"    stored row norms min {nr[0]:.4f} mean {nr[1]:.4f} max {nr[2]:.4f}: "
                      f"{'unit length, LEACE on raw input not needed' if unit_len else 'LEACE also on raw input'}",
                      flush=True)
                res, info = part_main(F, Fraw, artist, y, sp, folds, nc, torch, dev, topk, t0)
                info["norms"] = list(nr)
                del Fraw
            else:
                res, info = part_sweep(F, artist, y, sp, folds, nc, t0)
            info["minutes"] = round((time.time() - t0) / 60, 1)
            ckpt_save(path, res, info)
            tb.after()
            results[(part, tag)] = (name, res, info)
        del F

    tb.before_summary()
    if not results:
        sys.exit("No features found.")
    acc_rows, con_rows, var_rows, sweep_rows = [], [], [], []
    for (part, tag), (name, res, info) in results.items():
        if part == "M":
            norm_rows.append({"encoder": name, "stored_norm_min": info["norms"][0], "stored_norm_mean":
                              info["norms"][1], "stored_norm_max": info["norms"][2]})
            sets = [s for s in SETTINGS + ["leace_rawinput"] if f"{s}__linear" in res]
            done = ~np.isnan(res["none__linear"])
            R = {(s, r): res[f"{s}__{r}"] for s in sets for r in READOUTS}
            pt, bd = measure_table(R, done, artist, y, nc, a.boot, MEASURES)
            acc_rows += accuracy_rows(pt, bd, list(R), MEASURES, {"encoder": name})
            for cname, formula, coef, fam, ctrl in contrasts_main("leace_rawinput" in sets):
                con_rows += contrast_rows(pt, bd, [(cname, formula, coef, fam)], MEASURES, a.boot,
                                          {"encoder": name, "control": ctrl})
            vr = pd.DataFrame(info["variance"]).groupby("setting", sort=False).mean(numeric_only=True).reset_index()
            var_rows += [{"encoder": name, **row} for row in vr.drop(columns="fold").to_dict("records")]
        else:
            done = ~np.isnan(res["none__linear"])
            keys = ["none"] + [f"{k}{r}" for k in SWEEP_KINDS for r in SWEEP_R]
            R = {(k, "linear"): res[f"{k}__linear"] for k in keys}
            pt, bd = measure_table(R, done, artist, y, nc, a.boot, ("overall", "balanced"))
            vr = pd.DataFrame(info["variance"]).groupby(["kind", "r"]).mean(numeric_only=True)
            for k in keys:
                row = {"encoder": name, "kind": k.rstrip("0123456789") if k != "none" else "none",
                       "r": int(k[len(k.rstrip("0123456789")):]) if k != "none" else 0}
                for m in ("overall", "balanced"):
                    row[f"linear_{m}"] = pt[((k, "linear"), m)]
                if k != "none":
                    v = vr.loc[(row["kind"], row["r"])]
                    row.update({c: v[c] for c in ("removed_total_pct", "removed_between_pct", "removed_within_pct")})
                    row["linear_overall_lo"], row["linear_overall_hi"] = ci(bd[((k, "linear"), "overall")])
                sweep_rows.append(row)
    con = add_holm(pd.DataFrame(con_rows), ["contrast", "control", "measure"]) if con_rows else pd.DataFrame()
    if len(con):
        con.loc[con["family"] == "component", "p_holm"] = np.nan

    out.mkdir(parents=True, exist_ok=True)
    stem = "interp16_controls" + sfx
    with excel_writer(out / f"{stem}.xlsx") as w:
        pd.DataFrame(acc_rows).round(3).to_excel(w, sheet_name="accuracy", index=False)
        con.round(4).to_excel(w, sheet_name="contrasts", index=False)
        pd.DataFrame(var_rows).round(3).to_excel(w, sheet_name="variance", index=False)
        pd.DataFrame(sweep_rows).round(3).to_excel(w, sheet_name="sweep", index=False)
        pd.DataFrame(norm_rows).round(5).to_excel(w, sheet_name="stored_norms", index=False)
        pd.Series({"bootstrap": a.boot, "bootstrap_unit": "artist (paired over settings and readouts)", "seed": 42,
                   "folds": len(folds), "settings_M": ", ".join(SETTINGS) + " (+ leace_rawinput if needed)",
                   "readouts": "linear = ridge (paper); 10-NN (paper); MLP (interp11, unchanged); linsgd = linear "
                               "softmax trained like the MLP (standardised inputs, cross-entropy, Adam lr 1e-3, "
                               "weight decay 1e-4, batch 512, <= 30 epochs, early stopping patience 4)",
                   "shuffled128": "artist estimator after shuffling artist labels within movements (training paintings)",
                   "wmpca_matched": "top-r PCs of movement-centred training features, removed total variance "
                                    "matched to artist 128",
                   "nonorm": "rows not re-normalised after the removal; 10-NN copied from the normalised setting",
                   "variance": "share of the training variance removed, total / between movements / within movements",
                   "sweep": "linear readout; kinds " + ", ".join(SWEEP_KINDS) + "; r = " +
                            ", ".join(map(str, SWEEP_R)),
                   "holm": "over models within contrast x control x measure (interaction and normalisation "
                           "contrasts; components without Holm)",
                   "device": dev, "minutes_this_run": round((time.time() - t_start) / 60, 1)}).to_frame(
            "value").to_excel(w, sheet_name="settings")
    np.savez_compressed(out / f"interp16_correct{sfx}.npz",
                        **{f"{part}__{tag}__{k}": v for (part, tag), (_, res, _) in results.items()
                           for k, v in res.items()})
    print(f"\nWritten: {out / (stem + '.xlsx')}  ({(time.time() - t_start) / 60:.1f} min)")
    if len(con):
        for cname in ("I2", "I4", "I5"):
            for c in CONTROLS:
                g = con[(con.contrast == cname) & (con.control == c) & (con.measure == "overall")]
                if len(g):
                    print(f"  {cname} ({g.formula.iloc[0]}): {g.estimate.min():6.1f} to {g.estimate.max():6.1f}; "
                          f"Holm p < 0.05 in {int((g.p_holm < 0.05).sum())}/{len(g)}")


if __name__ == "__main__":
    main()
