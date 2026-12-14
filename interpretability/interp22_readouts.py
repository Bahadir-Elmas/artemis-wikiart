"""Reviewer 3, comments 3, 4 and 6 (and the dimension-matched control of comment 1): more readouts, robustness of
the MLP to its seed and weight decay, and accuracy against the removed variance for every readout.

Author: Bahadır Elmas

All on the 10 artist-disjoint folds of the paper, everything learned on the training paintings of a fold.

Part R (comments 1 and 3). Settings: none, artist 128, pca matched (the actual variance-matched PCA removal),
  pca 128, wmpca matched, wmpca 128 (new: movement-centred PCA with the same number of directions), shuffled 128,
  movement LEACE. Readouts: linear (ridge), 10-NN, logistic regression, RBF kernel ridge, MLP and Lin-CE
  (interp_r3_common). The readouts form a 2 x 2 design: squared loss on normalised inputs (ridge linear, kernel ridge
  nonlinear) and cross-entropy on standardised inputs (logistic regression linear, MLP nonlinear), plus 10-NN.
  Contrasts for every family X (artist 128 minus each control; LEACE minus none): the components X_R and
  I1 = X_linear - X_10NN, I2 = X_linear - X_MLP, K1 = X_linear - X_krr, K2 = X_logreg - X_MLP,
  K3 = X_linear - X_logreg, I4, I5. If results/interpretability/interp16_correct.npz exists, the MLP and Lin-CE
  results of the settings that interp16 has are taken from it (so that the numbers equal Tables 5 and 7 of the
  paper); the ridge and 10-NN results are recomputed and checked against interp16 (they are deterministic).
  The ridge strength chosen after every removal is reported (comment 6).
Part S (comment 4). The MLP with 10 seeds x 5 weight decays (1e-5, 1e-4 [paper], 1e-3, 1e-2, 1e-1), settings none,
  artist 128, pca matched, wmpca matched, shuffled 128, movement LEACE; plus a "selected" MLP whose weight decay is
  chosen on the validation artists for every fold, setting and seed. For every weight decay: the seed-averaged
  accuracy (bootstrap CIs) and, over the 10 seeds, mean, SD, minimum and maximum of D_MLP, L_MLP, I2 and J2, and the
  number of seeds whose sign differs from the seed mean.
Part W (comment 6). Sweep: artist, pca, wmpca, shuffle and random directions with r = 16, 32, 64, 128, 256; readouts
  linear, 10-NN, logistic regression, kernel ridge and MLP (one seed per fold); with the removed share of the total,
  between-movement and within-movement variance, for plots of accuracy against removed variance with CIs.
Artist-level paired cluster bootstrap (B = 10,000); Holm over the 10 models within contrast x family x measure.

Output  results/interpretability/interp22_readouts.xlsx (sheets R_accuracy, R_contrasts, R_selection, S_seeds,
        S_summary, S_contrasts, W_sweep, settings);  results/interpretability/interp22_correct.npz
Usage   python interpretability/interp22_readouts.py --gpu --parts R      (or S, or W; one chain per part)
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
                              unit, var_decomposition, run_fold, ridge_select, batch_train, seed_of, FoldStore,
                              TimeBudget, torch_or_exit, pick_device, measure_table, accuracy_rows, contrast_rows,
                              contrast_specs, holm_by, excel_writer, ci, READOUTS_ALL, WD_GRID, WD_PAPER)

SPEC_R = [("none", "none", 0), ("artist128", "artist", 128), ("pca_matched", "pca", "match"), ("pca128", "pca", 128),
          ("wmpca_matched", "wmpca", "match"), ("wmpca128", "wmpca", 128), ("shuffled128", "shuffle", 128),
          ("leace", "leace", 0)]
SETTINGS_R = [s[0] for s in SPEC_R]
CONTROLS_R = ("pca_matched", "pca128", "wmpca_matched", "wmpca128", "shuffled128")
SPEC_S = [("none", "none", 0), ("artist128", "artist", 128), ("pca_matched", "pca", "match"),
          ("wmpca_matched", "wmpca", "match"), ("shuffled128", "shuffle", 128), ("leace", "leace", 0)]
SETTINGS_S = [s[0] for s in SPEC_S]
CONTROLS_S = ("pca_matched", "wmpca_matched", "shuffled128")
N_SEEDS = int(os.environ.get("ARTEMIS_S_SEEDS", 10))           # 10 (fewer only in tests)
SWEEP_KINDS = ("artist", "pca", "wmpca", "shuffle", "random")
SWEEP_R = (16, 32, 64, 128, 256)
READOUTS_W = ("linear", "knn10", "logreg", "krr", "mlp")
MEASURES = ("overall", "balanced", "artist_macro")


def fold_idx(sp, col):
    v = sp[col].to_numpy()
    return (np.where(v == s)[0] for s in ("train", "val", "test"))


def part_R(F, artist, y, sp, folds, nc, torch, dev, topk, store, tb, t0):
    for fi, col in enumerate(folds, start=1):
        if store.done(col):
            continue
        tb.before()
        tr, va, te = fold_idx(sp, col)
        rem = Removals(F, tr, artist, y, seed=42 + fi)
        funcs, rs, targets = build_settings(rem, SPEC_R)
        preds, sel = run_fold(F, y, tr, va, te, funcs, READOUTS_ALL, nc, torch, dev, topk,
                              {"krr": seed_of(22, fi, 1), "mlp": seed_of(22, fi, 2), "linsgd": seed_of(22, fi, 3)})
        for (s, r), p in preds.items():
            store.put(f"{s}__{r}", te, (p == y[te]).astype(np.float32))
        store.finish_fold(col, [{"kind": "selection", "fold": fi, "r": rs.get(x["setting"]), **x} for x in sel])
        tb.after()
        line = "  ".join(f"{s} " + "/".join(f"{100 * np.mean(preds[(s, r)] == y[te]):.0f}"
                                            for r in ("linear", "logreg", "krr", "knn10", "mlp"))
                         for s in ("none", "artist128", "pca_matched", "wmpca_matched", "leace"))
        print(f"    R fold {fi:2d}: lin/LR/KRR/10NN/MLP  {line}  ({time.time() - t0:.0f} s)", flush=True)


def part_S(F, artist, y, sp, folds, nc, torch, dev, store, tb, t0):
    for fi, col in enumerate(folds, start=1):
        if store.done(col):
            continue
        tb.before()
        tr, va, te = fold_idx(sp, col)
        rem = Removals(F, tr, artist, y, seed=42 + fi)
        funcs, rs, _ = build_settings(rem, SPEC_S)
        rec = []
        for s in SETTINGS_S:
            g = funcs[s]
            G = (unit(g(F[tr])), unit(g(F[va])), unit(g(F[te])))
            p, _ = ridge_select(G[0], y[tr], G[1], y[va], G[2], nc)
            store.put(f"{s}__linear", te, (p == y[te]).astype(np.float32))
            members = [{"input": 0, "seed": seed_of(22, fi, 100 + k), "wd": w} for w in WD_GRID for k in
                       range(N_SEEDS)]
            pred, acc, ep = batch_train(torch, [G], members, y[tr], y[va], nc, hidden=512, device=dev)
            for j, mb in enumerate(members):
                k = j % N_SEEDS
                store.put(f"{s}__mlp__wd{mb['wd']:g}__seed{k}", te, (pred[j] == y[te]).astype(np.float32))
                rec.append({"kind": "member", "fold": fi, "setting": s, "wd": mb["wd"], "seed": k,
                            "val_acc": float(acc[j]), "epochs": int(ep[j]),
                            "test_acc": 100 * float((pred[j] == y[te]).mean())})
        store.finish_fold(col, rec)
        tb.after()
        d = pd.DataFrame([r for r in rec if r["setting"] in ("artist128", "pca_matched")])
        m = d.groupby(["setting", "wd"]).test_acc.mean().unstack(0)
        print(f"    S fold {fi:2d}: MLP artist128 - pca_matched by weight decay: " +
              "  ".join(f"{w:g}: {m.loc[w, 'artist128'] - m.loc[w, 'pca_matched']:+.1f}" for w in WD_GRID) +
              f"  ({time.time() - t0:.0f} s)", flush=True)


def part_W(F, artist, y, sp, folds, nc, torch, dev, topk, store, tb, t0):
    for fi, col in enumerate(folds, start=1):
        if store.done(col):
            continue
        tb.before()
        tr, va, te = fold_idx(sp, col)
        rem = Removals(F, tr, artist, y, seed=42 + fi)
        base = var_decomposition(F[tr], y[tr])
        rec = []
        groups = [{"none": rem.get("none")}] + [{f"{k}{r}": rem.get(k, min(r, F.shape[1] - 1)) for r in SWEEP_R}
                                                for k in SWEEP_KINDS]
        for gi, funcs in enumerate(groups):
            for s, g in funcs.items():
                vd = var_decomposition(g(F[tr]), y[tr])
                rec.append({"kind": "variance", "fold": fi, "setting": s, "removed_total_pct": 100 * (1 - vd[0] / base[0]),
                            "removed_between_pct": 100 * (1 - vd[1] / base[1]),
                            "removed_within_pct": 100 * (1 - vd[2] / base[2])})
            preds, sel = run_fold(F, y, tr, va, te, funcs, READOUTS_W, nc, torch, dev, topk,
                                  {"krr": seed_of(22, fi, 10 + gi), "mlp": seed_of(22, fi, 30 + gi), "linsgd": 0})
            for (s, r), p in preds.items():
                store.put(f"{s}__{r}", te, (p == y[te]).astype(np.float32))
            rec += [{"kind": "selection", "fold": fi, **x} for x in sel]
        store.finish_fold(col, rec)
        tb.after()
        print(f"    W fold {fi:2d} done ({time.time() - t0:.0f} s)", flush=True)


def reuse_interp16(out, tag, A, sfx):
    """MLP and Lin-CE from interp16 for its settings; returns a note. Ridge and 10-NN are compared."""
    p = out / f"interp16_correct{sfx}.npz"
    if not p.exists():
        return "interp16 results not found: MLP and Lin-CE computed here for all settings"
    z = np.load(p)
    took, diff = [], []
    for s in SETTINGS_R:
        for r in ("mlp", "linsgd", "linear", "knn10"):
            k = f"M__{tag}__{s}__{r}"
            if k not in z.files or f"{s}__{r}" not in A:
                continue
            old = z[k]
            if r in ("mlp", "linsgd"):
                A[f"{s}__{r}__new"] = A[f"{s}__{r}"]
                A[f"{s}__{r}"] = old.astype(np.float32)
                took.append(f"{s}/{r}")
            else:
                ok = ~np.isnan(old) & ~np.isnan(A[f"{s}__{r}"])
                if (old[ok] != A[f"{s}__{r}"][ok]).any():
                    diff.append(f"{s}/{r}: {(old[ok] != A[f'{s}__{r}'][ok]).mean():.4f}")
    note = f"MLP and Lin-CE from interp16 for {len(took)} setting-readout pairs"
    if diff:
        note += "; WARNING ridge/10-NN differ from interp16: " + ", ".join(diff)
    else:
        note += "; ridge and 10-NN identical to interp16"
    return note


def summary_R(name, tag, store, out, sfx, artist, y, nc, B):
    A = dict(store.arrays)
    note = reuse_interp16(out, tag, A, sfx)
    done = ~np.isnan(A["none__linear"])
    R = {(s, r): A[f"{s}__{r}"] for s in SETTINGS_R for r in READOUTS_ALL}
    pt, bd = measure_table(R, done, artist, y, nc, B, MEASURES)
    acc = accuracy_rows(pt, bd, list(R), MEASURES, {"encoder": name})
    fams = [(f"D({c})", {"plus": "artist128", "minus": c}) for c in CONTROLS_R] + \
           [("L", {"plus": "leace", "minus": "none"})]
    con = []
    for cname, formula, coef, kind, fam in contrast_specs(READOUTS_ALL, fams):
        con += contrast_rows(pt, bd, [(cname, formula, coef, kind)], MEASURES, B,
                             {"encoder": name, "contrast_family": fam})
    sel = [{"encoder": name, **{k: v for k, v in r.items() if k != "kind"}} for r in store.info["records"]]
    return acc, con, sel, A, note


def summary_S(name, store, artist, y, nc, B, fold_rows):
    A, info = store.arrays, store.info
    mem = pd.DataFrame([r for r in info["records"] if r["kind"] == "member"])
    done = ~np.isnan(A["none__linear"])
    keys = {}
    for s in SETTINGS_S:
        keys[(s, "linear")] = A[f"{s}__linear"]
        for w in WD_GRID:
            keys[(s, f"mlp_wd{w:g}")] = np.nanmean(np.stack([A[f"{s}__mlp__wd{w:g}__seed{k}"]
                                                             for k in range(N_SEEDS)]), 0)
        # selected weight decay: per fold, setting and seed, the weight decay with the best validation accuracy
        selv = np.full((N_SEEDS, len(y)), np.nan, np.float32)
        for (fi, k), g in mem[mem.setting == s].groupby(["fold", "seed"]):
            w = g.sort_values(["val_acc", "wd"], ascending=[False, True]).wd.iloc[0]
            fm = fold_rows[int(fi)]
            selv[int(k)][fm] = A[f"{s}__mlp__wd{w:g}__seed{int(k)}"][fm]
        keys[(s, "mlp_selected")] = np.nanmean(selv, 0)
    pt, bd = measure_table(keys, done, artist, y, nc, B, ("overall", "balanced"))
    variants = [f"mlp_wd{w:g}" for w in WD_GRID] + ["mlp_selected"]
    con = []
    for v in variants:
        fams = [(f"D({c})", {"plus": "artist128", "minus": c}) for c in CONTROLS_S] + \
               [("L", {"plus": "leace", "minus": "none"})]
        for fam, pm in fams:
            comp = {(pm["plus"], v): 1, (pm["minus"], v): -1}
            lin = {(pm["plus"], "linear"): 1, (pm["minus"], "linear"): -1}
            inter = dict(lin)
            for k_, c_ in comp.items():
                inter[k_] = inter.get(k_, 0) - c_
            for cname, coef, kind in ((f"X_{v}", comp, "component"), (f"Xlin - X_{v}", inter, "interaction")):
                con += contrast_rows(pt, bd, [(cname, f"{fam}: {cname}", coef, kind)], ("overall", "balanced"), B,
                                     {"encoder": name, "contrast_family": fam, "variant": v})
    # spread over seeds (point estimates, overall accuracy)
    seeds = []
    acc_seed = {}
    for s in SETTINGS_S:
        acc_seed[(s, "linear")] = 100 * np.nanmean(A[f"{s}__linear"][done])
        for w in WD_GRID:
            for k in range(N_SEEDS):
                acc_seed[(s, w, k)] = 100 * np.nanmean(A[f"{s}__mlp__wd{w:g}__seed{k}"][done])
    for w in WD_GRID:
        for fam, plus, minus in [(f"D({c})", "artist128", c) for c in CONTROLS_S] + [("L", "leace", "none")]:
            lin = acc_seed[(plus, "linear")] - acc_seed[(minus, "linear")]
            x = np.array([acc_seed[(plus, w, k)] - acc_seed[(minus, w, k)] for k in range(N_SEEDS)])
            for cname, vals in (("X_mlp", x), ("Xlin - X_mlp", lin - x)):
                sign = np.sign(vals.mean())
                seeds.append({"encoder": name, "wd": f"{w:g}", "contrast_family": fam, "contrast": cname,
                              "mean": vals.mean(), "sd": vals.std(ddof=1), "min": vals.min(), "max": vals.max(),
                              "seeds_with_other_sign": int((np.sign(vals) != sign).sum())})
    acc = accuracy_rows(pt, bd, list(keys), ("overall", "balanced"), {"encoder": name})
    ep = mem.groupby(["setting", "wd"]).agg(val_acc=("val_acc", "mean"), epochs=("epochs", "mean"),
                                            test_acc=("test_acc", "mean"), test_acc_sd=("test_acc", "std"))
    ep = ep.reset_index()
    ep["wd"] = ep["wd"].map(lambda v: f"{v:g}")
    ep.insert(0, "encoder", name)
    return acc, con, seeds, ep


def summary_W(name, store, artist, y, nc, B):
    A, info = store.arrays, store.info
    done = ~np.isnan(A["none__linear"])
    sets = ["none"] + [f"{k}{r}" for k in SWEEP_KINDS for r in SWEEP_R]
    R = {(s, r): A[f"{s}__{r}"] for s in sets for r in READOUTS_W if f"{s}__{r}" in A}
    pt, bd = measure_table(R, done, artist, y, nc, B, ("overall", "balanced"))
    var = pd.DataFrame([r for r in info["records"] if r["kind"] == "variance"]).groupby("setting").mean(
        numeric_only=True)
    rows = []
    for (s, r) in R:
        row = {"encoder": name, "kind": s.rstrip("0123456789") if s != "none" else "none",
               "r": int(s[len(s.rstrip("0123456789")):]) if s != "none" else 0, "readout": r}
        for m in ("overall", "balanced"):
            row[m] = pt[((s, r), m)]
            row[m + "_lo"], row[m + "_hi"] = ci(bd[((s, r), m)])
        for c in ("removed_total_pct", "removed_between_pct", "removed_within_pct"):
            row[c] = float(var.loc[s, c]) if s in var.index else 0.0
        rows.append(row)
    sel = [{"encoder": name, **{k: v for k, v in r.items() if k != "kind"}} for r in info["records"]
           if r["kind"] == "selection"]
    return rows, sel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("ARTEMIS_ROOT", "."))
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--parts", nargs="*", default=["R", "S", "W"])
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
    fold_rows = {fi: (sp[col].to_numpy() == "test") for fi, col in enumerate(folds, start=1)}
    out = root / "results" / "interpretability"
    ck = out / "rev_ckpt"
    print(f"{len(meta):,} paintings, {len(todo)} models, {len(folds)} folds, parts {' '.join(a.parts)}", flush=True)
    t_start = time.time()
    tb = TimeBudget(a.stop_after)
    stores = {}
    for name, tag in todo:
        F = None
        for part in a.parts:
            store = FoldStore(ck / f"interp22_{part}_{tag}{sfx}.npz", len(y), a.fresh)
            stores[(part, tag)] = (name, store)
            if all(store.done(c) for c in folds):
                print(f"  {name:22s} part {part}: from checkpoint", flush=True)
                continue
            if F is None:
                F = load_features(root, tag, files)
                if F is None:
                    print(f"  {name:22s} features not found, skipped", flush=True)
                    for p_ in a.parts:
                        stores.pop((p_, tag), None)
                    break
                print(f"  {name:22s} dim {F.shape[1]}", flush=True)
            t0 = time.time()
            if part == "R":
                part_R(F, artist, y, sp, folds, nc, torch, dev, topk, store, tb, t0)
            elif part == "S":
                part_S(F, artist, y, sp, folds, nc, torch, dev, store, tb, t0)
            else:
                part_W(F, artist, y, sp, folds, nc, torch, dev, topk, store, tb, t0)
        del F

    tb.before_summary()
    sheets = {k: [] for k in ("R_accuracy", "R_contrasts", "R_selection", "S_accuracy", "S_contrasts", "S_seeds",
                              "S_members", "W_sweep", "W_selection")}
    notes, save = [], {}
    for (part, tag), (name, store) in stores.items():
        if part == "R":
            acc, con, sel, A, note = summary_R(name, tag, store, out, sfx, artist, y, nc, a.boot)
            sheets["R_accuracy"] += acc
            sheets["R_contrasts"] += con
            sheets["R_selection"] += sel
            notes.append(f"{name}: {note}")
            save.update({f"R__{tag}__{k}": v for k, v in A.items()})
        elif part == "S":
            acc, con, seeds, ep = summary_S(name, store, artist, y, nc, a.boot, fold_rows)
            sheets["S_accuracy"] += acc
            sheets["S_contrasts"] += con
            sheets["S_seeds"] += seeds
            sheets["S_members"] += ep.to_dict("records")
            save.update({f"S__{tag}__{k}": v for k, v in store.arrays.items()})
        else:
            rows, sel = summary_W(name, store, artist, y, nc, a.boot)
            sheets["W_sweep"] += rows
            sheets["W_selection"] += sel
            save.update({f"W__{tag}__{k}": v for k, v in store.arrays.items()})
    for k in ("R_contrasts", "S_contrasts"):
        if sheets[k]:
            df = pd.DataFrame(sheets[k])
            by = ["contrast", "contrast_family", "measure"] + (["variant"] if "variant" in df else [])
            sheets[k] = holm_by(df, by)
    out.mkdir(parents=True, exist_ok=True)
    stem = "interp22_readouts" + sfx + ("" if set(a.parts) == {"R", "S", "W"} else "_" + "".join(a.parts))
    with excel_writer(out / f"{stem}.xlsx") as w:
        for k, v in sheets.items():
            df = v if isinstance(v, pd.DataFrame) else pd.DataFrame(v)
            if len(df):
                (df if "selection" in k else df.round(4)).to_excel(w, sheet_name=k, index=False)
        pd.Series({"bootstrap": a.boot, "bootstrap_unit": "artist (paired over settings and readouts)",
                   "readouts": "linear = ridge; knn10; logreg = multinomial logistic regression (L-BFGS, L2 grid "
                               "1e-6..1e-1 on validation artists); krr = RBF kernel ridge (Nystroem, 4096 landmarks, "
                               "gamma = c / median squared distance, c in 0.5, 1, 2, 4); mlp; linsgd = Lin-CE",
                   "part_S": f"{N_SEEDS} seeds x weight decays {', '.join(f'{w:g}' for w in WD_GRID)}; "
                             f"mlp_selected = weight decay chosen on the validation artists per fold, setting, seed",
                   "part_W": "kinds " + ", ".join(SWEEP_KINDS) + "; r = " + ", ".join(map(str, SWEEP_R)),
                   "interp16_reuse": " | ".join(notes) if notes else "-",
                   "holm": "over models within contrast x family x measure (x variant in part S)",
                   "folds": len(folds), "device": dev,
                   "minutes_this_run": round((time.time() - t_start) / 60, 1)}).to_frame("value").to_excel(
            w, sheet_name="settings")
    np.savez_compressed(out / f"{stem.replace('readouts', 'correct')}.npz", **save)
    print(f"\nWritten: {out / (stem + '.xlsx')}  ({(time.time() - t_start) / 60:.1f} min)")
    for n_ in notes:
        print("  " + n_)
    if len(sheets["R_contrasts"]):
        con = sheets["R_contrasts"]
        for cname in ("I2", "K1", "K2", "K3"):
            g = con[(con.contrast == cname) & (con.contrast_family == "D(wmpca_matched)") & (con.measure == "overall")]
            if len(g):
                print(f"  {cname} vs wmpca matched: {g.estimate.min():6.1f} to {g.estimate.max():6.1f}; "
                      f"Holm p < 0.05 in {int((g.p_holm < 0.05).sum())}/{len(g)}")


if __name__ == "__main__":
    main()
