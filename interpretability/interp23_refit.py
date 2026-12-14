"""Reviewer 3, comment 5: uncertainty that includes refitting the whole pipeline.

Author: Bahadır Elmas

The artist-disjoint cross-validation of the paper is repeated with five NEW fold assignments (seeds 101-105 of the
paper's procedure: StratifiedGroupKFold with artists as groups, 10 folds, 10% of the training artists for
validation; splits/splits_refit_L20.csv.gz, made by make_refit_folds.py). On every fold EVERYTHING is learned again
from its training paintings: the artist directions, PCA, movement-centred PCA, the shuffled-label directions,
movement LEACE, artist LEACE (artists with at least 50 training paintings) and its shuffled control, the number of
components for variance matching, the ridge strength, the logistic-regression penalty, the kernel width and strength
of the kernel ridge, and the MLP and Lin-CE networks (a new seed on every fold).

Settings  none, artist128, pca_matched, wmpca_matched, shuffled128, leace, aleace50, aleace50_shuf
Readouts  linear (ridge), 10-NN, logistic regression, RBF kernel ridge, MLP, Lin-CE

Summary (--summary, or automatically when everything is done): the paper's fold assignment (seed 42; per-painting
results of interp22 part R and interp21 part M) and the five new ones give 6 x 10 = 60 folds. For every contrast the
fold-level difference is tested with the Nadeau-Bengio corrected resampled t-test:
    t = mean / sqrt((1/60 + n_test/n_train) * s^2),  59 degrees of freedom
and Holm's correction is applied over the 10 models within contrast x family x measure (overall and balanced
accuracy). Families: D(c) = artist128 - c for c in pca_matched, wmpca_matched, shuffled128; L = leace - none;
E50 = aleace50 - aleace50_shuf. Contrasts: the components for every readout and the readout interactions
I1, I2, I4, I5, K1, K2, K3 (interp_r3_common.contrast_specs). The mean of every contrast in each of the six
assignments is also reported.

Output  results/interpretability/interp23_refit.xlsx   sheets nb_tests, by_assignment, fold_accuracy, selection,
        settings;  checkpoints results/interpretability/rev_ckpt/interp23_<seed>_<model>.npz
Usage   python interpretability/interp23_refit.py --gpu --assign 101      (one chain per assignment)
        python interpretability/interp23_refit.py --summary              (after all chains and interp21/22)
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
                              artist_leace, run_fold, seed_of, FoldStore, TimeBudget, torch_or_exit, pick_device,
                              contrast_specs, nb_test, holm_by, excel_writer, READOUTS_ALL)

SPEC = [("none", "none", 0), ("artist128", "artist", 128), ("pca_matched", "pca", "match"),
        ("wmpca_matched", "wmpca", "match"), ("shuffled128", "shuffle", 128), ("leace", "leace", 0)]
SETTINGS = [s[0] for s in SPEC] + ["aleace50", "aleace50_shuf"]
ASSIGN = (101, 102, 103, 104, 105)
FAMILIES = [(f"D({c})", {"plus": "artist128", "minus": c}) for c in ("pca_matched", "wmpca_matched", "shuffled128")] + \
           [("L", {"plus": "leace", "minus": "none"}), ("E50", {"plus": "aleace50", "minus": "aleace50_shuf"})]


def load_refit(root, files):
    p = root / "splits" / "splits_refit_L20.csv.gz"
    if not p.exists():
        sys.exit(f"{p} not found (made by make_refit_folds.py).")
    sp = pd.read_csv(p).set_index("filename").reindex(files)
    if sp.iloc[:, -1].isna().any():
        sys.exit("splits_refit_L20.csv.gz does not match image_list.csv.gz.")
    return sp


def run_assignment(F, artist, y, sp, seed, folds, nc, torch, dev, topk, store, tb, t0):
    for fi, col in enumerate(folds, start=1):
        key = f"s{seed}_{col}"
        if store.done(key):
            continue
        tb.before()
        v = sp[key].to_numpy()
        tr, va, te = (np.where(v == s)[0] for s in ("train", "val", "test"))
        rem = Removals(F, tr, artist, y, seed=seed_of(23, seed, fi))
        funcs, rs, _ = build_settings(rem, SPEC)
        for shuf in (False, True):
            f, _ = artist_leace(F, tr, artist, y, 50, shuf, seed_of(23, seed, fi, 50))
            funcs["aleace50" + ("_shuf" if shuf else "")] = f
        preds, sel = run_fold(F, y, tr, va, te, funcs, READOUTS_ALL, nc, torch, dev, topk,
                              {"krr": seed_of(23, seed, fi, 1), "mlp": seed_of(23, seed, fi, 2),
                               "linsgd": seed_of(23, seed, fi, 3)})
        for (s, r), p in preds.items():
            store.put(f"{s}__{r}", te, (p == y[te]).astype(np.float32))
        store.finish_fold(key, [{"kind": "selection", "assignment": seed, "fold": fi, "r": rs.get(x["setting"]), **x}
                                for x in sel])
        tb.after()
        line = "  ".join(f"{s} " + "/".join(f"{100 * np.mean(preds[(s, r)] == y[te]):.0f}"
                                            for r in ("linear", "knn10", "mlp")) for s in SETTINGS)
        print(f"    seed {seed} fold {fi:2d}: lin/10NN/MLP  {line}  ({time.time() - t0:.0f} s)", flush=True)


def fold_accuracy(arrays, roles, y, keys):
    """Per-fold overall and balanced accuracy for every (setting, readout) key; roles: list of role vectors."""
    rows = []
    for k, v in enumerate(roles, start=1):
        te = v == "test"
        n_tr = int(np.isin(v, ["train", "val"]).sum())
        for key in keys:
            a = arrays[key][te]
            if np.isnan(a).any():
                return None
            yt = y[te]
            rows.append({"fold": k, "setting": key[0], "readout": key[1], "n_test": int(te.sum()), "n_train": n_tr,
                         "overall": 100 * a.mean(),
                         "balanced": 100 * np.mean([a[yt == c].mean() for c in np.unique(yt)])})
    return pd.DataFrame(rows)


def summary(root, out, files, artist, y, todo, sfx):
    sp0 = load_splits(root, files)
    spR = load_refit(root, files)
    keys = [(s, r) for s in SETTINGS for r in READOUTS_ALL]
    ck = out / "rev_ckpt"

    def first(*names):
        for n_ in names:
            if (out / n_).exists():
                return np.load(out / n_)
        return None
    z22 = None
    for cand in sorted(out.glob(f"interp22_correct{sfx}*.npz")):        # the file that holds part R
        z = np.load(cand)
        if any(k.startswith("R__") for k in z.files) and (sfx or "_pilot" not in cand.name):
            z22 = z
            break
    z21 = first(f"interp21_correct{sfx}.npz")
    fa_all, nb_rows, note = [], [], []
    for name, tag in todo:
        per = []
        # the paper's assignment (seed 42)
        if z22 is not None and z21 is not None:
            arr = {}
            for s, r in keys:
                k22, k21 = f"R__{tag}__{s}__{r}", f"M__{tag}__{s}__{r}"
                if k22 in z22.files:
                    arr[(s, r)] = z22[k22]
                elif k21 in z21.files:
                    arr[(s, r)] = z21[k21]
            if len(arr) == len(keys):
                fa = fold_accuracy(arr, [sp0[f"kfold_{i:02d}"].to_numpy() for i in range(1, 11)], y, keys)
                if fa is not None:
                    per.append((42, fa))
        for seed in ASSIGN:
            got = FoldStore(ck / f"interp23_{seed}_{tag}{sfx}.npz", len(y))
            if not got.arrays:
                continue
            roles = [spR[f"s{seed}_kfold_{i:02d}"].to_numpy() for i in range(1, 11)]
            if not all(f"{s}__{r}" in got.arrays for s, r in keys):
                continue
            fa = fold_accuracy({k: got.arrays[f"{k[0]}__{k[1]}"] for k in keys}, roles, y, keys)
            if fa is not None:
                per.append((seed, fa))
        if not per:
            continue
        note.append(f"{name}: assignments {', '.join(str(s) for s, _ in per)}")
        fa = pd.concat([f.assign(assignment=s) for s, f in per])
        fa["encoder"] = name
        fa_all.append(fa)
        rho = float((fa.drop_duplicates(["assignment", "fold"]).eval("n_test / n_train")).mean())
        J = fa.drop_duplicates(["assignment", "fold"]).shape[0]
        for m in ("overall", "balanced"):
            P = fa.pivot_table(index=["assignment", "fold"], columns=["setting", "readout"], values=m)
            for cname, formula, coef, kind, fam in contrast_specs(READOUTS_ALL, FAMILIES):
                d = sum(c * P[k] for k, c in coef.items())
                est, lo, hi, p = nb_test(d.to_numpy(), rho)
                by_a = d.groupby(level=0).mean()
                nb_rows.append({"encoder": name, "contrast_family": fam, "contrast": cname, "formula": formula,
                                "kind": kind, "measure": m, "estimate": est, "lo": lo, "hi": hi, "p": p,
                                "folds": J, "rho": rho, "assignment_min": by_a.min(), "assignment_max": by_a.max(),
                                **{f"mean_seed{int(s)}": float(v) for s, v in by_a.items()}})
    nb = holm_by(pd.DataFrame(nb_rows), ["contrast", "contrast_family", "measure"]) if nb_rows else pd.DataFrame()
    return nb, (pd.concat(fa_all) if fa_all else pd.DataFrame()), note


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("ARTEMIS_ROOT", "."))
    ap.add_argument("--assign", nargs="*", type=int, default=list(ASSIGN))
    ap.add_argument("--summary", action="store_true", help="only build the summary from the saved results")
    ap.add_argument("--encoders", nargs="*")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--stop-after", type=float, default=0, help="minutes; for job chains (exit code 3)")
    ap.add_argument("--pilot", action="store_true")
    a = ap.parse_args()
    root = Path(a.root).resolve()
    meta, files, artist, movs, y = load_meta(root)
    nc = len(movs)
    folds = [f"kfold_{i:02d}" for i in range(1, 11)]
    todo = [e for e in ENCODERS if not a.encoders or e[1] in a.encoders]
    sfx = "_pilot" if a.pilot else ""
    if a.pilot and not a.encoders:
        todo = [e for e in ENCODERS if e[1] in ("dinov2_vitl14", "siglip2_so400m")]
    out = root / "results" / "interpretability"
    ck = out / "rev_ckpt"
    t_start = time.time()
    if not a.summary:
        torch = torch_or_exit(a.threads)
        dev = pick_device(torch, a.gpu)
        topk = TopK(a.gpu)
        spR = load_refit(root, files)
        tb = TimeBudget(a.stop_after)
        print(f"{len(meta):,} paintings, {len(todo)} models, assignments {a.assign}", flush=True)
        for seed in a.assign:
            for name, tag in todo:
                store = FoldStore(ck / f"interp23_{seed}_{tag}{sfx}.npz", len(y), a.fresh)
                if all(store.done(f"s{seed}_{c}") for c in folds):
                    print(f"  seed {seed} {name:22s}: from checkpoint", flush=True)
                    continue
                F = load_features(root, tag, files)
                if F is None:
                    print(f"  {name:22s} features not found, skipped", flush=True)
                    continue
                print(f"  seed {seed} {name:22s} dim {F.shape[1]}", flush=True)
                run_assignment(F, artist, y, spR, seed, folds, nc, torch, dev, topk, store, tb, time.time())
                del F
        if set(a.assign) != set(ASSIGN):
            print("Done. The summary over all assignments is built separately with --summary.")
            return
        tb.before_summary()
    nb, fa, note = summary(root, out, files, artist, y, todo, sfx)
    if not len(nb):
        print("Nothing to summarise yet.")
        return
    out.mkdir(parents=True, exist_ok=True)
    stem = "interp23_refit" + sfx
    with excel_writer(out / f"{stem}.xlsx") as w:
        nb.round(4).to_excel(w, sheet_name="nb_tests", index=False)
        fa.round(3).to_excel(w, sheet_name="fold_accuracy", index=False)
        sel = []
        for seed in ASSIGN:
            for name, tag in todo:
                st = FoldStore(ck / f"interp23_{seed}_{tag}{sfx}.npz", len(y))
                sel += [{"encoder": name, **{k: v for k, v in r.items() if k != "kind"}} for r in st.info["records"]]
        pd.DataFrame(sel).to_excel(w, sheet_name="selection", index=False)
        pd.Series({"test": "Nadeau-Bengio corrected resampled t-test over all folds of all assignments: "
                           "t = mean / sqrt((1/J + n_test/n_train) s^2), J - 1 degrees of freedom",
                   "assignments": " | ".join(note), "new_assignments": "seeds 101-105 (make_refit_folds.py)",
                   "holm": "over models within contrast x family x measure", "families": ", ".join(f for f, _ in FAMILIES),
                   "minutes_this_run": round((time.time() - t_start) / 60, 1)}).to_frame("value").to_excel(
            w, sheet_name="settings")
    print(f"\nWritten: {out / (stem + '.xlsx')}")
    for n_ in note:
        print("  " + n_)
    for fam in ("D(wmpca_matched)", "E50"):
        for cname in ("X_linear", "X_knn10", "X_mlp", "I2"):
            g = nb[(nb.contrast == cname) & (nb.contrast_family == fam) & (nb.measure == "overall")]
            if len(g):
                print(f"  {fam:17s} {cname:8s}: {g.estimate.min():6.1f} to {g.estimate.max():6.1f}; "
                      f"Holm p < 0.05 in {int((g.p_holm < 0.05).sum())}/{len(g)}")


if __name__ == "__main__":
    main()
