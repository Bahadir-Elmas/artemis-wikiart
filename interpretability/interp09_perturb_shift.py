"""Interpretability study, step 3 follow-up (CPU): is movement information REMOVED by a perturbation, or only MOVED?

interp07 builds every readout from clean training paintings and applies it to perturbed test paintings
("transfer"). A drop in accuracy then has two possible causes: the information is gone, or it is still in the
representation but shifted to a place the clean readout does not look. This script separates the two:

  transfer   readout built from CLEAN training paintings, applied to perturbed test paintings (= interp07)
  centered   the same clean readout, after removing the AVERAGE shift that the perturbation causes
             (estimated on the training paintings of the fold): x' = unit(x_perturbed - mean shift)
  matched    readout rebuilt from PERTURBED training paintings of the same condition (ridge strength chosen on the
             perturbed validation artists; 10-NN against perturbed training paintings)

  matched close to none     -> information still present, only shifted (the clean readout could not find it)
  matched far below none    -> information really removed by the perturbation
  centered close to matched -> the shift is mostly one common translation shared by all paintings

Also reported, per model and condition (descriptive): the share of the perturbation shift that is common to all
paintings, |mean(d)|^2 / mean(|d|^2), with d = x_perturbed - x_clean (unit-normalised features).

Readouts: ridge linear classifier and 10-NN (same as steps 2-3). 95% CIs: artist-level cluster bootstrap
(B = 10,000, paired over readouts, conditions and models). Needs the FULL perturbed files of interp06.

Output  results/interpretability/interp09_perturb_shift.xlsx
        (sheets accuracy, recovery, balanced_accuracy, shared_shift, settings)

Usage (Anaconda Prompt, base environment, ARTEMIS folder; do not run while interp06 is running):
    python interpretability/interp09_perturb_shift.py                       # every model with a full perturbed file
    python interpretability/interp09_perturb_shift.py --encoders clip_vitl14 dinov2_vitl14
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from interp01_neighbours import ENCODERS, load_features, knn_vote  # noqa: E402
from interp03_probe import TopK, boot_weights, boot_mean, ci, p_two_sided, Ridge, LAM_GRID, unit  # noqa: E402
from interp07_perturb_analysis import load_perturbed, macro_boot  # noqa: E402

READS = [("lin", "transfer"), ("knn", "transfer"), ("lin", "centered"), ("knn", "centered"),
         ("lin", "matched"), ("knn", "matched")]


def ridge_fit_select(Xtr, ytr, Xva, yva, n_cls):
    Y = np.eye(n_cls, dtype=np.float32)[ytr]
    r = Ridge(Xtr, Y)
    grid = r.s.mean() * LAM_GRID
    acc = [(r.scores(Xva, g).argmax(1) == yva).mean() for g in grid]
    return r, grid[int(np.argmax(acc))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("ARTEMIS_ROOT", "."))
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--encoders", nargs="*")
    ap.add_argument("--gpu", action="store_true")
    a = ap.parse_args()
    root = Path(a.root).resolve()
    topk = TopK(a.gpu)

    meta = pd.read_csv(root / "data" / "metadata" / "image_list.csv.gz")
    files = meta["filename"].astype(str).to_numpy()
    artist = pd.factorize(meta["artist"])[0]
    movs = sorted(meta["movement"].unique())
    nc = len(movs)
    y = meta["movement"].map({m: i for i, m in enumerate(movs)}).to_numpy()
    sp = pd.read_csv(root / "splits" / "splits_artist_disjoint_L20.csv.gz").set_index("filename").reindex(files)
    folds = [f"kfold_{i:02d}" for i in range(1, 11)]
    pos_of = pd.Series(np.arange(len(files)), index=files)

    models, shift_rows, conds_all = [], [], None
    for name, tag in ENCODERS:
        if a.encoders and tag not in a.encoders:
            continue
        P = load_perturbed(root, tag, 0)
        if P is None:
            continue
        t0 = time.time()
        Xp, ind, info = P
        conds = info["conditions"]
        conds_all = conds_all or conds
        gpos = pos_of.reindex(ind["filename"].astype(str).to_numpy()).to_numpy()
        ok = ind["load_ok"].to_numpy() if "load_ok" in ind.columns else np.ones(len(ind), bool)
        if np.isnan(gpos).any() or ok.sum() < 0.99 * len(files):
            print(f"  {name:22s} perturbed file incomplete, skipped", flush=True)
            continue
        F = load_features(root, tag, files)
        if F is None:
            continue
        # perturbed features in image_list order (rows that failed to load stay NaN and are excluded)
        rowof = np.full(len(files), -1)
        rowof[gpos[ok].astype(int)] = np.where(ok)[0]
        have = rowof >= 0
        Xc = {}
        for ci_, c in enumerate(conds):
            M = np.full((len(files), F.shape[1]), np.nan, np.float32)
            M[have] = unit(np.asarray(Xp[rowof[have], ci_], np.float32))
            Xc[c] = M
        print(f"  {name:22s} dim {F.shape[1]}, paintings {int(have.sum()):,}", flush=True)
        res = {c: {f"{r}_{m}": np.full(len(files), np.nan) for r, m in READS} for c in conds}
        for c in conds[1:]:
            d = Xc[c][have] - Xc["none"][have]
            shift_rows.append({"encoder": name, "condition": c,
                               "shared_shift_share": float((d.mean(0) ** 2).sum() / (d ** 2).sum(1).mean()),
                               "mean_shift_length": float(np.sqrt((d ** 2).sum(1)).mean())})
        for fi, col in enumerate(folds, start=1):
            v = sp[col].to_numpy()
            tr, va, te = (np.where((v == s) & have)[0] for s in ("train", "val", "test"))
            r0, lam0 = ridge_fit_select(F[tr], y[tr], F[va], y[va], nc)
            for c in conds:
                Q = Xc[c][te]
                # transfer
                res[c]["lin_transfer"][te] = r0.scores(Q, lam0).argmax(1) == y[te]
                res[c]["knn_transfer"][te] = knn_vote(tr[topk(Q, F[tr], 10)], y, nc) == y[te]
                if c == "none":
                    for r_, m in READS[2:]:
                        res[c][f"{r_}_{m}"][te] = res[c][f"{r_}_transfer"][te]
                    continue
                # centered: remove the mean shift estimated on the training paintings
                delta = (Xc[c][tr] - Xc["none"][tr]).mean(0)
                Qc = unit(Q - delta)
                res[c]["lin_centered"][te] = r0.scores(Qc, lam0).argmax(1) == y[te]
                res[c]["knn_centered"][te] = knn_vote(tr[topk(Qc, F[tr], 10)], y, nc) == y[te]
                # matched: readouts rebuilt from perturbed training paintings
                r1, lam1 = ridge_fit_select(Xc[c][tr], y[tr], Xc[c][va], y[va], nc)
                res[c]["lin_matched"][te] = r1.scores(Q, lam1).argmax(1) == y[te]
                res[c]["knn_matched"][te] = knn_vote(tr[topk(Q, Xc[c][tr], 10)], y, nc) == y[te]
            print(f"    fold {fi:2d}: {len(te):,} test paintings ({time.time() - t0:.0f} s)", flush=True)
        models.append((name, res, have & ~np.isnan(res[conds[0]]["lin_transfer"])))
        line = "  ".join(f"{c} " + "/".join(f"{100 * np.nanmean(res[c][f'lin_{m}']):4.1f}"
                                            for m in ("transfer", "centered", "matched")) for c in conds[1:])
        print(f"    linear transfer/centered/matched: {line}", flush=True)
        line = "  ".join(f"{c} " + "/".join(f"{100 * np.nanmean(res[c][f'knn_{m}']):4.1f}"
                                            for m in ("transfer", "centered", "matched")) for c in conds[1:])
        print(f"    10-NN  transfer/centered/matched: {line}", flush=True)
        del F, Xc

    if not models:
        sys.exit("No full perturbed files found (run interp06 first).")

    common = np.logical_and.reduce([m[2] for m in models])
    W, gi = boot_weights(artist[common], a.boot)
    yc = y[common]
    acc_rows, rec_rows, bal_rows = [], [], []
    for name, res, _ in models:
        base = {r_: boot_mean(res["none"][f"{r_}_transfer"][common], W, gi) for r_ in ("lin", "knn")}
        bbase = {r_: macro_boot(res["none"][f"{r_}_transfer"][common], yc, W, gi, nc) for r_ in ("lin", "knn")}
        for c in conds_all:
            for r_, m in READS:
                if c == "none" and m != "transfer":
                    continue
                vv = res[c][f"{r_}_{m}"][common]
                dist = boot_mean(vv, W, gi)
                lo, hi = ci(dist)
                row = {"encoder": name, "condition": c, "readout": "linear" if r_ == "lin" else "10-NN",
                       "mode": m, "acc": 100 * vv.mean(), "lo": lo, "hi": hi}
                pt, bd = macro_boot(vv, yc, W, gi, nc)
                blo, bhi = ci(bd)
                brow = {"encoder": name, "condition": c, "readout": row["readout"], "mode": m,
                        "balanced_acc": pt, "lo": blo, "hi": bhi}
                if c != "none":
                    dd = dist - base[r_]
                    row["change_vs_none"] = row["acc"] - 100 * res["none"][f"{r_}_transfer"][common].mean()
                    row["change_lo"], row["change_hi"] = ci(dd)
                    bdd = bd - bbase[r_][1]
                    brow["change_vs_none"] = pt - bbase[r_][0]
                    brow["change_lo"], brow["change_hi"] = ci(bdd)
                acc_rows.append(row)
                bal_rows.append(brow)
            if c == "none":
                continue
            for r_ in ("lin", "knn"):
                t = boot_mean(res[c][f"{r_}_transfer"][common], W, gi)
                for m in ("centered", "matched"):
                    dd = boot_mean(res[c][f"{r_}_{m}"][common], W, gi) - t
                    lo, hi = ci(dd)
                    loss = 100 * (res["none"][f"{r_}_transfer"][common].mean()
                                  - res[c][f"{r_}_transfer"][common].mean())   # loss of the transfer readout
                    rec_rows.append({"encoder": name, "condition": c,
                                     "readout": "linear" if r_ == "lin" else "10-NN", "mode": m,
                                     "gain_over_transfer": 100 * (res[c][f"{r_}_{m}"][common].mean()
                                                                  - res[c][f"{r_}_transfer"][common].mean()),
                                     "ci_lo": lo, "ci_hi": hi, "p": p_two_sided(dd, a.boot),
                                     "transfer_loss": loss,
                                     "share_of_loss_recovered": (100 * (res[c][f"{r_}_{m}"][common].mean()
                                                                        - res[c][f"{r_}_transfer"][common].mean())
                                                                 / loss) if loss > 1 else np.nan})
    out = root / "results" / "interpretability"
    out.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(out / "interp09_perturb_shift.xlsx") as w:
        pd.DataFrame(acc_rows).round(3).to_excel(w, sheet_name="accuracy", index=False)
        pd.DataFrame(rec_rows).round(4).to_excel(w, sheet_name="recovery", index=False)
        pd.DataFrame(bal_rows).round(3).to_excel(w, sheet_name="balanced_accuracy", index=False)
        pd.DataFrame(shift_rows).round(4).to_excel(w, sheet_name="shared_shift", index=False)
        pd.Series({"models": ", ".join(m[0] for m in models), "paintings_used": int(common.sum()),
                   "bootstrap": a.boot, "bootstrap_unit": "artist (paired)", "seed": 42,
                   "transfer": "readout from clean training paintings applied to perturbed test paintings",
                   "centered": "same, after subtracting the mean shift estimated on the fold's training paintings",
                   "matched": "readout rebuilt from perturbed training paintings of the same condition",
                   "shared_shift_share": "|mean(d)|^2 / mean(|d|^2), d = perturbed - clean (unit features)",
                   "nn_device": "GPU" if topk.torch is not None else "CPU"}).to_frame("value").to_excel(
            w, sheet_name="settings")
    print(f"written: {out / 'interp09_perturb_shift.xlsx'}  ({int(common.sum()):,} paintings, {len(models)} models)")


if __name__ == "__main__":
    main()
