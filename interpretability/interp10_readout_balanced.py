"""Interpretability study, step 3 follow-up (CPU): do the two readouts differ significantly after a perturbation?

interp09 showed, in BALANCED accuracy and without confidence intervals, that after the readouts are rebuilt on
perturbed training paintings ("matched") 10-NN loses more than the linear readout under strong blur and 16x16
shuffling. This script gives that comparison its confidence intervals and Holm-corrected p values, and also runs
the extraction check of the paper (Section 3.6) on ALL paintings of every model.

For every model and perturbation condition:
  modes      transfer (readouts built from clean training paintings, = interp07)
             matched  (readouts rebuilt from perturbed training paintings, = interp09)
  contrast   [10-NN change vs none] minus [linear change vs none], in overall and in balanced accuracy
             (negative = 10-NN loses more). Artist-level paired cluster bootstrap (B = 10,000), the same
             resampled artists for both readouts, both conditions and every model. Holm correction over the
             9 models x 7 conditions within each mode and measure.
  check      cosine between the re-extracted unperturbed features ('none') and the stored features, every
             painting (interp06 only checked the first 500).

Output  results/interpretability/interp10_readout_balanced.xlsx (sheets contrast, extraction_check, settings)
        results/interpretability/interp10_correct.npz (per-painting correctness, for later use)

Usage (Anaconda Prompt, base environment, ARTEMIS folder):
    python interpretability/interp10_readout_balanced.py
    python interpretability/interp10_readout_balanced.py --encoders dinov2_vitl14      # one model, for a quick test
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
from interp02_tests import holm  # noqa: E402
from interp03_probe import TopK, boot_weights, boot_mean, ci, p_two_sided, unit  # noqa: E402
from interp07_perturb_analysis import load_perturbed, macro_boot  # noqa: E402
from interp09_perturb_shift import ridge_fit_select  # noqa: E402

MODES = ("transfer", "matched")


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

    models, check_rows, conds_all, t_start = [], [], None, time.time()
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
        rowof = np.full(len(files), -1)
        rowof[gpos[ok].astype(int)] = np.where(ok)[0]
        have = rowof >= 0
        Xc = {}
        for ci_, c in enumerate(conds):
            M = np.full((len(files), F.shape[1]), np.nan, np.float32)
            M[have] = unit(np.asarray(Xp[rowof[have], ci_], np.float32))
            Xc[c] = M
        # extraction check on every painting: re-extracted 'none' vs stored features (both unit length)
        cos = (Xc["none"][have] * F[have]).sum(1)
        check_rows.append({"encoder": name, "paintings": int(have.sum()), "cos_min": float(cos.min()),
                           "cos_p0_1": float(np.percentile(cos, 0.1)), "cos_mean": float(cos.mean()),
                           "n_below_0_9995": int((cos < 0.9995).sum()), "n_below_0_99": int((cos < 0.99).sum())})
        print(f"  {name:22s} paintings {int(have.sum()):,}; check 'none' vs stored: cosine min {cos.min():.5f}, "
              f"below 0.9995: {int((cos < 0.9995).sum())}", flush=True)
        res = {c: {f"{r}_{m}": np.full(len(files), np.nan) for r in ("lin", "knn") for m in MODES} for c in conds}
        for fi, col in enumerate(folds, start=1):
            v = sp[col].to_numpy()
            tr, va, te = (np.where((v == s) & have)[0] for s in ("train", "val", "test"))
            r0, lam0 = ridge_fit_select(F[tr], y[tr], F[va], y[va], nc)
            for c in conds:
                Q = Xc[c][te]
                res[c]["lin_transfer"][te] = r0.scores(Q, lam0).argmax(1) == y[te]
                res[c]["knn_transfer"][te] = knn_vote(tr[topk(Q, F[tr], 10)], y, nc) == y[te]
                if c == "none":
                    res[c]["lin_matched"][te] = res[c]["lin_transfer"][te]
                    res[c]["knn_matched"][te] = res[c]["knn_transfer"][te]
                    continue
                r1, lam1 = ridge_fit_select(Xc[c][tr], y[tr], Xc[c][va], y[va], nc)
                res[c]["lin_matched"][te] = r1.scores(Q, lam1).argmax(1) == y[te]
                res[c]["knn_matched"][te] = knn_vote(tr[topk(Q, Xc[c][tr], 10)], y, nc) == y[te]
            print(f"    fold {fi:2d}: {len(te):,} test paintings ({time.time() - t0:.0f} s)", flush=True)
        models.append((name, tag, res, have & ~np.isnan(res[conds[0]]["lin_transfer"])))
        del F, Xc

    if not models:
        sys.exit("No full perturbed files found (run interp06 first).")

    common = np.logical_and.reduce([m[3] for m in models])
    W, gi = boot_weights(artist[common], a.boot)
    yc = y[common]
    rows = []
    for name, tag, res, _ in models:
        base = {}
        for r_ in ("lin", "knn"):
            v0 = res["none"][f"{r_}_transfer"][common]
            base[(r_, "overall")] = (100 * v0.mean(), boot_mean(v0, W, gi))
            base[(r_, "balanced")] = macro_boot(v0, yc, W, gi, nc)
        for c in conds_all[1:]:
            for m in MODES:
                ch = {}
                for r_ in ("lin", "knn"):
                    v = res[c][f"{r_}_{m}"][common]
                    pt_o, d_o = 100 * v.mean(), boot_mean(v, W, gi)
                    pt_b, d_b = macro_boot(v, yc, W, gi, nc)
                    ch[(r_, "overall")] = (pt_o - base[(r_, "overall")][0], d_o - base[(r_, "overall")][1])
                    ch[(r_, "balanced")] = (pt_b - base[(r_, "balanced")][0], d_b - base[(r_, "balanced")][1])
                for meas in ("overall", "balanced"):
                    dk, dl = ch[("knn", meas)], ch[("lin", meas)]
                    diff = dk[1] - dl[1]
                    lo, hi = ci(diff)
                    rows.append({"encoder": name, "condition": c, "mode": m, "measure": meas,
                                 "knn10_change": dk[0], "linear_change": dl[0],
                                 "knn_minus_linear": dk[0] - dl[0], "lo": lo, "hi": hi,
                                 "p": p_two_sided(diff, a.boot)})
    out_df = pd.DataFrame(rows)
    out_df["p_holm"] = np.nan
    for (m, meas), g in out_df.groupby(["mode", "measure"]):
        out_df.loc[g.index, "p_holm"] = holm(g["p"].to_numpy())
    out_df["knn_loses_more_sig"] = (out_df["hi"] < 0) & (out_df["p_holm"] < 0.05)
    out_df["linear_loses_more_sig"] = (out_df["lo"] > 0) & (out_df["p_holm"] < 0.05)

    out = root / "results" / "interpretability"
    out.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(out / "interp10_readout_balanced.xlsx") as w:
        out_df.round(4).to_excel(w, sheet_name="contrast", index=False)
        pd.DataFrame(check_rows).round(6).to_excel(w, sheet_name="extraction_check", index=False)
        pd.Series({"bootstrap": a.boot, "paintings_common": int(common.sum()),
                   "artists_common": int(len(np.unique(artist[common]))),
                   "holm_family": "9 models x 7 conditions, separately per mode and measure",
                   "sign": "knn_minus_linear < 0: 10-NN loses more than the linear readout",
                   "nn_device": "GPU" if topk.torch is not None else "CPU",
                   "minutes": round((time.time() - t_start) / 60, 1)}).to_frame("value").to_excel(
            w, sheet_name="settings")
    np.savez_compressed(out / "interp10_correct.npz",
                        **{f"{tag}__{c}__{k}": v[k].astype(np.float32)
                           for _, tag, res, _ in models for c, v in res.items() for k in v})
    print(f"\nWritten: {out / 'interp10_readout_balanced.xlsx'}  ({(time.time() - t_start) / 60:.1f} min)")
    s = out_df[(out_df["mode"] == "matched") & (out_df["measure"] == "balanced")]
    for c in conds_all[1:]:
        q = s[s["condition"] == c]
        print(f"  matched, balanced, {c:10s}: 10-NN loses significantly more in {int(q.knn_loses_more_sig.sum())}"
              f"/{len(q)} models, linear in {int(q.linear_loses_more_sig.sum())}/{len(q)}")


if __name__ == "__main__":
    main()
