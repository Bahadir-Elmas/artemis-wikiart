"""Interpretability study, step 3 analysis: how much movement (and artist) information survives controlled perturbations?
CPU is enough (the base environment); --gpu only speeds up the nearest-neighbour search.

Input   the stored clean features (as in steps 1-2) and the perturbed features of interp06_perturb_extract.py:
          cache/embeddings/gpu/perturb/wikiart_<model>_perturb.npy (+ _index.parquet, _info.json)
          with --pilot N: the files ..._perturb_pilotN.*
Design  On the paper's 10 artist-disjoint folds. Every readout is built from CLEAN training paintings of the fold
        (the stored features) and applied to the PERTURBED test paintings, so the question is: does a model's own
        notion of a movement, learned from intact paintings, still recognise the painting when colour, fine texture
        or global composition is destroyed?
          10-NN (and 5-, 20-NN)  vote of the nearest clean training paintings
          linear                 ridge movement classifier on the clean training paintings, strength chosen on the
                                 fold's validation artists (same as step 2)
          same-artist share      among the 10 nearest CLEAN test paintings of the fold (the painting itself
                                 excluded), the share by the same artist: does artist identity survive?
          cosine                 cosine between the perturbed and the unperturbed feature of the same painting
        The 'none' condition is taken from the perturbed file (it reproduces the stored features), so every
        comparison is paired painting by painting.
Stats   Artist-level cluster bootstrap (B = 10,000; the same resampled artists for all conditions and readouts):
        95% CIs; change versus 'none' with paired p-values; Holm within each measure over models x conditions;
        balanced accuracy (mean over movements) with the same bootstrap; per-movement changes averaged over models
        painting by painting; readout contrast = (change of linear) - (change of 10-NN).
        In pilot mode only the pilot paintings are test paintings (they are spread over the 10 folds); the numbers
        are too noisy to interpret and serve only as a check that the script runs.

Output  results/interpretability/interp07_perturb.xlsx (sheets summary, change_vs_none, balanced_accuracy, readout_contrast,
        per_movement, settings), interp07_perturb.png, interp07_perturb_correct.npz (per-painting results)
        (file names end in _pilot when --pilot is given)

Usage (Anaconda Prompt, ARTEMIS folder):
    python interpretability/interp07_perturb_analysis.py --pilot 300        # the pilot files, ~1-2 min
    python interpretability/interp07_perturb_analysis.py                    # every model with a full perturbed file
    python interpretability/interp07_perturb_analysis.py --gpu              # same, nearest neighbours on the GPU
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from interp01_neighbours import ENCODERS, load_features, knn_vote  # noqa: E402
from interp02_tests import holm  # noqa: E402
from interp03_probe import TopK, boot_weights, boot_mean, ci, p_two_sided, ridge_select_predict, unit  # noqa: E402

KS = (5, 10, 20)
MEASURES = [("knn5", "5-NN movement acc. (%)"), ("knn10", "10-NN movement acc. (%)"),
            ("knn20", "20-NN movement acc. (%)"), ("linear", "linear movement acc. (%)"),
            ("same_artist", "same-artist share (%)"), ("cosine", "cosine to unperturbed (x100)")]
GROUP = {"ResNet50": "ImageNet", "ConvNeXt-L IN-22k": "ImageNet", "DINOv2 ViT-L/14": "Self-supervised",
         "DINOv3 ViT-L/16": "Self-supervised"}


def load_perturbed(root, tag, pilot):
    d = root / "cache" / "embeddings" / "gpu" / "perturb"
    stem = f"wikiart_{tag}_perturb" + (f"_pilot{pilot}" if pilot else "")
    X, idx, info = d / f"{stem}.npy", d / f"{stem}_index.parquet", d / f"{stem}_info.json"
    if not (X.exists() and idx.exists() and info.exists()):
        return None
    ind = pd.read_parquet(idx)
    return np.load(X, mmap_mode="r"), ind, json.load(open(info, encoding="utf-8"))


def macro_boot(v, y, W, gi, n_cls):
    """Balanced accuracy (mean over the movements present) and its bootstrap distribution, both in percent.
    W: B x artists weights, gi: artist index of every painting."""
    cell = gi.astype(np.int64) * n_cls + y
    cu, ci_ = np.unique(cell, return_inverse=True)
    s = np.bincount(ci_, weights=v)
    n = np.bincount(ci_).astype(float)
    ca, cm = cu // n_cls, cu % n_cls
    Wc = W[:, ca]                                            # B x cells
    pres = np.unique(cm)
    M = np.zeros((len(cu), len(pres)))
    M[np.arange(len(cu)), np.searchsorted(pres, cm)] = 1
    num, den = (Wc * s) @ M, (Wc * n) @ M
    with np.errstate(invalid="ignore", divide="ignore"):
        rec = num / den
    point = 100 * np.mean([v[y == c].mean() for c in pres])
    return point, 100 * np.nanmean(rec, axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("ARTEMIS_ROOT", "."))
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--pilot", type=int, default=0, help="use the pilot files of this size (e.g. 300)")
    ap.add_argument("--encoders", nargs="*")
    ap.add_argument("--gpu", action="store_true")
    a = ap.parse_args()
    root = Path(a.root).resolve()
    topk = TopK(a.gpu)
    if a.pilot:
        a.boot = min(a.boot, 1000)

    meta = pd.read_csv(root / "data" / "metadata" / "image_list.csv.gz")
    files = meta["filename"].astype(str).to_numpy()
    artist = pd.factorize(meta["artist"])[0]
    movs = sorted(meta["movement"].unique())
    y = meta["movement"].map({m: i for i, m in enumerate(movs)}).to_numpy()
    sp = pd.read_csv(root / "splits" / "splits_artist_disjoint_L20.csv.gz").set_index("filename").reindex(files)
    if sp["kfold_01"].isna().any():
        sys.exit("The split file does not match image_list.csv.gz.")
    folds = [f"kfold_{i:02d}" for i in range(1, 11)]
    pos_of = pd.Series(np.arange(len(files)), index=files)

    rows, saved, conds_all, painted = [], {}, None, {}
    for name, tag in ENCODERS:
        if a.encoders and tag not in a.encoders:
            continue
        P = load_perturbed(root, tag, a.pilot)
        if P is None:
            continue
        t0 = time.time()
        Xp, ind, info = P
        conds = info["conditions"]
        conds_all = conds_all or conds
        if conds != conds_all:
            sys.exit(f"[{name}] conditions differ from the first model: {conds}")
        ok = ind["load_ok"].to_numpy() if "load_ok" in ind.columns else np.ones(len(ind), bool)
        gpos = pos_of.reindex(ind["filename"].astype(str).to_numpy())
        if gpos.isna().any():
            sys.exit(f"[{name}] {int(gpos.isna().sum())} paintings of the perturbed file are not in image_list.")
        gpos = gpos.to_numpy().astype(int)
        F = load_features(root, tag, files)                      # clean stored features, all paintings
        if F is None:
            print(f"  {name:22s} stored features not found, skipped", flush=True)
            continue
        print(f"  {name:22s} dim {F.shape[1]}, perturbed paintings {len(ind):,} (unreadable {int((~ok).sum())}), "
              f"conditions {', '.join(conds)}", flush=True)
        sel = np.where(ok)[0]                                    # rows of the perturbed file that are used
        g = gpos[sel]                                            # their rows in image_list
        res = {c: {m: np.full(len(files), np.nan) for m, _ in MEASURES} for c in conds}
        for fi, col in enumerate(folds, start=1):
            v = sp[col].to_numpy()
            tr, va, te_all = (np.where(v == s)[0] for s in ("train", "val", "test"))
            in_te = v[g] == "test"
            rows_te, te = sel[in_te], g[in_te]                   # perturbed-file rows and image_list rows
            if len(te) == 0:
                continue
            Ftr, Fva, Fte_clean = F[tr], F[va], F[te_all]
            col_of = pd.Series(np.arange(len(te_all)), index=te_all).reindex(te).to_numpy()
            # ridge readout fitted once per fold on clean features, applied to every condition
            Xc = np.stack([unit(np.asarray(Xp[rows_te, ci_], np.float32)) for ci_ in range(len(conds))])
            Q = Xc.reshape(-1, Xc.shape[-1])
            pl = ridge_select_predict(Ftr, y[tr], Fva, y[va], Q, len(movs)).reshape(len(conds), -1)
            nb = tr[topk(Q, Ftr, max(KS))].reshape(len(conds), len(te), -1)
            nb_te = topk(Q, Fte_clean, 11).reshape(len(conds), len(te), -1)
            for ci_, c in enumerate(conds):
                for k in KS:
                    res[c][f"knn{k}"][te] = knn_vote(nb[ci_][:, :k], y, len(movs)) == y[te]
                res[c]["linear"][te] = pl[ci_] == y[te]
                own = nb_te[ci_] == col_of[:, None]              # drop the painting itself, keep 10 others
                keep = np.where(own.any(1)[:, None], ~own, np.arange(11)[None, :] < 10)
                nb10 = nb_te[ci_][keep].reshape(len(te), 10)    # exactly 10 kept per row
                res[c]["same_artist"][te] = (artist[te_all[nb10]] == artist[te][:, None]).mean(1)
                res[c]["cosine"][te] = (Xc[ci_] * Xc[0]).sum(1)
            print(f"    fold {fi:2d}: {len(te):,} test paintings ({time.time() - t0:.0f} s)", flush=True)
        done = ~np.isnan(res[conds[0]]["knn10"])
        painted[name] = done
        for c in conds:
            for m, _ in MEASURES:
                saved[f"{tag}__{c}__{m}"] = res[c][m].astype(np.float32)
        rows.append((name, tag, res, done))
        line = "   ".join(f"{c} {100 * np.nanmean(res[c]['knn10']):4.1f}/{100 * np.nanmean(res[c]['linear']):4.1f}"
                         for c in conds)
        print(f"    10-NN/linear: {line}", flush=True)
        del F

    if not rows:
        sys.exit("No perturbed features found" + (f" for --pilot {a.pilot}" if a.pilot else "") + ".")

    # ---------------------------------------------------------------- statistics
    common = np.logical_and.reduce([d for *_, d in rows])     # paintings done for every model
    most = max(int(d.sum()) for *_, d in rows)
    if common.sum() < 0.9 * most:
        print(f"WARNING: only {int(common.sum()):,} paintings are shared by all models (largest model: {most:,}); "
              "the comparisons use the shared paintings only.", flush=True)
    W, gi = boot_weights(artist[common], a.boot)
    yc = y[common]
    summ, chg, bal, rc, pm = [], [], [], [], []
    for name, tag, res, _ in rows:
        base = {m: boot_mean(res["none"][m][common], W, gi) for m, _ in MEASURES}
        bbase = {m: macro_boot(res["none"][m][common], yc, W, gi, len(movs)) for m in ("knn10", "linear")}
        for c in conds_all:
            r = {"encoder": name, "group": GROUP.get(name, "Language-supervised"), "condition": c,
                 "paintings": int(common.sum())}
            for m, _ in MEASURES:
                dist = boot_mean(res[c][m][common], W, gi)
                r[m] = 100 * res[c][m][common].mean()
                r[m + "_lo"], r[m + "_hi"] = ci(dist)
                if c != "none" and m != "cosine":
                    dd = dist - base[m]
                    lo, hi = ci(dd)
                    chg.append({"encoder": name, "condition": c, "measure": m,
                                "change": r[m] - 100 * res["none"][m][common].mean(), "ci_lo": lo, "ci_hi": hi,
                                "retained_pct": 100 * r[m] / max(1e-9, 100 * res["none"][m][common].mean()),
                                "p": p_two_sided(dd, a.boot)})
            summ.append(r)
            for m in ("knn10", "linear"):
                pt, dist = macro_boot(res[c][m][common], yc, W, gi, len(movs))
                lo, hi = ci(dist)
                b = {"encoder": name, "condition": c, "readout": m, "balanced_acc": pt, "lo": lo, "hi": hi}
                if c != "none":
                    dd = dist - bbase[m][1]
                    b["change"], (b["change_lo"], b["change_hi"]) = pt - bbase[m][0], ci(dd)
                    b["p"] = p_two_sided(dd, a.boot)
                bal.append(b)
            if c != "none":
                dl = boot_mean(res[c]["linear"][common], W, gi) - base["linear"]
                dk = boot_mean(res[c]["knn10"][common], W, gi) - base["knn10"]
                ptl = 100 * (res[c]["linear"][common].mean() - res["none"]["linear"][common].mean())
                ptk = 100 * (res[c]["knn10"][common].mean() - res["none"]["knn10"][common].mean())
                lo, hi = ci(dl - dk)
                rc.append({"encoder": name, "condition": c, "change_linear": ptl, "change_knn10": ptk,
                           "linear_minus_knn10": ptl - ptk, "ci_lo": lo, "ci_hi": hi,
                           "p": p_two_sided(dl - dk, a.boot)})
    chg, rc = pd.DataFrame(chg), pd.DataFrame(rc)
    chg["p_holm"] = np.nan
    for m, gr in chg.groupby("measure"):
        chg.loc[gr.index, "p_holm"] = holm(gr["p"])
    rc["p_holm"] = holm(rc["p"])

    # per movement: change versus none, averaged over the models painting by painting
    mov_w = {i: boot_weights(artist[common][yc == i], a.boot, seed=42 + i) for i in range(len(movs)) if (yc == i).any()}
    for c in conds_all[1:]:
        for m in ("knn10", "linear", "same_artist"):
            dv = np.mean([res[c][m][common] - res["none"][m][common] for _, _, res, _ in rows], axis=0)
            bv = np.mean([res["none"][m][common] for _, _, res, _ in rows], axis=0)
            for i, mv in enumerate(movs):
                s = yc == i
                if not s.any():
                    continue
                Wm, gm = mov_w[i]
                lo, hi = ci(boot_mean(dv[s], Wm, gm))
                pm.append({"condition": c, "measure": m, "movement": mv, "n": int(s.sum()),
                           "artists": len(np.unique(artist[common][s])), "base": 100 * bv[s].mean(),
                           "change": 100 * dv[s].mean(), "ci_lo": lo, "ci_hi": hi})

    out = root / "results" / "interpretability"
    out.mkdir(parents=True, exist_ok=True)
    stem = "interp07_perturb" + ("_pilot" if a.pilot else "")
    with pd.ExcelWriter(out / f"{stem}.xlsx") as w:
        pd.DataFrame(summ).round(3).to_excel(w, sheet_name="summary", index=False)
        chg.round(4).to_excel(w, sheet_name="change_vs_none", index=False)
        pd.DataFrame(bal).round(3).to_excel(w, sheet_name="balanced_accuracy", index=False)
        rc.round(4).to_excel(w, sheet_name="readout_contrast", index=False)
        pd.DataFrame(pm).round(3).to_excel(w, sheet_name="per_movement", index=False)
        pd.Series({"models": ", ".join(n for n, *_ in rows), "conditions": ", ".join(conds_all),
                   "paintings_used": int(common.sum()), "pilot": a.pilot or "no", "bootstrap": a.boot,
                   "bootstrap_unit": "artist (paired over conditions, readouts and models)", "seed": 42,
                   "readouts": "built from CLEAN training paintings of each of the 10 artist-disjoint folds, "
                               "applied to PERTURBED test paintings",
                   "knn": "vote of the nearest clean training paintings, k = " + ", ".join(map(str, KS)),
                   "linear": "ridge movement classifier, strength chosen on the fold's validation artists",
                   "same_artist": "share by the same artist among the 10 nearest clean test paintings",
                   "multiple_testing": "Holm within each measure over models x conditions; readout contrast: "
                                       "Holm over models x conditions",
                   "nn_device": "GPU" if topk.torch is not None else "CPU"}).to_frame("value").to_excel(
            w, sheet_name="settings")
    np.savez_compressed(out / f"{stem}_correct.npz", **saved, filenames=files)
    try:
        figure(pd.DataFrame(summ), conds_all, out / f"{stem}.png")
    except Exception as ex:
        print("figure skipped:", ex)
    print(f"written: {out / (stem + '.xlsx')}  ({int(common.sum()):,} paintings, {len(rows)} models)")
    if a.pilot:
        print("PILOT: the numbers only show that the script runs; they are too noisy to interpret.")


def figure(s, conds, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42})
    encs = list(dict.fromkeys(s.encoder))
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.2), sharey=False)
    x = np.arange(len(conds))
    for ax, (m, lab) in zip(axs, [("knn10", "10-NN movement accuracy (%)"),
                                  ("linear", "linear movement accuracy (%)"),
                                  ("same_artist", "same-artist share (%)")]):
        for e in encs:
            r = s[s.encoder == e].set_index("condition").reindex(conds)
            ax.errorbar(x, r[m], yerr=[r[m] - r[m + "_lo"], r[m + "_hi"] - r[m]], marker="o", ms=4, lw=1.2,
                        capsize=2, label=e)
        ax.set_xticks(x, conds, rotation=45, ha="right", fontsize=8)
        ax.set_title(lab, fontsize=10)
        ax.grid(alpha=0.3)
    axs[0].legend(fontsize=7, ncol=1)
    fig.tight_layout()
    fig.savefig(path, dpi=200)


if __name__ == "__main__":
    main()
