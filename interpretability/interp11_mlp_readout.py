"""Interpretability study, step 2 follow-up (CPU): is the readout difference about NON-LINEARITY or about LOCALITY?

Step 2 showed two different patterns:
  linear readout   keeps 6-18 points more movement accuracy when artist directions are removed than when the same
                   variance of top-PCA directions is removed; LEACE (linear movement erasure) destroys it.
  10-NN            no practical difference between the two removals; LEACE costs only 3-10 points.
The 10-NN readout is both non-linear and local. The question is which of the two explains the difference.
This script adds a non-linear but GLOBAL readout, a small neural network (multilayer perceptron, MLP), and repeats
the two key comparisons for all three readouts under identical settings:
  artist 128      the 128 artist directions of interp03 (learned on the training paintings of each fold)
  pca matched     the top-r PCA directions, r chosen per fold so that the removed variance is as close as possible
                  to that of "artist 128" (exact variance matching, no interpolation)
  movement LEACE  linear erasure of movement (Belrose et al. 2023)
Readouts (all trained on the training paintings of each fold, tuned on the fold's validation artists)
  linear   ridge classifier (as in the paper)
  10-NN    artist-disjoint vote from the training paintings (as in the paper)
  MLP      one hidden layer (512 ReLU units, dropout 0.2), Adam (learning rate 1e-3, weight decay 1e-4),
           batch 512, at most 30 epochs, early stopping on the validation artists (patience 4); features are
           standardised with the training mean and SD; no class weights (like the ridge readout)
If the MLP behaves like the linear readout, the difference is about LOCALITY (neighbourhoods); if it behaves like
10-NN, it is about NON-LINEARITY.

Tests (pre-specified here, before seeing any result): for every readout, (1) artist 128 minus pca matched and
(2) LEACE minus none, overall movement accuracy; artist-level paired cluster bootstrap (B = 10,000); Holm over the
10 models within each readout and comparison. Balanced accuracy: the same, exploratory.

Output  results/interpretability/interp11_mlp_readout.xlsx   sheets accuracy, contrasts, settings
        results/interpretability/interp11_correct.npz         per-painting results
Usage (Anaconda Prompt, artemis-gpu environment because PyTorch is needed; runs on the CPU):
    python interpretability/interp11_mlp_readout.py --pilot          # 2 models, 2 folds, a few minutes
    python interpretability/interp11_mlp_readout.py                  # all 10 models (several hours)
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
from interp03_probe import (TopK, boot_weights, boot_mean, ci, p_two_sided, ridge_select_predict,  # noqa: E402
                            make_removal, unit)
from interp07_perturb_analysis import macro_boot  # noqa: E402

SETTINGS = ("none", "artist128", "pca_matched", "leace")
READOUTS = ("linear", "knn10", "mlp")


def mlp_predict(torch, Xtr, ytr, Xva, yva, Xte, n_cls, seed, hidden=512, max_epochs=30, patience=4):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    f = lambda X: torch.from_numpy(((X - mu) / sd).astype(np.float32))
    Tr, Va, Te = f(Xtr), f(Xva), f(Xte)
    Ytr = torch.from_numpy(ytr.astype(np.int64))
    torch.manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(Tr.shape[1], hidden), torch.nn.ReLU(), torch.nn.Dropout(0.2),
                              torch.nn.Linear(hidden, n_cls))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = torch.nn.CrossEntropyLoss()
    gen = torch.Generator().manual_seed(seed)
    best, best_state, bad, epochs = -1.0, None, 0, 0
    for ep in range(max_epochs):
        net.train()
        for idx in torch.randperm(len(Tr), generator=gen).split(512):
            opt.zero_grad()
            loss_fn(net(Tr[idx]), Ytr[idx]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            acc = (net(Va).argmax(1).numpy() == yva).mean()
        epochs = ep + 1
        if acc > best + 1e-6:
            best, bad = acc, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        return net(Te).argmax(1).numpy(), epochs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("ARTEMIS_ROOT", "."))
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--encoders", nargs="*")
    ap.add_argument("--threads", type=int, default=0, help="CPU threads for PyTorch (0 = PyTorch default)")
    ap.add_argument("--pilot", action="store_true")
    a = ap.parse_args()
    try:
        import torch
    except ImportError:
        sys.exit("PyTorch is needed: run this in the artemis-gpu environment (conda activate artemis-gpu).")
    if a.threads:
        torch.set_num_threads(a.threads)
    root = Path(a.root).resolve()
    topk = TopK(False)

    meta = pd.read_csv(root / "data" / "metadata" / "image_list.csv.gz")
    files = meta["filename"].astype(str).to_numpy()
    artist = pd.factorize(meta["artist"])[0]
    movs = sorted(meta["movement"].unique())
    nc = len(movs)
    y = meta["movement"].map({m: i for i, m in enumerate(movs)}).to_numpy()
    sp = pd.read_csv(root / "splits" / "splits_artist_disjoint_L20.csv.gz").set_index("filename").reindex(files)
    folds = [f"kfold_{i:02d}" for i in range(1, 11)]
    todo = [e for e in ENCODERS if not a.encoders or e[1] in a.encoders]
    if a.pilot:
        if not a.encoders:
            todo = [e for e in ENCODERS if e[1] in ("dinov2_vitl14", "siglip2_so400m")]
        folds, a.boot = folds[:2], 300
    print(f"{len(meta):,} paintings, {len(todo)} models, {len(folds)} folds, PyTorch {torch.__version__} on the "
          f"CPU with {torch.get_num_threads()} threads", flush=True)

    models, var_rows, t_start = [], [], time.time()
    for name, tag in todo:
        F = load_features(root, tag, files)
        if F is None:
            print(f"  {name:22s} features not found, skipped", flush=True)
            continue
        t0 = time.time()
        print(f"  {name:22s} dim {F.shape[1]}", flush=True)
        res = {s: {r: np.full(len(y), np.nan) for r in READOUTS} for s in SETTINGS}
        for fi, col in enumerate(folds, start=1):
            v = sp[col].to_numpy()
            tr, va, te = (np.where(v == s)[0] for s in ("train", "val", "test"))
            rng = np.random.default_rng(42 + fi)
            Ft = F[tr]
            tot_var = Ft.var(0).sum()
            f_art, _ = make_removal(F, tr, artist, y, "artist", min(128, F.shape[1] - 1), rng)
            var_art = 1 - f_art(Ft).var(0).sum() / tot_var
            Xc = (Ft - Ft.mean(0)).astype(np.float64)
            ev, V = np.linalg.eigh(Xc.T @ Xc)
            ev, V = ev[::-1], V[:, ::-1]
            cum = np.cumsum(ev) / ev.sum()
            r_pca = int(np.argmin(np.abs(cum - var_art))) + 1
            U = V[:, :r_pca].astype(np.float32)
            funcs = {"none": lambda X: X, "artist128": f_art, "pca_matched": lambda X, U=U: X - (X @ U) @ U.T,
                     "leace": make_removal(F, tr, artist, y, "leace", 19, rng)[0]}
            var_rows.append({"encoder": name, "fold": fi, "artist128_var_pct": 100 * var_art, "pca_r": r_pca,
                             "pca_var_pct": 100 * cum[r_pca - 1]})
            ep_used = []
            for s in SETTINGS:
                g = funcs[s]
                Gtr, Gva, Gte = unit(g(F[tr])), unit(g(F[va])), unit(g(F[te]))
                res[s]["linear"][te] = ridge_select_predict(Gtr, y[tr], Gva, y[va], Gte, nc) == y[te]
                res[s]["knn10"][te] = knn_vote(tr[topk(Gte, Gtr, 10)], y, nc) == y[te]
                pm, ep = mlp_predict(torch, Gtr, y[tr], Gva, y[va], Gte, nc, seed=1000 * fi + SETTINGS.index(s))
                res[s]["mlp"][te] = pm == y[te]
                ep_used.append(ep)
            print(f"    fold {fi:2d}: pca r = {r_pca} ({100 * cum[r_pca - 1]:.1f}% vs artist "
                  f"{100 * var_art:.1f}%), MLP epochs {ep_used} ({time.time() - t0:.0f} s)", flush=True)
        done = ~np.isnan(res["none"]["linear"])
        line = "   ".join(f"{s}: " + "/".join(f"{100 * res[s][r][done].mean():.1f}" for r in READOUTS)
                           for s in SETTINGS)
        print(f"    linear/10-NN/MLP  {line}", flush=True)
        models.append((name, tag, res, done))
        del F

    if not models:
        sys.exit("No features found.")
    acc_rows, con_rows = [], []
    for name, tag, res, done in models:
        W, gi = boot_weights(artist[done], a.boot)
        yd = y[done]
        dist = {}
        for s in SETTINGS:
            for r in READOUTS:
                v = res[s][r][done]
                d_o = boot_mean(v, W, gi)
                pt_b, d_b = macro_boot(v, yd, W, gi, nc)
                dist[(s, r, "overall")] = (100 * v.mean(), d_o)
                dist[(s, r, "balanced")] = (pt_b, d_b)
                acc_rows.append({"encoder": name, "setting": s, "readout": r, "acc": 100 * v.mean(),
                                 "acc_lo": ci(d_o)[0], "acc_hi": ci(d_o)[1], "balanced": pt_b,
                                 "balanced_lo": ci(d_b)[0], "balanced_hi": ci(d_b)[1]})
        for r in READOUTS:
            for comp, s1, s0 in (("artist128 minus pca_matched", "artist128", "pca_matched"),
                                 ("leace minus none", "leace", "none")):
                for meas in ("overall", "balanced"):
                    (p1, d1), (p0, d0) = dist[(s1, r, meas)], dist[(s0, r, meas)]
                    dd = d1 - d0
                    con_rows.append({"encoder": name, "readout": r, "comparison": comp, "measure": meas,
                                     "difference": p1 - p0, "lo": ci(dd)[0], "hi": ci(dd)[1],
                                     "p": p_two_sided(dd, a.boot)})
    con = pd.DataFrame(con_rows)
    con["p_holm"] = np.nan
    for _, g in con.groupby(["readout", "comparison", "measure"]):
        con.loc[g.index, "p_holm"] = holm(g["p"].to_numpy())
    con["family"] = np.where(con["measure"] == "overall", "primary (Holm over models)", "exploratory")

    out = root / "results" / "interpretability"
    out.mkdir(parents=True, exist_ok=True)
    stem = "interp11_mlp_readout" + ("_pilot" if a.pilot else "")
    vr = pd.DataFrame(var_rows)
    with pd.ExcelWriter(out / f"{stem}.xlsx") as w:
        pd.DataFrame(acc_rows).round(3).to_excel(w, sheet_name="accuracy", index=False)
        con.round(4).to_excel(w, sheet_name="contrasts", index=False)
        vr.round(3).to_excel(w, sheet_name="variance_matching", index=False)
        pd.Series({"bootstrap": a.boot, "folds": len(folds),
                   "mlp": "1 hidden layer, 512 ReLU, dropout 0.2, Adam lr 1e-3, weight decay 1e-4, batch 512, "
                          "max 30 epochs, early stopping on validation artists (patience 4), standardised inputs",
                   "pca_matched": "top-r PCA directions, r per fold with removed variance closest to artist 128",
                   "holm": "over models, within readout x comparison x measure",
                   "minutes": round((time.time() - t_start) / 60, 1)}).to_frame("value").to_excel(
            w, sheet_name="settings")
    np.savez_compressed(out / f"{stem.replace('mlp_readout', 'correct')}.npz",
                        **{f"{tag}__{s}__{r}": res[s][r].astype(np.float32)
                           for _, tag, res, _ in models for s in SETTINGS for r in READOUTS})
    print(f"\nWritten: {out / (stem + '.xlsx')}  ({(time.time() - t_start) / 60:.1f} min)")
    for r in READOUTS:
        for comp in ("artist128 minus pca_matched", "leace minus none"):
            g = con[(con.readout == r) & (con.comparison == comp) & (con.measure == "overall")]
            print(f"  {r:6s} {comp:28s}: {g.difference.min():6.1f} to {g.difference.max():6.1f} points, "
                  f"significant (Holm) in {int((g.p_holm < 0.05).sum())}/{len(g)} models")


if __name__ == "__main__":
    main()
