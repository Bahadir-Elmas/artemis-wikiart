"""Interpretability study, step 2: artist probe and removal of artist directions on the stored WikiArt features.

Part A  Artist probe
        How well can a linear classifier name the ARTIST from the frozen features?
        Artists with at least --min-works paintings; 5-fold cross-validation stratified by artist (every artist is
        in training and test). Linear ridge classifier (closed form); the ridge strength is chosen on an inner 20%
        validation part of the training paintings only. Reported: accuracy, top-5 accuracy, balanced accuracy (mean
        over artists), and for the wrong predictions the share where the predicted artist works in the same
        movement as the painting (with the share expected by chance). 95% CIs: artist-level cluster bootstrap.

Part B  Does movement information survive when artist directions are removed?
        On the paper's 10 artist-disjoint folds. Everything that is removed is learned from the TRAINING paintings
        of the fold only; the test artists are never seen.
          artist r          for every (artist, movement) group: group mean minus movement mean; the top r
                            principal directions of these differences = how artists differ inside one movement
          pca r             the top r principal directions of the training features (control: removing the
                            highest-variance directions, whatever they encode)
          random r          r random directions (control: removing any r dimensions)
          movement 19       the 19 movement-mean directions
          movement clf 19   the directions of a trained linear movement classifier (positive control)
          movement clf 95   the same, repeated 5 times on what is left (iterative nullspace projection, INLP)
          movement LEACE    least-squares concept erasure of movement (Belrose et al. 2023): after it, no linear
                            classifier can beat the majority class on the training data (positive control)
        After removal, rows are L2-normalised again and on the test paintings we measure
          same-artist share    among the 10 nearest TEST paintings, the share by the same artist
          k-NN movement acc.   artist-disjoint k-NN vote from the training paintings, k = 5, 10, 20
          linear movement acc. ridge classifier trained on the training paintings, strength chosen on the
                               fold's validation artists (the readout type of the paper)
          removed variance     share of the training-feature variance that the removal takes away
        Every painting is a test painting exactly once over the 10 folds, so per-painting results are pooled;
        95% CIs and paired p-values (difference to "none") from the artist-level cluster bootstrap (the same
        resampled artists for both settings); Holm correction within each measure over encoders x settings.
        Per-movement values with 95% CIs (bootstrap over the artists of that movement).

Input  (ARTEMIS folder, same files as steps 1 and 1b)
Output results/interpretability/interp03_probe.xlsx   sheets: artist_probe, removal, removal_vs_none, removal_per_movement,
                                           settings
       results/interpretability/interp03_probe.png    figure
       results/interpretability/interp03_removal_correct.npz   per-painting results

Usage (from the ARTEMIS folder):
    python interpretability/interp03_probe.py --pilot          # 2 encoders, 2 folds
    python interpretability/interp03_probe.py                  # all encoders found (several hours on CPU)
    python interpretability/interp03_probe.py --gpu            # nearest-neighbour search on the GPU (needs PyTorch + CUDA,
                                                    #   e.g. the artemis-gpu environment); results are the same
    python interpretability/interp03_probe.py --parts A        # only the artist probe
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

SETTINGS_B = [("none", "none", 0),
              ("artist 8", "artist", 8), ("artist 32", "artist", 32), ("artist 128", "artist", 128),
              ("artist 256", "artist", 256),
              ("pca 8", "pca", 8), ("pca 32", "pca", 32), ("pca 128", "pca", 128), ("pca 256", "pca", 256),
              ("random 128", "random", 128), ("random 256", "random", 256),
              ("movement 19", "movement", 19), ("movement clf 19", "movclf", 19),
              ("movement clf 95", "movclf", 95), ("movement LEACE", "leace", 19)]
KS = (5, 10, 20)
MEASURES = [("same_artist", "same-artist share (%)"), ("knn5", "5-NN movement acc. (%)"),
            ("knn10", "10-NN movement acc. (%)"), ("knn20", "20-NN movement acc. (%)"),
            ("linear", "linear movement acc. (%)")]


# ---------------------------------------------------------------- nearest neighbours (CPU or GPU)
class TopK:
    def __init__(self, gpu):
        self.torch = None
        if gpu:
            try:
                import torch
                if torch.cuda.is_available():
                    self.torch, self.dev = torch, torch.device("cuda")
                    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
                else:
                    print("--gpu given but CUDA is not available: running on the CPU", flush=True)
            except ImportError:
                print("--gpu given but PyTorch is not installed in this environment: running on the CPU", flush=True)

    def __call__(self, Q, R, k, self_cols=None, chunk=1024):
        """k nearest rows of R (cosine, rows are unit length) for every row of Q, nearest first.
        self_cols[i] = column of query i inside R, which is excluded (query set = reference set)."""
        n = Q.shape[0]
        out = np.empty((n, k), dtype=np.int64)
        if self.torch is not None:
            t = self.torch
            Rt = t.from_numpy(np.ascontiguousarray(R)).to(self.dev)
            for s in range(0, n, chunk):
                e = min(s + chunk, n)
                S = t.from_numpy(np.ascontiguousarray(Q[s:e])).to(self.dev) @ Rt.T
                if self_cols is not None:
                    S[t.arange(e - s, device=self.dev), t.from_numpy(self_cols[s:e]).to(self.dev)] = -float("inf")
                out[s:e] = t.topk(S, k, dim=1).indices.cpu().numpy()
            return out
        for s in range(0, n, chunk):
            e = min(s + chunk, n)
            S = Q[s:e] @ R.T
            if self_cols is not None:
                S[np.arange(e - s), self_cols[s:e]] = -np.inf
            part = np.argpartition(-S, k, axis=1)[:, :k]
            order = np.argsort(-np.take_along_axis(S, part, axis=1), axis=1)
            out[s:e] = np.take_along_axis(part, order, axis=1)
        return out


# ---------------------------------------------------------------- bootstrap helpers
def boot_weights(groups, B, seed=42):
    """B x n_groups matrix: how often each artist is drawn in each bootstrap sample (shared = paired)."""
    _, gi = np.unique(groups, return_inverse=True)
    m = gi.max() + 1
    rng = np.random.default_rng(seed)
    W = np.zeros((B, m))
    for b in range(B):
        np.add.at(W[b], rng.integers(0, m, m), 1.0)
    return W, gi


def boot_mean(v, W, gi):
    """Bootstrap distribution of the per-painting mean, in percent."""
    cnt = np.bincount(gi, minlength=W.shape[1]).astype(float)
    s = np.bincount(gi, weights=v, minlength=W.shape[1])
    return 100 * (W @ s) / (W @ cnt)


def ci(dist):
    return np.percentile(dist, 2.5), np.percentile(dist, 97.5)


def p_two_sided(d, B):
    return min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()) + 1.0 / B)


# ---------------------------------------------------------------- ridge classifier
class Ridge:
    """Multi-class ridge regression on one-hot targets, with intercept; fast for many ridge strengths."""

    def __init__(self, X, Y):
        self.mx, self.my = X.mean(0), Y.mean(0)
        Xc = X - self.mx
        s, V = np.linalg.eigh((Xc.T @ Xc).astype(np.float64))
        self.s, self.V = np.clip(s, 0, None).astype(np.float32), V.astype(np.float32)
        self.B = self.V.T @ (Xc.T @ (Y - self.my))          # d x C

    def scores(self, X, lam):
        return ((X - self.mx) @ self.V) @ (self.B / (self.s + lam)[:, None]) + self.my

    def weights(self, lam):
        return self.V @ (self.B / (self.s + lam)[:, None])


LAM_GRID = np.logspace(-4, 1, 11)       # relative to the mean eigenvalue


def ridge_select_predict(Xtr, ytr, Xva, yva, Xte, n_cls):
    """Ridge strength chosen on (Xva, yva); predictions for Xte from the model trained on Xtr."""
    Y = np.eye(n_cls, dtype=np.float32)[ytr]
    r = Ridge(Xtr, Y)
    grid = r.s.mean() * LAM_GRID
    acc = [(r.scores(Xva, g).argmax(1) == yva).mean() for g in grid]
    return r.scores(Xte, grid[int(np.argmax(acc))]).argmax(1)


# ---------------------------------------------------------------- Part A
def artist_probe(F, art, n_splits, seed=42):
    """Out-of-fold artist predictions for every painting (stratified by artist)."""
    from sklearn.model_selection import StratifiedKFold, train_test_split
    C = art.max() + 1
    Y = np.eye(C, dtype=np.float32)[art]
    pred = np.zeros(len(art), int)
    top5 = np.zeros(len(art), bool)
    lams = []
    for tr, te in StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(F, art):
        itr, iva = train_test_split(tr, test_size=0.2, stratify=art[tr], random_state=seed)
        r = Ridge(F[itr], Y[itr])
        acc = [(r.scores(F[iva], g * r.s.mean()).argmax(1) == art[iva]).mean() for g in LAM_GRID]
        rel = LAM_GRID[int(np.argmax(acc))]
        lams.append(rel)
        r = Ridge(F[tr], Y[tr])                            # refit on all training paintings of the fold
        S = r.scores(F[te], rel * r.s.mean())
        pred[te] = S.argmax(1)
        top5[te] = (np.argpartition(-S, 5, axis=1)[:, :5] == art[te, None]).any(1)
    return pred, top5, float(np.median(lams))


# ---------------------------------------------------------------- Part B: what is removed
def orth(M):
    q, sv, _ = np.linalg.svd(M, full_matrices=False)
    return q[:, sv > 1e-6 * sv.max()].astype(np.float32)


def make_removal(F, tr, art, y, kind, r, rng):
    """Returns a function that maps features to features with the information removed (learned on rows tr)."""
    d = F.shape[1]
    Ft, at, yt = F[tr], art[tr], y[tr]
    C = y.max() + 1
    present = np.unique(yt)
    mov_mean = np.zeros((C, d), np.float32)
    for c in present:
        mov_mean[c] = Ft[yt == c].mean(0)

    def projector(U):
        return lambda X: X - (X @ U) @ U.T, U

    if kind == "none":
        return (lambda X: X), None
    if kind == "random":
        return projector(orth(rng.standard_normal((d, r))))
    if kind == "pca":
        Xc = Ft - Ft.mean(0)
        _, V = np.linalg.eigh((Xc.T @ Xc).astype(np.float64))
        return projector(V[:, ::-1][:, :r].astype(np.float32))
    if kind == "movement":
        _, _, Vt = np.linalg.svd(mov_mean[present] - Ft.mean(0), full_matrices=False)
        return projector(Vt[:r].T.astype(np.float32))
    if kind == "artist":
        g = pd.factorize(pd.Series(at).astype(str) + "|" + pd.Series(yt).astype(str))[0]
        n_g = np.bincount(g).astype(np.float32)
        sums = np.zeros((g.max() + 1, d), np.float32)
        np.add.at(sums, g, Ft)
        g_mov = np.zeros(g.max() + 1, int)
        g_mov[g] = yt
        M = np.sqrt(n_g)[:, None] * (sums / n_g[:, None] - mov_mean[g_mov])
        _, _, Vt = np.linalg.svd(M, full_matrices=False)
        return projector(Vt[:r].T.astype(np.float32))
    if kind == "movclf":
        Y = np.eye(C, dtype=np.float32)[yt]
        Fw = Ft.copy()
        U = np.zeros((d, 0), np.float32)
        for _ in range(max(1, r // (C - 1))):
            m = Ridge(Fw, Y)
            Wt = m.weights(1e-2 * m.s.mean())                            # d x C
            Wt = Wt - Wt.mean(1, keepdims=True)                          # C - 1 useful directions
            Wt -= U @ (U.T @ Wt)
            q = orth(Wt)[:, :C - 1]
            U = np.concatenate([U, q], 1)
            Fw = Fw - (Fw @ q) @ q.T
        return projector(U)
    if kind == "leace":
        # LEACE (Belrose et al. 2023): x -> x - W+ P W (x - mu), W = Sigma^(-1/2), P = projection onto
        # the column space of W Sigma_xz.
        mu = Ft.mean(0)
        Xc = (Ft - mu).astype(np.float64)
        Z = np.eye(C)[yt]
        Z -= Z.mean(0)
        Sxx = Xc.T @ Xc / len(Xc)
        Sxz = Xc.T @ Z / len(Xc)
        s, V = np.linalg.eigh(Sxx)
        keep = s > 1e-8 * s.max()
        Wm = (V[:, keep] / np.sqrt(s[keep])) @ V[:, keep].T
        Wp = (V[:, keep] * np.sqrt(s[keep])) @ V[:, keep].T
        Q = orth(Wm @ Sxz).astype(np.float64)
        A = (Wp @ Q @ Q.T @ Wm).astype(np.float32)                       # d x d (symmetric parts kept as is)
        mu = mu.astype(np.float32)
        return (lambda X: X - (X - mu) @ A.T), Q
    raise ValueError(kind)


def unit(X):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("ARTEMIS_ROOT", "."))
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--min-works", type=int, default=20)
    ap.add_argument("--parts", default="AB")
    ap.add_argument("--encoders", nargs="*")
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--pilot", action="store_true")
    a = ap.parse_args()
    root = Path(a.root).resolve()
    topk = TopK(a.gpu)

    meta = pd.read_csv(root / "data" / "metadata" / "image_list.csv.gz")
    files = meta["filename"].astype(str).to_numpy()
    artist = pd.factorize(meta["artist"])[0]
    movs = sorted(meta["movement"].unique())
    y = meta["movement"].map({m: i for i, m in enumerate(movs)}).to_numpy()
    folds = [f"kfold_{i:02d}" for i in range(1, 11)]
    n_splits_a = 5
    todo = [e for e in ENCODERS if not a.encoders or e[1] in a.encoders]
    if a.pilot:
        if not a.encoders:
            todo = [e for e in ENCODERS if e[1] in ("dinov2_vitl14", "siglip2_so400m")]
        folds, a.boot = folds[:2], 300
    if "B" in a.parts:
        sp_path = root / "splits" / "splits_artist_disjoint_L20.csv.gz"
        if not sp_path.exists():
            sys.exit(f"Split file not found: {sp_path}")
        sp = pd.read_csv(sp_path).set_index("filename").reindex(meta["filename"])
        if sp["kfold_01"].isna().any():
            sys.exit("The split file does not match image_list.csv.gz.")
    print(f"{len(meta):,} paintings, {artist.max() + 1} artists, bootstrap {a.boot}, parts {a.parts}, "
          f"{len(SETTINGS_B)} removal settings", flush=True)

    # Part A artists and the main movement of every artist (for the error analysis)
    cnt = np.bincount(artist)
    selA = np.where(cnt[artist] >= a.min_works)[0]
    artA = pd.factorize(artist[selA])[0]
    main_mov = pd.Series(y[selA]).groupby(artA).agg(lambda s: s.value_counts().index[0]).to_numpy()
    WA, giA = boot_weights(artist[selA], a.boot)
    W, gi = boot_weights(artist, a.boot)

    probe_rows, rem_rows, cmp_rows, pm_rows, saved = [], [], [], [], {}
    for name, tag in todo:
        t0 = time.time()
        F = load_features(root, tag, files)
        if F is None:
            print(f"  {name:22s} features not found, skipped", flush=True)
            continue
        print(f"  {name:22s} dim {F.shape[1]}", flush=True)
        # ---------------- Part A
        if "A" in a.parts:
            pred, t5, lam = artist_probe(F[selA], artA, n_splits_a)
            t1 = pred == artA
            d1, d5 = boot_mean(t1.astype(float), WA, giA), boot_mean(t5.astype(float), WA, giA)
            rec = pd.Series(t1).groupby(artA).mean().to_numpy()
            rng = np.random.default_rng(42)
            bal = np.array([rec[rng.integers(0, len(rec), len(rec))].mean() for _ in range(a.boot)])
            wrong = ~t1
            same_mov_err = (main_mov[pred[wrong]] == y[selA][wrong]).astype(float)
            # chance: share of the OTHER artists whose main movement is the painting's movement
            n_by_mov = np.bincount(main_mov, minlength=len(movs))
            own = (main_mov[artA[wrong]] == y[selA][wrong]).astype(float)
            chance = ((n_by_mov[y[selA][wrong]] - own) / (len(rec) - 1)).mean()
            de = boot_mean(same_mov_err, *boot_weights(artist[selA][wrong], a.boot))
            probe_rows.append({"encoder": name, "artists": len(rec), "paintings": len(selA),
                               "chance_acc": 100 / len(rec), "majority_acc": 100 * np.bincount(artA).max() / len(artA),
                               "artist_acc": 100 * t1.mean(), "artist_acc_lo": ci(d1)[0], "artist_acc_hi": ci(d1)[1],
                               "artist_top5": 100 * t5.mean(), "artist_top5_lo": ci(d5)[0],
                               "artist_top5_hi": ci(d5)[1],
                               "artist_balanced_acc": 100 * rec.mean(), "artist_balanced_lo": 100 * ci(bal)[0],
                               "artist_balanced_hi": 100 * ci(bal)[1],
                               "errors_same_movement": 100 * same_mov_err.mean(),
                               "errors_same_movement_lo": ci(de)[0], "errors_same_movement_hi": ci(de)[1],
                               "errors_same_movement_chance": 100 * chance, "ridge_lambda_rel_median": lam})
            print(f"    A  artist probe  acc {100 * t1.mean():5.1f}%  top-5 {100 * t5.mean():5.1f}%  balanced "
                  f"{100 * rec.mean():5.1f}%  wrong artist in same movement {100 * same_mov_err.mean():4.1f}% "
                  f"(chance {100 * chance:4.1f}%)  ({time.time() - t0:.0f} s)", flush=True)
        # ---------------- Part B
        if "B" in a.parts:
            res = {s[0]: {m: np.full(len(y), np.nan) for m, _ in MEASURES} for s in SETTINGS_B}
            var_removed = {s[0]: [] for s in SETTINGS_B}
            for fi, col in enumerate(folds, start=1):
                v = sp[col].to_numpy()
                tr, va, te = (np.where(v == s)[0] for s in ("train", "val", "test"))
                rng = np.random.default_rng(42 + fi)
                tot_var = F[tr].var(0).sum()
                for lab, kind, r in SETTINGS_B:
                    f, _ = make_removal(F, tr, artist, y, kind, min(r, F.shape[1] - 1), rng)
                    Gtr_raw = f(F[tr])
                    var_removed[lab].append(1 - Gtr_raw.var(0).sum() / tot_var)
                    Gtr, Gva, Gte = unit(Gtr_raw), unit(f(F[va])), unit(f(F[te]))
                    nb = topk(Gte, Gte, 10, self_cols=np.arange(len(te)))                   # test -> test
                    res[lab]["same_artist"][te] = (artist[te][nb] == artist[te][:, None]).mean(1)
                    nb = tr[topk(Gte, Gtr, max(KS))]                                         # test -> train
                    for k in KS:
                        res[lab][f"knn{k}"][te] = (knn_vote(nb[:, :k], y, len(movs)) == y[te])
                    pl = ridge_select_predict(Gtr, y[tr], Gva, y[va], Gte, len(movs))
                    res[lab]["linear"][te] = pl == y[te]
                print(f"    B  fold {fi:2d} done ({time.time() - t0:.0f} s)", flush=True)
            done = ~np.isnan(res["none"]["knn10"])
            Wd, gid = (W, gi) if done.all() else boot_weights(artist[done], a.boot)
            base = {m: boot_mean(res["none"][m][done], Wd, gid) for m, _ in MEASURES}
            for lab, kind, r in SETTINGS_B:
                row = {"encoder": name, "setting": lab, "kind": kind, "removed_dims": r if kind != "none" else 0,
                       "removed_variance_pct": 100 * float(np.mean(var_removed[lab]))}
                for m, _ in MEASURES:
                    dist = boot_mean(res[lab][m][done], Wd, gid)
                    row[m], (row[m + "_lo"], row[m + "_hi"]) = 100 * res[lab][m][done].mean(), ci(dist)
                    if kind != "none":
                        dd = dist - base[m]
                        lo, hi = ci(dd)
                        cmp_rows.append({"encoder": name, "setting": lab, "measure": m,
                                         "change": 100 * (res[lab][m][done].mean() - res["none"][m][done].mean()),
                                         "ci_lo": lo, "ci_hi": hi, "p": p_two_sided(dd, a.boot)})
                rem_rows.append(row)
                for i, mv in enumerate(movs):
                    s = done & (y == i)
                    if not s.any():
                        continue
                    Wm, gm = boot_weights(artist[s], a.boot, seed=42 + i)
                    pr = {"encoder": name, "setting": lab, "movement": mv, "n": int(s.sum()),
                          "artists": len(np.unique(artist[s]))}
                    for m in ("same_artist", "knn10", "linear"):
                        pr[m] = 100 * res[lab][m][s].mean()
                        pr[m + "_lo"], pr[m + "_hi"] = ci(boot_mean(res[lab][m][s], Wm, gm))
                    pm_rows.append(pr)
                for m, _ in MEASURES:
                    saved[f"{tag}__{lab.replace(' ', '')}__{m}"] = res[lab][m].astype(np.float32)
            rr = pd.DataFrame([x for x in rem_rows if x["encoder"] == name]).set_index("setting")
            for s in rr.index:
                print(f"       {s:16s} var removed {rr.loc[s, 'removed_variance_pct']:5.1f}%   same artist "
                      f"{rr.loc[s, 'same_artist']:5.1f}   10-NN {rr.loc[s, 'knn10']:5.1f}   linear "
                      f"{rr.loc[s, 'linear']:5.1f}", flush=True)
        del F

    out = root / "results" / "interpretability"
    out.mkdir(parents=True, exist_ok=True)
    stem = "interp03_probe" + ("_pilot" if a.pilot else "") + ("" if a.parts == "AB" else f"_{a.parts}")
    rem, comp = pd.DataFrame(rem_rows), pd.DataFrame(cmp_rows)
    if len(comp):
        comp["p_holm"] = np.nan
        for m, g in comp.groupby("measure"):
            comp.loc[g.index, "p_holm"] = holm(g["p"])
    with pd.ExcelWriter(out / f"{stem}.xlsx") as w:
        pd.DataFrame(probe_rows).round(3).to_excel(w, sheet_name="artist_probe", index=False)
        rem.round(3).to_excel(w, sheet_name="removal", index=False)
        comp.round(4).to_excel(w, sheet_name="removal_vs_none", index=False)
        pd.DataFrame(pm_rows).round(2).to_excel(w, sheet_name="removal_per_movement", index=False)
        pd.Series({"paintings": len(meta), "bootstrap": a.boot, "bootstrap_unit": "artist (paired)", "seed": 42,
                   "A_min_works": a.min_works, "A_cv": f"{n_splits_a}-fold stratified by artist",
                   "A_classifier": "ridge on one-hot targets, strength from inner 20% validation",
                   "B_folds": len(folds), "B_learned_from": "training paintings of each fold",
                   "B_artist_directions": "top-r PCs of sqrt(n)*(artist-movement group mean - movement mean)",
                   "B_controls": "top-r PCs of the features; r random directions",
                   "B_positive_controls": "movement means; ridge movement classifier (1 and 5 rounds, INLP); LEACE",
                   "B_same_artist": "10 nearest test paintings",
                   "B_knn": "k-NN vote from training paintings, k = " + ", ".join(map(str, KS)),
                   "B_linear": "ridge movement classifier, strength chosen on the fold's validation artists",
                   "multiple_testing": "Holm within each measure over encoders x settings",
                   "nn_device": "GPU" if topk.torch is not None else "CPU"}).to_frame("value").to_excel(
            w, sheet_name="settings")
    if saved:
        np.savez_compressed(out / f"interp03_removal_correct{'_pilot' if a.pilot else ''}.npz", **saved,
                            filenames=files)
    if len(rem):
        try:
            figure(rem, out / f"{stem}.png")
        except Exception as ex:
            print("figure skipped:", ex)
    print(f"written: {out / (stem + '.xlsx')}")


def figure(rem, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    encs = list(dict.fromkeys(rem.encoder))
    style = {"artist": ("#c0504d", "o"), "pca": ("#7f7f7f", "s"), "random": ("#bfbfbf", "^"),
             "movement": ("#1f4e79", "D"), "movclf": ("#1f4e79", "v"), "leace": ("#1f4e79", "X")}
    fig, axs = plt.subplots(len(encs), 2, figsize=(11, 3.0 * len(encs)), squeeze=False)
    for i, e in enumerate(encs):
        s = rem[rem.encoder == e].set_index("setting")
        b = s.loc["none"]
        for j, (m, lab) in enumerate([("knn10", "10-NN"), ("linear", "linear classifier")]):
            ax = axs[i, j]
            ax.axhline(b[m], color="k", lw=0.8, ls=":")
            ax.axvline(b["same_artist"], color="k", lw=0.8, ls=":")
            for st, row in s.iterrows():
                if st == "none":
                    ax.plot(row["same_artist"], row[m], "k*", ms=11)
                    continue
                c, mk = style[row["kind"]]
                ax.errorbar(row["same_artist"], row[m], yerr=[[row[m] - row[m + "_lo"]], [row[m + "_hi"] - row[m]]],
                            fmt=mk, color=c, ms=6, capsize=2)
                ax.annotate(st.replace("movement", "mov."), (row["same_artist"], row[m]), fontsize=7,
                            xytext=(3, 3), textcoords="offset points")
            ax.set_title(f"{e}: movement accuracy ({lab})", fontsize=9)
            ax.set_xlabel("same-artist share among 10 nearest test paintings (%)", fontsize=8)
            ax.set_ylabel("artist-disjoint movement accuracy (%)", fontsize=8)
            ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=200)


if __name__ == "__main__":
    main()
