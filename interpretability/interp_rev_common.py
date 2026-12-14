"""Shared code for the revision analyses interp15-interp19 (first review round of the interpretability study).

Author: Bahadır Elmas

Everything here builds on the functions of the original scripts (interp01, interp03, interp07, interp11), so the
settings of the paper ("artist 128", "pca matched", "movement LEACE", ridge, 10-NN and MLP readouts) are computed
exactly as before. New pieces:

  Removals (all learned on the training paintings of a fold only)
    artist r        top-r principal directions of sqrt(n_g) * (artist-movement group mean - movement mean)  [paper]
    artist_bal r    the same, but every artist has the same total weight: weight n_g / n_artist instead of n_g
    shuffle r       the same estimator as "artist", after shuffling the artist labels of the training paintings
                    within each movement (group sizes kept): a neutral control that keeps the estimator and the
                    within-movement restriction but has no artist identity
    pca r           top-r principal directions of the training features                              [paper]
    wmpca r         top-r principal directions of the movement-centred training features (features minus the
                    mean of their movement): within-movement variation only, like the artist directions
    random r        r random orthonormal directions
    leace           least-squares concept erasure of movement (Belrose et al. 2023)              [paper]
    "matched" versions choose r so that the removed share of the total training variance is as close as possible
    to that of artist 128 (as in interp11).
  Readouts
    linear          ridge on one-hot targets, strength chosen on the validation artists          [paper]
    linear_cw       the same with class weights (every movement has the same total weight), strength chosen by
                    balanced accuracy
    knn10 / knn10_cw  10-NN vote from the training paintings (cosine); _cw: votes weighted by inverse class size
    mlp             1 hidden layer of 512 ReLU units (interp11, unchanged)                        [paper]
    linsgd          a LINEAR softmax readout trained exactly like the MLP (standardised inputs, cross-entropy,
                    Adam lr 1e-3, weight decay 1e-4, batch 512, at most 30 epochs, early stopping on the validation
                    artists with patience 4); it differs from the MLP only by the missing hidden layer
    mlp_cw          the MLP with class-weighted cross-entropy, early stopping on balanced accuracy
  Measures
    overall         share of correctly classified paintings
    balanced        mean over movements of the per-movement accuracy
    artist_macro    mean over artists of the per-artist accuracy (every artist counts once)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from interp01_neighbours import ENCODERS, load_features, knn_vote  # noqa: E402,F401
from interp02_tests import holm  # noqa: E402,F401
from interp03_probe import (TopK, Ridge, LAM_GRID, boot_weights, boot_mean, ci, p_two_sided,  # noqa: E402,F401
                            ridge_select_predict, make_removal, unit, orth)
from interp07_perturb_analysis import macro_boot  # noqa: E402,F401
from interp11_mlp_readout import mlp_predict  # noqa: E402,F401


# ---------------------------------------------------------------- data
def load_meta(root):
    meta = pd.read_csv(root / "data" / "metadata" / "image_list.csv.gz")
    files = meta["filename"].astype(str).to_numpy()
    artist = pd.factorize(meta["artist"])[0]
    movs = sorted(meta["movement"].unique())
    y = meta["movement"].map({m: i for i, m in enumerate(movs)}).to_numpy()
    return meta, files, artist, movs, y


def load_splits(root, files):
    sp = pd.read_csv(root / "splits" / "splits_artist_disjoint_L20.csv.gz").set_index("filename").reindex(files)
    if sp["kfold_01"].isna().any():
        sys.exit("The split file does not match image_list.csv.gz.")
    return sp


def load_features_raw(root, tag, files):
    """As load_features, but WITHOUT the row-wise L2 normalisation (the stored values)."""
    if tag == "resnet50":
        d = root / "cache" / "embeddings"
        X, idx = d / "embeddings.npy", d / "embedding_index.parquet"
    else:
        d = root / "cache" / "embeddings" / "gpu"
        X, idx = d / f"wikiart_{tag}_full.npy", d / f"wikiart_{tag}_full_index.parquet"
    if not X.exists() or not idx.exists():
        return None
    arr = np.load(X, mmap_mode="r")
    ind = pd.read_parquet(idx)
    fcol = "filename" if "filename" in ind.columns else ind.columns[0]
    rows = ind["row"].to_numpy() if "row" in ind.columns else np.arange(len(ind))
    pos = pd.Series(rows, index=ind[fcol].astype(str).to_numpy())
    pos = pos[~pos.index.duplicated()].reindex(files)
    F = np.asarray(arr[pos.to_numpy().astype(int)], dtype=np.float32)
    return F[:, 0, :] if F.ndim == 3 else F


def stored_norms(root, tag, files):
    """Row norms of the stored features BEFORE the L2 normalisation of load_features (min, mean, max)."""
    if tag == "resnet50":
        d = root / "cache" / "embeddings"
        X, idx = d / "embeddings.npy", d / "embedding_index.parquet"
    else:
        d = root / "cache" / "embeddings" / "gpu"
        X, idx = d / f"wikiart_{tag}_full.npy", d / f"wikiart_{tag}_full_index.parquet"
    if not X.exists() or not idx.exists():
        return None
    arr = np.load(X, mmap_mode="r")
    ind = pd.read_parquet(idx)
    fcol = "filename" if "filename" in ind.columns else ind.columns[0]
    rows = ind["row"].to_numpy() if "row" in ind.columns else np.arange(len(ind))
    pos = pd.Series(rows, index=ind[fcol].astype(str).to_numpy())
    pos = pos[~pos.index.duplicated()].reindex(files)
    take = pos.to_numpy().astype(int)[:: max(1, len(files) // 5000)]          # a sample is enough
    A = np.asarray(arr[np.sort(take)], dtype=np.float32)
    if A.ndim == 3:
        A = A[:, 0, :]
    n = np.linalg.norm(A, axis=1)
    return float(n.min()), float(n.mean()), float(n.max())


# ---------------------------------------------------------------- removals
class Removals:
    """All removals of one fold, learned on the training rows tr. Decompositions are computed on first use."""

    def __init__(self, F, tr, art, y, seed):
        self.F, self.tr, self.art, self.y = F, tr, art, y
        self.Ft, self.at, self.yt = F[tr], art[tr], y[tr]
        self.d = F.shape[1]
        self.C = int(y.max()) + 1
        self.rng = np.random.default_rng(seed)
        self.seed = seed
        self._cache = {}
        present = np.unique(self.yt)
        self.mov_mean = np.zeros((self.C, self.d), np.float32)
        for c in present:
            self.mov_mean[c] = self.Ft[self.yt == c].mean(0)
        self.tot_var32 = self.Ft.var(0).sum()

    # --- decompositions
    def _gram(self):
        if "gram" not in self._cache:
            Xc = (self.Ft - self.Ft.mean(0)).astype(np.float64)
            self._cache["gram"] = Xc.T @ Xc
        return self._cache["gram"]

    def _pca(self):
        if "pca_eig" not in self._cache:
            ev, V = np.linalg.eigh(self._gram())
            ev, V = ev[::-1], V[:, ::-1]
            self._cache["pca_eig"] = (V.astype(np.float32), np.cumsum(ev) / ev.sum())
        return self._cache["pca_eig"]

    def _wmpca(self):
        if "wmpca_eig" not in self._cache:
            Xw = (self.Ft - self.mov_mean[self.yt]).astype(np.float64)
            _, V = np.linalg.eigh(Xw.T @ Xw)
            V = V[:, ::-1]
            G = self._gram()
            rem = np.einsum("ij,ij->j", V, G @ V)               # total variance along every direction
            self._cache["wmpca_eig"] = (V.astype(np.float32), np.cumsum(rem) / np.trace(G))
        return self._cache["wmpca_eig"]

    def _scatter(self, labels, weight):
        """Right singular vectors of the weighted artist-movement deviation matrix (as make_removal "artist")."""
        Ft, yt = self.Ft, self.yt
        g = pd.factorize(pd.Series(labels).astype(str) + "|" + pd.Series(yt).astype(str))[0]
        n_g = np.bincount(g).astype(np.float32)
        sums = np.zeros((g.max() + 1, self.d), np.float32)
        np.add.at(sums, g, Ft)
        g_mov = np.zeros(g.max() + 1, int)
        g_mov[g] = yt
        if weight == "n":
            w = n_g
        else:                                                    # every artist (label) has total weight 1
            g_lab = np.zeros(g.max() + 1, int)
            g_lab[g] = labels
            n_lab = np.bincount(labels).astype(np.float32)
            w = n_g / n_lab[g_lab]
        M = np.sqrt(w)[:, None] * (sums / n_g[:, None] - self.mov_mean[g_mov])
        _, _, Vt = np.linalg.svd(M, full_matrices=False)
        return Vt.T.astype(np.float32)

    def _dirs(self, kind):
        key = "dirs_" + kind
        if key not in self._cache:
            if kind == "artist":
                V = self._scatter(self.at, "n")
            elif kind == "artist_bal":
                V = self._scatter(pd.factorize(self.at)[0], "artist")
            elif kind == "shuffle":
                rng = np.random.default_rng(self.seed + 7919)
                lab = self.at.copy()
                for c in np.unique(self.yt):
                    i = np.where(self.yt == c)[0]
                    lab[i] = lab[i][rng.permutation(len(i))]
                V = self._scatter(lab, "n")
            elif kind == "pca":
                V = self._pca()[0]
            elif kind == "wmpca":
                V = self._wmpca()[0]
            else:
                raise ValueError(kind)
            self._cache[key] = V
        return self._cache[key]

    # --- public
    def removed_share(self, U):
        """Share of the total training variance along the orthonormal columns of U (float64)."""
        G = self._gram()
        U = U.astype(np.float64)
        return float(np.einsum("ij,ij->", U, G @ U) / np.trace(G))

    def matched_r(self, kind, target):
        """r with removed total variance closest to target (share), for kind pca or wmpca."""
        cum = self._pca()[1] if kind == "pca" else self._wmpca()[1]
        return int(np.argmin(np.abs(cum - target))) + 1

    def get(self, kind, r=0):
        """Function X -> X with the information removed (no re-normalisation)."""
        if kind == "none":
            return lambda X: X
        if kind == "leace":
            if "leace" not in self._cache:
                self._cache["leace"] = make_removal(self.F, self.tr, self.art, self.y, "leace", 19, self.rng)[0]
            return self._cache["leace"]
        if kind == "random":
            U = orth(np.random.default_rng(self.seed + r).standard_normal((self.d, r)))
        else:
            U = self._dirs(kind)[:, :min(r, self.d - 1)]
        return lambda X, U=U: X - (X @ U) @ U.T

    def var_art(self, f_art):
        """Removed share of the training variance as computed in interp11 (float32), for matching."""
        return float(1 - f_art(self.Ft).var(0).sum() / self.tot_var32)


def build_settings(rem, spec):
    """spec: list of (name, kind, r); r is an int, "match" (removed variance matched to artist 128) or
    "match:artist_bal" (matched to artist_bal 128). Returns funcs {name: f}, rs {name: r}, targets."""
    targets = {"artist": rem.var_art(rem.get("artist", 128))}
    funcs, rs = {}, {}
    for name, kind, r in spec:
        if isinstance(r, str):
            ref = r.split(":")[1] if ":" in r else "artist"
            if ref not in targets:
                targets[ref] = rem.var_art(rem.get(ref, 128))
            r = rem.matched_r(kind, targets[ref])
        funcs[name] = rem.get(kind, r)
        rs[name] = int(r)
    return funcs, rs, targets


def var_decomposition(G, yt):
    """Total, between-movement and within-movement variance (sums over dimensions) of the rows G."""
    G = G.astype(np.float64)
    m = G.mean(0)
    tot = float(((G - m) ** 2).sum(1).mean())
    between = 0.0
    n = len(G)
    for c in np.unique(yt):
        s = yt == c
        between += s.sum() / n * float(((G[s].mean(0) - m) ** 2).sum())
    return tot, between, tot - between


# ---------------------------------------------------------------- readouts
class RidgeW(Ridge):
    """Ridge on one-hot targets with sample weights (weights rescaled to mean 1)."""

    def __init__(self, X, Y, w):
        w = (w / w.mean()).astype(np.float64)
        sw = np.sqrt(w)[:, None].astype(np.float32)
        self.mx = (w[:, None] * X).sum(0).astype(np.float32) / np.float32(w.sum())
        self.my = (w[:, None] * Y).sum(0).astype(np.float32) / np.float32(w.sum())
        Xc = (X - self.mx) * sw
        s, V = np.linalg.eigh((Xc.T @ Xc).astype(np.float64))
        self.s, self.V = np.clip(s, 0, None).astype(np.float32), V.astype(np.float32)
        self.B = self.V.T @ (Xc.T @ ((Y - self.my) * sw))


def class_weights(ytr, n_cls):
    cnt = np.bincount(ytr, minlength=n_cls).astype(float)
    w = np.zeros(n_cls)
    w[cnt > 0] = len(ytr) / ((cnt > 0).sum() * cnt[cnt > 0])
    return w


def balanced_acc(pred, y):
    return float(np.mean([(pred[y == c] == c).mean() for c in np.unique(y)]))


def ridge_cw_predict(Xtr, ytr, Xva, yva, Xte, n_cls):
    """Class-weighted ridge; strength chosen by balanced accuracy on (Xva, yva)."""
    Y = np.eye(n_cls, dtype=np.float32)[ytr]
    r = RidgeW(Xtr, Y, class_weights(ytr, n_cls)[ytr])
    grid = r.s.mean() * LAM_GRID
    acc = [balanced_acc(r.scores(Xva, g).argmax(1), yva) for g in grid]
    return r.scores(Xte, grid[int(np.argmax(acc))]).argmax(1)


def ridge_refit_predict(Xtr, ytr, Xte, n_cls, seed=42):
    """Artist probe ridge of interp03 Part A: strength chosen on an inner 20% split, then refit on all of Xtr."""
    from sklearn.model_selection import train_test_split
    Y = np.eye(n_cls, dtype=np.float32)[ytr]
    itr, iva = train_test_split(np.arange(len(ytr)), test_size=0.2, stratify=ytr, random_state=seed)
    r = Ridge(Xtr[itr], Y[itr])
    acc = [(r.scores(Xtr[iva], g * r.s.mean()).argmax(1) == ytr[iva]).mean() for g in LAM_GRID]
    rel = LAM_GRID[int(np.argmax(acc))]
    r = Ridge(Xtr, Y)
    return r.scores(Xte, rel * r.s.mean()).argmax(1)


def knn_vote_cw(nb, y, n_cls, cw):
    """knn_vote with every vote weighted by the class weight of the neighbour's label."""
    k = nb.shape[1]
    w = 1.0 + (k - np.arange(k)) * 1e-6
    votes = np.zeros((nb.shape[0], n_cls))
    for j in range(k):
        np.add.at(votes, (np.arange(nb.shape[0]), y[nb[:, j]]), w[j] * cw[y[nb[:, j]]])
    return votes.argmax(1)


def knn_predict(topk, Gq, Gref, yref, n_cls, k=10, cw=None):
    nb = topk(Gq, Gref, k)
    return knn_vote(nb, yref, n_cls) if cw is None else knn_vote_cw(nb, yref, n_cls, cw)


def torch_predict(torch, Xtr, ytr, Xva, yva, Xte, n_cls, seed, hidden=512, cw=None, device="cpu",
                  max_epochs=30, patience=4, batch=512):
    """MLP (hidden > 0) or linear softmax (hidden = 0) trained like the paper's MLP; cw: class weights
    (then early stopping on balanced accuracy). With hidden = 512, cw = None and the CPU this is interp11's
    mlp_predict itself, so the paper's MLP results are reproduced exactly."""
    if hidden == 512 and cw is None and device == "cpu":
        return mlp_predict(torch, Xtr, ytr, Xva, yva, Xte, n_cls, seed)
    dev = torch.device(device)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    f = lambda X: torch.from_numpy(((X - mu) / sd).astype(np.float32)).to(dev)
    Tr, Va, Te = f(Xtr), f(Xva), f(Xte)
    Ytr = torch.from_numpy(ytr.astype(np.int64)).to(dev)
    torch.manual_seed(seed)
    if hidden:
        net = torch.nn.Sequential(torch.nn.Linear(Tr.shape[1], hidden), torch.nn.ReLU(), torch.nn.Dropout(0.2),
                                  torch.nn.Linear(hidden, n_cls))
    else:
        net = torch.nn.Linear(Tr.shape[1], n_cls)
    net = net.to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    weight = None if cw is None else torch.from_numpy(np.asarray(cw, np.float32)).to(dev)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weight)
    gen = torch.Generator().manual_seed(seed)
    best, best_state, bad, epochs = -1.0, None, 0, 0
    for ep in range(max_epochs):
        net.train()
        for idx in torch.randperm(len(Tr), generator=gen).split(batch):
            idx = idx.to(dev)
            opt.zero_grad()
            loss_fn(net(Tr[idx]), Ytr[idx]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            pv = net(Va).argmax(1).cpu().numpy()
        acc = balanced_acc(pv, yva) if cw is not None else (pv == yva).mean()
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
        return net(Te).argmax(1).cpu().numpy(), epochs


# ---------------------------------------------------------------- bootstrap and contrasts
def artist_macro_boot(v, W, gi):
    """Mean over artists of the per-artist accuracy (percent) and its bootstrap distribution."""
    s = np.bincount(gi, weights=v, minlength=W.shape[1])
    n = np.bincount(gi, minlength=W.shape[1]).astype(float)
    a = s / np.maximum(n, 1)
    return 100 * a[n > 0].mean(), 100 * (W @ a) / W.sum(1)


def measure_table(R, done, groups, y, n_cls, B, measures, seed=42):
    """R: dict key -> per-painting 0/1 (nan = not predicted). Returns point[(key, measure)], dist[(key, measure)].
    The same resampled artists for every key (paired)."""
    W, gi = boot_weights(groups[done], B, seed=seed)
    yd = y[done]
    pt, bd = {}, {}
    for key, v in R.items():
        v = v[done].astype(float)
        for m in measures:
            if m == "overall":
                p, d = 100 * v.mean(), boot_mean(v, W, gi)
            elif m == "balanced":
                p, d = macro_boot(v, yd, W, gi, n_cls)
            elif m == "artist_macro":
                p, d = artist_macro_boot(v, W, gi)
            else:
                raise ValueError(m)
            pt[(key, m)], bd[(key, m)] = p, d
    return pt, bd


def contrast_rows(pt, bd, contrasts, measures, B, extra):
    """contrasts: list of (name, formula, {key: coefficient}, family). Returns a list of dicts."""
    rows = []
    for m in measures:
        for name, formula, coef, fam in contrasts:
            if not all((k, m) in pt for k in coef):
                continue
            est = sum(c * pt[(k, m)] for k, c in coef.items())
            d = sum(c * bd[(k, m)] for k, c in coef.items())
            lo, hi = ci(d)
            rows.append({**extra, "contrast": name, "formula": formula, "measure": m, "estimate": est,
                         "lo": lo, "hi": hi, "p": p_two_sided(d, B), "family": fam})
    return rows


def add_holm(df, by):
    df = df.copy()
    df["p_holm"] = np.nan
    for _, g in df.groupby(by, dropna=False):
        df.loc[g.index, "p_holm"] = holm(g["p"].to_numpy())
    return df


def accuracy_rows(pt, bd, keys, measures, extra):
    rows = []
    for key in keys:
        row = dict(extra)
        row.update(dict(zip(("setting", "readout"), key)) if isinstance(key, tuple) else {"key": key})
        for m in measures:
            if (key, m) not in pt:
                continue
            row[m] = pt[(key, m)]
            row[m + "_lo"], row[m + "_hi"] = ci(bd[(key, m)])
        rows.append(row)
    return rows


AUTHOR = "Bahadır Elmas"


def excel_writer(path):
    """pandas ExcelWriter whose workbook names the author (instead of the openpyxl default)."""
    w = pd.ExcelWriter(path, engine="openpyxl")
    w.book.properties.creator = AUTHOR
    w.book.properties.lastModifiedBy = AUTHOR
    return w


# ---------------------------------------------------------------- checkpoints (one file per model)
def ckpt_load(path):
    if not path.exists():
        return None
    z = np.load(path, allow_pickle=False)
    arrays = {k: z[k] for k in z.files if k != "_info"}
    info = json.loads(str(z["_info"])) if "_info" in z.files else {}
    return arrays, info


def ckpt_save(path, arrays, info):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + "_tmp.npz")
    np.savez_compressed(tmp, _info=np.array(json.dumps(info)), **arrays)
    tmp.replace(path)


class TimeBudget:
    """--stop-after N (minutes), for job chains on a cluster: a new model is started only if it is expected to end
    within N minutes of the start of this run (expected length = 1.25 x the longest model so far in this run);
    otherwise the run stops with exit code 3 so that the job can resubmit itself. Finished models are kept in the
    checkpoints, so the next job continues from there. N = 0 (default) means no limit."""

    def __init__(self, minutes):
        self.limit = 60.0 * minutes if minutes else None
        self.t0, self.longest, self.start = time.time(), 0.0, None

    def before(self):
        if self.limit is None:
            return
        el = time.time() - self.t0
        if self.longest > 0 and el + 1.25 * self.longest > self.limit:
            print(f"\nTime budget: {el / 60:.0f} of {self.limit / 60:.0f} min used, the next model would not fit. "
                  f"Stopping with exit code 3 (the job chain resubmits; finished models are in the checkpoints).",
                  flush=True)
            sys.exit(3)
        self.start = time.time()

    def after(self):
        if self.limit is not None and self.start is not None:
            self.longest = max(self.longest, time.time() - self.start)

    def before_summary(self):
        """The summary (bootstrap and Excel file) also takes time: if this run is late, leave it to a fresh job."""
        if self.limit is not None and time.time() - self.t0 > 0.8 * self.limit:
            print("\nTime budget: all models are done, the summary is left to the next job (exit code 3).", flush=True)
            sys.exit(3)


def torch_or_exit(threads):
    try:
        import torch
    except ImportError:
        sys.exit("PyTorch is needed: run this in the artemis-gpu environment (conda activate artemis-gpu).")
    if threads:
        torch.set_num_threads(threads)
    return torch


def pick_device(torch, gpu):
    if gpu and torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)} (MLP and nearest neighbours)", flush=True)
        return "cuda"
    if gpu:
        print("--gpu given but CUDA is not available: running on the CPU", flush=True)
    return "cpu"
