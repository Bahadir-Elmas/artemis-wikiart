"""Shared code for the analyses of the second review round (Reviewer 3): interp20-interp24.

Author: Bahadır Elmas

Builds on interp_rev_common.py (removals, ridge, 10-NN, bootstrap), which is not changed, so the earlier results stay
reproducible. New pieces:

  Readouts
    linear     ridge on one-hot targets, strength chosen on the validation artists (the paper's readout); here the
               chosen strength is also returned, so that its re-selection after every removal can be shown
    knn10      10-NN vote among the training paintings (cosine; the paper's readout)
    logreg     multinomial logistic regression: standardised inputs (as the MLP), cross-entropy, L2 penalty
               (lambda/2 ||W||^2 added to the mean cross-entropy, bias not penalised), full-batch L-BFGS until
               convergence (no early stopping); lambda chosen on the validation artists from LR_GRID, warm starts
               from the strongest to the weakest penalty
    krr        kernel ridge regression with an RBF kernel exp(-gamma ||x - x'||^2) on the same inputs and one-hot
               targets as the linear ridge; Nystroem approximation with m landmark paintings drawn at random from
               the training paintings; gamma = c / (median squared distance between training paintings),
               c in KRR_C; c and the ridge strength (LAM_GRID, relative to the mean eigenvalue) chosen together on
               the validation artists
    mlp        one hidden layer of 512 ReLU units, dropout 0.2, Adam lr 1e-3, weight decay 1e-4, batch 512,
               at most 30 epochs, early stopping on the validation artists (patience 4); standardised inputs
               (the paper's MLP). Several networks (settings, seeds, weight decays) are trained side by side on the
               GPU ("batched"): every network has its own initial weights, its own mini-batch order, its own weight
               decay and its own early stopping, so each one is the same as a network trained alone.
    linsgd     the same without the hidden layer (linear softmax trained like the MLP; "Lin-CE" in the paper)
  Erasure
    leace_fit  LEACE (Belrose et al. 2023) for any categorical concept (e.g. artist identity): the least-squares
               concept erasure x -> x - W+ P W (x - mu), W = Sigma^(-1/2), P = projection onto the column space
               of W Sigma_xz; Sigma_xz is computed from class sums (no one-hot matrix is built)
  Geometry
    principal_cos  cosines of the principal angles between two subspaces
  Inference
    nb_test    Nadeau-Bengio corrected resampled t-test for J fold-level differences:
               t = mean / sqrt((1/J + n_test/n_train) * s^2), J - 1 degrees of freedom
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from interp_rev_common import (Ridge, LAM_GRID, unit, orth, knn_vote, var_decomposition,  # noqa: E402,F401
                               AUTHOR, excel_writer, holm, TimeBudget, torch_or_exit, pick_device, ENCODERS,
                               TopK, load_features, load_meta, load_splits, Removals, build_settings,
                               boot_weights, boot_mean, ci, p_two_sided, measure_table, contrast_rows,
                               accuracy_rows, balanced_acc, ridge_refit_predict, ckpt_load, ckpt_save)

LR_GRID = np.array([1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1])
KRR_C = (0.5, 1.0, 2.0, 4.0)
KRR_M = int(__import__("os").environ.get("ARTEMIS_KRR_M", 4096))   # 4096 landmarks (smaller only in tests)
WD_GRID = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1)
WD_PAPER = 1e-4
READOUTS_ALL = ("linear", "knn10", "logreg", "krr", "mlp", "linsgd")
IMAGE_TEXT = {"clip_vitl14", "convnext_l_clip", "convnext_l_clip_320", "siglip2_so400m_224", "clip_vith14",
              "siglip2_so400m"}


def seed_of(*parts):
    """A reproducible 31-bit seed from integers."""
    return int(np.random.SeedSequence([int(p) for p in parts]).generate_state(1)[0] % (2 ** 31 - 1))


def argmax_allowed(S, allowed):
    """argmax over the allowed classes only (allowed: boolean mask over classes, or None)."""
    if allowed is None:
        return S.argmax(1)
    S = np.array(S, dtype=np.float64, copy=True)
    S[:, ~allowed] = -np.inf
    return S.argmax(1)


# ---------------------------------------------------------------- readouts
def ridge_select(Xtr, ytr, Xva, yva, Xte, n_cls, allowed=None):
    """The paper's ridge (interp03 ridge_select_predict) that also returns the chosen relative strength.
    allowed: restrict the TEST predictions to these classes (selection on the validation artists is unchanged)."""
    Y = np.eye(n_cls, dtype=np.float32)[ytr]
    r = Ridge(Xtr, Y)
    grid = r.s.mean() * LAM_GRID
    acc = [(r.scores(Xva, g).argmax(1) == yva).mean() for g in grid]
    j = int(np.argmax(acc))
    return argmax_allowed(r.scores(Xte, grid[j]), allowed), {"lam_rel": float(LAM_GRID[j]), "val_acc": float(acc[j])}


def knn_predict(topk, Gte, Gtr, ytr, n_cls, k=10, allowed=None):
    """10-NN vote among the training paintings (the paper's knn_vote); allowed: votes for other classes ignored."""
    nb = topk(Gte, Gtr, k)
    if allowed is None:
        return knn_vote(nb, ytr, n_cls)
    w = 1.0 + (k - np.arange(k)) * 1e-6
    votes = np.zeros((nb.shape[0], n_cls))
    for j in range(k):
        np.add.at(votes, (np.arange(nb.shape[0]), ytr[nb[:, j]]), w[j])
    return argmax_allowed(votes, allowed)


def logreg_select(torch, Xtr, ytr, Xva, yva, Xte, n_cls, device="cpu", grid=LR_GRID, max_iter=500, allowed=None):
    """Multinomial logistic regression (see the module docstring). Returns test predictions and the selection."""
    dev = torch.device(device)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    f = lambda X: torch.from_numpy(((X - mu) / sd).astype(np.float64)).to(dev)      # float64: a precise optimum
    Tr, Va, Te = f(Xtr), f(Xva), f(Xte)
    Y = torch.from_numpy(ytr.astype(np.int64)).to(dev)
    W = torch.zeros(Tr.shape[1], n_cls, device=dev, dtype=torch.float64, requires_grad=True)
    b = torch.zeros(n_cls, device=dev, dtype=torch.float64, requires_grad=True)
    ce = torch.nn.functional.cross_entropy
    best, path = None, []
    for lam in sorted(grid, reverse=True):                      # strongest penalty first, warm starts
        opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=max_iter, max_eval=int(1.5 * max_iter),
                                tolerance_grad=1e-7, tolerance_change=1e-12, history_size=20,
                                line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = ce(Tr @ W + b, Y) + 0.5 * float(lam) * (W * W).sum()
            loss.backward()
            return loss
        opt.step(closure)
        n_iter = int(opt.state[W].get("n_iter", 0))
        with torch.no_grad():
            g = torch.cat([W.grad.flatten(), b.grad.flatten()]).abs().max().item() if W.grad is not None else np.nan
            acc = float(((Va @ W + b).argmax(1).cpu().numpy() == yva).mean())
            path.append({"lam": float(lam), "val_acc": acc, "iterations": n_iter, "max_abs_grad": g,
                         "converged": bool(n_iter < max_iter)})
            if best is None or acc >= best[0] - 1e-12:            # ties: the weaker penalty (as ridge)
                best = (acc, float(lam), (Te @ W + b).cpu().numpy())
    return argmax_allowed(best[2], allowed), {"lam": best[1], "val_acc": best[0],
                                              "converged_all": all(p["converged"] for p in path),
                                              "max_iterations": max(p["iterations"] for p in path)}


def krr_select(torch, Xtr, ytr, Xva, yva, Xte, n_cls, device="cpu", m=KRR_M, cgrid=KRR_C, seed=0, allowed=None,
               chunk=8192):
    """RBF kernel ridge with the Nystroem approximation (see the module docstring)."""
    dev = torch.device(device)
    rng = np.random.default_rng(seed)
    n = len(Xtr)
    m = min(m, n)
    L = np.sort(rng.choice(n, size=m, replace=False))
    i, j = rng.integers(0, n, 40000), rng.integers(0, n, 40000)
    keep = i != j
    med = float(np.median(((Xtr[i[keep]] - Xtr[j[keep]]) ** 2).sum(1)))
    T = lambda X: torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32)).to(dev)
    Lm = T(Xtr[L])
    ln = (Lm * Lm).sum(1)

    def sqd(X):                                                 # squared distances to the landmarks, chunked
        out = []
        for s in range(0, len(X), chunk):
            A = T(X[s:s + chunk])
            out.append(((A * A).sum(1, keepdim=True) + ln[None] - 2 * A @ Lm.T).clamp_min_(0))
        return torch.cat(out)
    Dtr, Dva, Dte, Dll = sqd(Xtr), sqd(Xva), sqd(Xte), sqd(Xtr[L])
    Y = np.eye(n_cls, dtype=np.float32)[ytr]
    best = None
    for c in cgrid:
        g = c / med
        s, V = torch.linalg.eigh(torch.exp(-g * Dll).double())
        k = s > 1e-6 * s.max()
        P = (V[:, k] / torch.sqrt(s[k])).float()                # m x k: K_LL^(-1/2) on its range
        Ptr = torch.exp(-g * Dtr) @ P
        mx = Ptr.mean(0)
        Pc = Ptr - mx
        s2, V2 = torch.linalg.eigh((Pc.T @ Pc).double())
        s2 = s2.clamp_min(0).float()
        V2 = V2.float()
        my = torch.from_numpy(Y.mean(0)).to(dev)
        B = V2.T @ (Pc.T @ (torch.from_numpy(Y).to(dev) - my))
        Zva = (torch.exp(-g * Dva) @ P - mx) @ V2
        for rel in LAM_GRID:
            lam = float(rel) * float(s2.mean())
            acc = float(((Zva @ (B / (s2 + lam)[:, None]) + my).argmax(1).cpu().numpy() == yva).mean())
            if best is None or acc > best[0] + 1e-12:
                Zte = (torch.exp(-g * Dte) @ P - mx) @ V2
                best = (acc, float(c), float(rel), (Zte @ (B / (s2 + lam)[:, None]) + my).cpu().numpy(),
                        int(k.sum()))
        del Ptr, Pc, Zva
    return argmax_allowed(best[3], allowed), {"c": best[1], "lam_rel": best[2], "val_acc": best[0],
                                              "landmarks": m, "rank": best[4], "median_sq_dist": med}


def batch_train(torch, inputs, members, ytr, yva, n_cls, hidden=512, device="cpu", max_epochs=30, patience=4,
                batch=512, lr=1e-3, dropout=0.2, allowed=None, eval_chunk=8):
    """Trains several networks side by side.
    inputs : list of (Xtr, Xva, Xte) arrays (one per setting); every array is standardised with the mean and SD
             of its own Xtr, as in the paper's MLP
    members: list of dicts {"input": index into inputs, "seed": int, "wd": weight decay}
    Returns test predictions (members x n_te), the best validation accuracy and the number of epochs per member."""
    dev = torch.device(device)
    nn = torch.nn.functional
    Xs = []
    for Xtr, Xva, Xte in inputs:
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
        Xs.append([torch.from_numpy(((X - mu) / sd).astype(np.float32)).to(dev) for X in (Xtr, Xva, Xte)])
    Tr = torch.stack([x[0] for x in Xs])                        # S x n x d
    for x in Xs:                                                # keep one copy of the training rows on the GPU
        x[0] = None
    P = len(members)
    d = Tr.shape[2]
    sidx = torch.tensor([mb["input"] for mb in members], device=dev)
    wd = torch.tensor([mb["wd"] for mb in members], device=dev, dtype=torch.float32)
    Ytr = torch.from_numpy(ytr.astype(np.int64)).to(dev)
    gens = [torch.Generator().manual_seed(int(mb["seed"])) for mb in members]

    def uni(shape, fan_in, gen):
        bound = 1.0 / np.sqrt(fan_in)
        return (torch.rand(shape, generator=gen) * 2 - 1) * bound
    params = []
    if hidden:
        W1 = torch.stack([uni((d, hidden), d, g) for g in gens]).to(dev)
        b1 = torch.stack([uni((hidden,), d, g) for g in gens]).to(dev)
        W2 = torch.stack([uni((hidden, n_cls), hidden, g) for g in gens]).to(dev)
        b2 = torch.stack([uni((n_cls,), hidden, g) for g in gens]).to(dev)
        params = [W1, b1, W2, b2]
    else:
        W1 = torch.stack([uni((d, n_cls), d, g) for g in gens]).to(dev)
        b1 = torch.stack([uni((n_cls,), d, g) for g in gens]).to(dev)
        params = [W1, b1]
    for p_ in params:
        p_.requires_grad_(True)
    opt = torch.optim.Adam(params, lr=lr)
    torch.manual_seed(int(members[0]["seed"]) + 17)             # dropout masks

    def forward(X, train, sl=slice(None)):
        if hidden:
            h = torch.relu(torch.bmm(X, W1[sl]) + b1[sl][:, None])
            if train:
                h = nn.dropout(h, dropout, training=True)
            return torch.bmm(h, W2[sl]) + b2[sl][:, None]
        return torch.bmm(X, W1[sl]) + b1[sl][:, None]

    def predict(which, mask_rows=None):
        out = []
        for s in range(0, P, eval_chunk):
            e = min(s + eval_chunk, P)
            X = torch.stack([Xs[int(k)][which] for k in sidx[s:e].tolist()])
            with torch.no_grad():
                out.append(forward(X, False, slice(s, e)).cpu().numpy())
        return np.concatenate(out)                                # P x n x C

    best_acc = np.full(P, -1.0)
    bad = np.zeros(P, int)
    active = np.ones(P, bool)
    epochs = np.zeros(P, int)
    best = [p_.detach().clone() for p_ in params]
    n = Tr.shape[1]
    for ep in range(max_epochs):
        perms = torch.stack([torch.randperm(n, generator=g) for g in gens]).to(dev)
        for s in range(0, n, batch):
            idx = perms[:, s:s + batch]                           # P x B
            Xb = Tr[sidx[:, None], idx]                           # P x B x d
            yb = Ytr[idx]
            opt.zero_grad()
            out = forward(Xb, True)
            loss = nn.cross_entropy(out.reshape(-1, n_cls), yb.reshape(-1), reduction="none").view(P, -1).mean(1).sum()
            loss.backward()
            with torch.no_grad():                                 # coupled L2 as torch.optim.Adam(weight_decay=wd)
                for p_ in params:
                    p_.grad.add_(p_ * wd.view(-1, *([1] * (p_.dim() - 1))))
            opt.step()
        acc = (predict(1).argmax(2) == yva[None]).mean(1)
        epochs[active] = ep + 1
        imp = active & (acc > best_acc + 1e-6)
        if imp.any():
            mi = torch.from_numpy(np.where(imp)[0]).to(dev)
            for b_, p_ in zip(best, params):
                b_[mi] = p_.detach()[mi]
        best_acc[imp] = acc[imp]
        bad[imp] = 0
        bad[active & ~imp] += 1
        active &= bad < patience
        if not active.any():
            break
    with torch.no_grad():
        for b_, p_ in zip(best, params):
            p_.copy_(b_)
    S = predict(2)
    pred = np.stack([argmax_allowed(S[i], allowed) for i in range(P)])
    return pred, best_acc, epochs


# ---------------------------------------------------------------- erasure and geometry
def leace_fit(Ft, labels):
    """LEACE for the categorical concept `labels` (integers) on the rows Ft. Returns (function, rank, mu, A)."""
    mu = Ft.mean(0).astype(np.float64)
    Xc = Ft.astype(np.float64) - mu
    n = len(Xc)
    lab = pd.factorize(labels)[0]
    S = np.zeros((lab.max() + 1, Xc.shape[1]))
    np.add.at(S, lab, Xc)                                          # class sums of the centred rows = n * Sigma_xz^T
    Sxx = Xc.T @ Xc / n
    s, V = np.linalg.eigh(Sxx)
    keep = s > 1e-8 * s.max()
    Wm = (V[:, keep] / np.sqrt(s[keep])) @ V[:, keep].T
    Wp = (V[:, keep] * np.sqrt(s[keep])) @ V[:, keep].T
    Q = orth((Wm @ (S.T / n)).astype(np.float64)).astype(np.float64)
    A = (Wp @ Q @ Q.T @ Wm).astype(np.float32)
    mu32 = mu.astype(np.float32)
    return (lambda X: X - (X - mu32) @ A.T), int(Q.shape[1]), mu32, A


def shuffle_within(labels, strata, seed):
    """Labels shuffled among the rows of every stratum (each label keeps its count per stratum)."""
    rng = np.random.default_rng(seed)
    out = np.array(labels, copy=True)
    for c in np.unique(strata):
        i = np.where(strata == c)[0]
        out[i] = out[i][rng.permutation(len(i))]
    return out


def artist_leace(F, tr, artist, y, min_works, shuffled, seed):
    """LEACE of artist identity, estimated on the training paintings of artists with at least min_works training
    paintings (min_works = 1: all training artists), applied to all paintings.
    shuffled = False: real artist labels
               True or "within": labels shuffled within movements (every pseudo-artist keeps the movement
                       composition of an artist; same rank): erases the movement composition, not artist identity
               "all":  labels shuffled across all selected paintings (same rank; no movement structure)"""
    cnt = np.bincount(artist[tr], minlength=artist.max() + 1)
    sel = tr[cnt[artist[tr]] >= min_works]
    lab = artist[sel]
    if shuffled == "all":
        lab = shuffle_within(lab, np.zeros(len(sel), int), seed)
    elif shuffled:
        lab = shuffle_within(lab, y[sel], seed)
    f, rank, _, _ = leace_fit(F[sel], lab)
    return f, {"artists": int(len(np.unique(artist[sel]))), "paintings": int(len(sel)),
               "share_of_training_pct": 100 * len(sel) / len(tr), "rank": rank}


def principal_cos(U, V):
    """Cosines of the principal angles between span(U) and span(V) (orthonormal columns), largest first."""
    return np.clip(np.linalg.svd(U.T.astype(np.float64) @ V.astype(np.float64), compute_uv=False), 0, 1)


# ---------------------------------------------------------------- inference
def nb_test(diffs, rho):
    """Nadeau-Bengio corrected resampled t-test. diffs: one value per fold (J values); rho = n_test / n_train.
    Returns estimate, 95% CI and two-sided p."""
    from scipy import stats
    d = np.asarray(diffs, float)
    J = len(d)
    m = d.mean()
    s2 = d.var(ddof=1)
    se = np.sqrt((1.0 / J + rho) * s2)
    if se == 0:
        return m, m, m, (1.0 if m == 0 else 0.0)
    q = stats.t.ppf(0.975, J - 1)
    return m, m - q * se, m + q * se, float(2 * stats.t.sf(abs(m / se), J - 1))


def holm_by(df, by, col="p", out="p_holm"):
    df = df.copy()
    df[out] = np.nan
    for _, g in df.groupby(by, dropna=False):
        ok = g[col].notna()
        if ok.any():
            df.loc[g.index[ok], out] = holm(g.loc[ok, col].to_numpy())
    return df


def contrast_specs(readouts, families):
    """families: list of (family name, {"plus": setting, "minus": setting}). For every family X:
    components X_R for every readout R, and the readout interactions
      I1 = X_linear - X_knn10,  I2 = X_linear - X_mlp,  I4 = X_linsgd - X_mlp,  I5 = X_linear - X_linsgd,
      K1 = X_linear - X_krr (linearity, squared loss),  K2 = X_logreg - X_mlp (linearity, cross-entropy),
      K3 = X_linear - X_logreg (loss and input scaling, linear readouts).
    Returns a list of (name, formula, {(setting, readout): coefficient}, kind, family)."""
    pairs = [("I1", "linear", "knn10"), ("I2", "linear", "mlp"), ("I4", "linsgd", "mlp"), ("I5", "linear", "linsgd"),
             ("K1", "linear", "krr"), ("K2", "logreg", "mlp"), ("K3", "linear", "logreg")]
    out = []
    for fam, pm in families:
        X = {r: {(pm["plus"], r): 1, (pm["minus"], r): -1} for r in readouts}
        for r in readouts:
            out.append((f"X_{r}", f"{pm['plus']} - {pm['minus']}, {r}", X[r], "component", fam))
        for name, a, b in pairs:
            if a in readouts and b in readouts:
                coef = dict(X[a])
                for k, v in X[b].items():
                    coef[k] = coef.get(k, 0) - v
                out.append((name, f"X_{a} - X_{b} (X = {pm['plus']} - {pm['minus']})", coef, "interaction", fam))
    return out


# ---------------------------------------------------------------- one fold, many settings and readouts
def run_fold(F, y, tr, va, te, funcs, readouts, nc, torch, dev, topk, seeds, allowed=None, inputs_cache=None):
    """Applies every removal in funcs (name -> function) learned beforehand, re-normalises the rows, and runs the
    readouts. Returns {(setting, readout): test predictions} and a list of selection records.
    seeds: dict with integer bases for "krr", "mlp", "linsgd"."""
    preds, sel = {}, []
    G = {}
    for s, g in funcs.items():
        G[s] = (unit(g(F[tr])), unit(g(F[va])), unit(g(F[te])))
    names = list(funcs)
    for k, s in enumerate(names):
        Gtr, Gva, Gte = G[s]
        if "linear" in readouts:
            p, info = ridge_select(Gtr, y[tr], Gva, y[va], Gte, nc, allowed)
            preds[(s, "linear")] = p
            sel.append({"setting": s, "readout": "linear", **info})
        if "knn10" in readouts:
            preds[(s, "knn10")] = knn_predict(topk, Gte, Gtr, y[tr], nc, allowed=allowed)
        if "logreg" in readouts:
            p, info = logreg_select(torch, Gtr, y[tr], Gva, y[va], Gte, nc, dev, allowed=allowed)
            preds[(s, "logreg")] = p
            sel.append({"setting": s, "readout": "logreg", **info})
        if "krr" in readouts:
            p, info = krr_select(torch, Gtr, y[tr], Gva, y[va], Gte, nc, dev, seed=seeds["krr"] + k, allowed=allowed)
            preds[(s, "krr")] = p
            sel.append({"setting": s, "readout": "krr", **info})
    for r, hidden in (("mlp", 512), ("linsgd", 0)):
        if r in readouts:
            members = [{"input": k, "seed": seeds[r] + k, "wd": WD_PAPER} for k in range(len(names))]
            p, acc, ep = batch_train(torch, [G[s] for s in names], members, y[tr], y[va], nc, hidden=hidden,
                                     device=dev, allowed=allowed)
            for k, s in enumerate(names):
                preds[(s, r)] = p[k]
                sel.append({"setting": s, "readout": r, "val_acc": float(acc[k]), "epochs": int(ep[k])})
    return preds, sel


# ---------------------------------------------------------------- checkpoints per fold
class FoldStore:
    """Per-painting results of one model and part, saved after every fold, so that a job chain can stop between
    folds. arrays: name -> float32 vector over all paintings (nan = not yet predicted)."""

    def __init__(self, path, n, fresh=False):
        self.path, self.n = path, n
        got = None if fresh else ckpt_load(path)
        self.arrays, self.info = (got if got is not None else ({}, {}))
        self.info.setdefault("folds_done", [])
        self.info.setdefault("records", [])

    def done(self, fold_key):
        return fold_key in self.info["folds_done"]

    def put(self, name, idx, values):
        if name not in self.arrays:
            self.arrays[name] = np.full(self.n, np.nan, np.float32)
        self.arrays[name][idx] = values

    def finish_fold(self, fold_key, records=()):
        self.info["folds_done"].append(fold_key)
        self.info["records"] += list(records)
        ckpt_save(self.path, self.arrays, self.info)


def fold_budget(tb):
    """TimeBudget used per fold instead of per model."""
    tb.before()


def to_jsonable(rows):
    return json.loads(json.dumps(rows, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


def now(t0):
    return f"{time.time() - t0:.0f} s"
