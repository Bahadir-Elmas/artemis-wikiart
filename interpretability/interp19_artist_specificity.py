"""Revision analysis H (reviewer 1, point 2): do the artist directions carry subject matter and period rather than
artist identity, and does the main result survive when subject and period are taken out of them?

Author: Bahadır Elmas

Painting-level covariates from the WikiArt file names (no other source is used):
  year      a four-digit year (1750-2029) at the end of the title part of the file name ("..._title-1955.jpg",
            also "-1955-1" and "-1955(1)");
            used as the deviation from the mean year of the painting's movement (training paintings of the fold)
  subject   seven coarse categories from words of the title (portrait, landscape, still life, nude, cityscape,
            religious, abstract; the word lists are in SUBJECTS); a painting gets a category only if exactly one
            category matches, otherwise it has none
Covariates of a painting: year deviation (decades), its square, a missing-year indicator and seven subject
indicators. For every (artist, movement) group the covariate means minus the movement means are formed exactly as
the feature means in Equation (3), with the same weights.

On each of the 10 artist-disjoint folds (everything learned on the training paintings):
  explained       share of the weighted between-artist scatter of Equation (3) that the covariates explain linearly
                  (all covariates, subject only, period only), overall and inside the 128 artist directions; a
                  permutation baseline (covariate rows permuted between groups of the same movement, 20 times)
  covariate directions  the feature directions along which the group differences vary with the covariates: the
                  row space of the weighted least-squares coefficients of the Equation (3) matrix on the group
                  covariate deviations (at most 10 directions)
  artist128_resid the 128 artist directions recomputed after the covariate directions are projected out of the
                  Equation (3) matrix; they are orthogonal to the covariate directions, so removing them leaves
                  the subject and period differences between artists in place
  pca_matched_resid  top-r PCA directions with the removed variance of artist128_resid
  subject_period  removal of the covariate directions only (check that they carry subject and period information)
Settings: none, artist128, pca_matched, artist128_resid, pca_matched_resid, subject_period.
Movement readouts: linear (ridge), 10-NN, MLP; contrasts D_R = artist - pca matched for both kinds of directions,
I1 = D_linear - D_10NN, I2 = D_linear - D_MLP (primary here: I1 and I2 with the _resid directions, overall
accuracy), E_R = artist128_resid - artist128.
Probes on the test paintings with a label: subject (ridge, overall and balanced accuracy over the 7 subjects) and
within-movement year (ridge regression, mean absolute error in years and R^2), for every setting.
Artist-level paired cluster bootstrap (B = 10,000); Holm over models within contrast x directions x measure.

Output  results/interpretability/interp19_artist_specificity.xlsx   sheets labels, explained, explained_mean,
        accuracy, contrasts, probes, probe_contrasts, settings
        results/interpretability/interp19_correct.npz;  checkpoints in results/interpretability/rev_ckpt/
Usage (Anaconda Prompt, artemis-gpu environment, from the repository folder):
    python interpretability/interp19_artist_specificity.py --pilot
    python interpretability/interp19_artist_specificity.py      # all models (about 3 to 4 hours on the CPU)
Options: --gpu   --threads N   --fresh
"""
import argparse
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from interp_rev_common import (ENCODERS, TopK, Ridge, LAM_GRID, load_features, load_meta, load_splits,  # noqa: E402
                               Removals, build_settings, unit, knn_vote, ridge_select_predict, torch_predict,
                               boot_weights, boot_mean, measure_table, contrast_rows, add_holm, accuracy_rows,
                               ckpt_load, ckpt_save, TimeBudget, torch_or_exit, pick_device, excel_writer)

SUBJECTS = {
    "portrait": ({"portrait", "portraits", "self-portrait", "bust"}, set()),
    "landscape": ({"landscape", "landscapes", "valley", "mountain", "mountains", "river", "forest", "field",
                   "fields", "hill", "hills", "coast", "sea", "seascape", "beach", "lake", "meadow", "meadows",
                   "countryside", "sunset", "harbor", "harbour", "trees", "garden", "gardens"}, set()),
    "still_life": ({"flowers", "flower", "vase", "bouquet", "fruit", "fruits", "apples"}, {("still", "life")}),
    "nude": ({"nude", "nudes", "bather", "bathers"}, set()),
    "cityscape": ({"street", "streets", "paris", "venice", "london", "city", "bridge", "boulevard",
                   "church", "cathedral"}, set()),
    "religious": ({"christ", "madonna", "crucifixion", "annunciation", "virgin", "jesus", "angel",
                   "angels"}, set()),
    "abstract": ({"untitled", "composition", "abstract", "abstraction"}, set()),
}
SUBJ_NAMES = list(SUBJECTS)
YEAR_RE = re.compile(r"(?:^|-)(1[6-9]\d\d|20[0-2]\d)(?:-\d{1,2})?(?:\(\d+\))?$")
YEAR_MIN = 1750                     # earlier numbers in titles are depicted events ("...-in-1639"), not dates
PERIOD_COLS, SUBJECT_COLS = [0, 1, 2], list(range(3, 3 + len(SUBJECTS)))

SPEC = [("none", "none", 0), ("artist128", "artist", 128), ("pca_matched", "pca", "match"),
        ("artist128_resid", "artist_resid", 128), ("pca_matched_resid", "pca", "match:artist_resid"),
        ("subject_period", "covdirs", 0)]
SETTINGS = [s[0] for s in SPEC]
READOUTS = ("linear", "knn10", "mlp")
MEASURES = ("overall", "balanced")


def parse_titles(files):
    n = len(files)
    years, subj = np.full(n, np.nan), np.full(n, -1, int)
    for i, f in enumerate(files):
        base = re.split(r"[\\/]", str(f))[-1].rsplit(".", 1)[0].lower()
        title = base.split("_", 1)[1] if "_" in base else ""
        m = YEAR_RE.search(title)
        if m and int(m.group(1)) >= YEAR_MIN:
            years[i] = float(m.group(1))
        toks = [t for t in title.split("-") if t]
        ts, bi = set(toks), set(zip(toks, toks[1:]))
        hits = [k for k, (words, bigrams) in enumerate(SUBJECTS.values()) if (ts & words) or (bi & bigrams)]
        if len(hits) == 1:
            subj[i] = hits[0]
    return years, subj


def covariates(years, subj, y, tr, n_cls):
    """Per-painting covariates for one fold; the year deviation uses the movement means of the training rows."""
    ym = np.full(n_cls, np.nan)
    for c in range(n_cls):
        s = tr[(y[tr] == c) & ~np.isnan(years[tr])]
        if len(s):
            ym[c] = years[s].mean()
    dev = years - ym[y]
    miss = np.isnan(dev)
    d0 = np.where(miss, 0.0, dev) / 10.0
    S = np.zeros((len(y), len(SUBJECTS)))
    S[subj >= 0, subj[subj >= 0]] = 1.0
    return np.column_stack([d0, d0 ** 2, miss.astype(float), S]).astype(np.float32), dev


class RemovalsCov(Removals):
    """Removals with an additional kind "artist_resid": artist directions after the covariates are regressed out."""

    def __init__(self, F, tr, art, y, seed, X):
        super().__init__(F, tr, art, y, seed)
        self.Xt = X[tr].astype(np.float64)

    def design(self):
        if "design" not in self._cache:
            Ft, yt = self.Ft, self.yt
            g = pd.factorize(pd.Series(self.at).astype(str) + "|" + pd.Series(yt).astype(str))[0]
            n_g = np.bincount(g).astype(np.float64)
            G = g.max() + 1
            sums = np.zeros((G, self.d))
            np.add.at(sums, g, Ft.astype(np.float64))
            xs = np.zeros((G, self.Xt.shape[1]))
            np.add.at(xs, g, self.Xt)
            g_mov = np.zeros(G, int)
            g_mov[g] = yt
            xmov = np.zeros((self.C, self.Xt.shape[1]))
            for c in np.unique(yt):
                xmov[c] = self.Xt[yt == c].mean(0)
            sw = np.sqrt(n_g)[:, None]
            M = sw * (sums / n_g[:, None] - self.mov_mean[g_mov].astype(np.float64))
            dx = xs / n_g[:, None] - xmov[g_mov]
            self._cache["design"] = (M, dx, sw, g_mov)
        return self._cache["design"]

    def covdirs(self):
        """Orthonormal basis of the row space of the least-squares coefficients (feature directions)."""
        if "covdirs" not in self._cache:
            M, dx, sw, _ = self.design()
            B = np.linalg.lstsq(sw * dx, M, rcond=None)[0]
            _, sv, Vt = np.linalg.svd(B, full_matrices=False)
            self._cache["covdirs"] = Vt[sv > sv.max() * 1e-8].T
        return self._cache["covdirs"]

    def _dirs(self, kind):
        if kind != "artist_resid":
            return super()._dirs(kind)
        key = "dirs_artist_resid"
        if key not in self._cache:
            M = self.design()[0]
            Q = self.covdirs()
            _, _, Vt = np.linalg.svd(M - (M @ Q) @ Q.T, full_matrices=False)
            self._cache[key] = Vt.T.astype(np.float32)
        return self._cache[key]

    def get(self, kind, r=0):
        if kind == "covdirs":
            Q = self.covdirs().astype(np.float32)
            return lambda X, Q=Q: X - (X @ Q) @ Q.T
        return super().get(kind, r)

    def explained(self, cols, U=None, dx=None):
        """Share of ||M||^2 (and of ||M U||^2) explained by a least-squares fit on the covariate columns."""
        M, dx0, sw, _ = self.design()
        Xs = sw * (dx0 if dx is None else dx)[:, cols]
        fit = Xs @ np.linalg.lstsq(Xs, M, rcond=None)[0]
        out = [float((fit ** 2).sum() / (M ** 2).sum())]
        if U is not None:
            U = U.astype(np.float64)
            out.append(float(((fit @ U) ** 2).sum() / ((M @ U) ** 2).sum()))
        return out

    def permuted(self, cols, n_perm, seed):
        M, dx, sw, g_mov = self.design()
        rng = np.random.default_rng(seed)
        vals = []
        for _ in range(n_perm):
            perm = np.arange(len(dx))
            for c in np.unique(g_mov):
                i = np.where(g_mov == c)[0]
                perm[i] = i[rng.permutation(len(i))]
            vals.append(self.explained(cols, dx=dx[perm])[0])
        return float(np.mean(vals)), float(np.percentile(vals, 95))


def ridge_reg_predict(Xtr, ttr, Xva, tva, Xte):
    """Ridge regression of one target; strength chosen by validation mean squared error."""
    r = Ridge(Xtr, ttr[:, None].astype(np.float32))
    grid = r.s.mean() * LAM_GRID
    mse = [float(((r.scores(Xva, g)[:, 0] - tva) ** 2).mean()) for g in grid]
    return r.scores(Xte, grid[int(np.argmin(mse))])[:, 0]


def run_model(F, artist, y, years, subj, sp, folds, nc, torch, dev_, topk, n_perm, t0):
    n = len(y)
    res = {f"{s}__{r}": np.full(n, np.nan, np.float32) for s in SETTINGS for r in READOUTS}
    res.update({f"{s}__subject": np.full(n, np.nan, np.float32) for s in SETTINGS})
    res.update({f"{s}__year_err": np.full(n, np.nan, np.float32) for s in SETTINGS})
    res["year_dev"] = np.full(n, np.nan, np.float32)
    rows = []
    ns = len(SUBJECTS)
    for fi, col in enumerate(folds, start=1):
        v = sp[col].to_numpy()
        tr, va, te = (np.where(v == s)[0] for s in ("train", "val", "test"))
        X, ydev = covariates(years, subj, y, tr, nc)
        rem = RemovalsCov(F, tr, artist, y, 42 + fi, X)
        funcs, rs, targets = build_settings(rem, SPEC)
        U_a, U_r = rem._dirs("artist")[:, :128], rem._dirs("artist_resid")[:, :128]
        allc = PERIOD_COLS + SUBJECT_COLS
        row = {"fold": fi, "removed_artist128_pct": 100 * targets["artist"],
               "removed_artist128_resid_pct": 100 * targets["artist_resid"],
               **{f"r_{k}": v_ for k, v_ in rs.items() if k not in ("none", "subject_period")},
               "subspace_overlap_pct": 100 * float(((U_a.T @ U_r) ** 2).sum()) / 128}
        for nm, cols in (("all", allc), ("subject", SUBJECT_COLS), ("period", PERIOD_COLS)):
            e_all, e_a = rem.explained(cols, U_a)
            row[f"explained_{nm}_pct"] = 100 * e_all
            row[f"explained_{nm}_in_artist128_pct"] = 100 * e_a
            pm, p95 = rem.permuted(cols, n_perm, seed=500 + fi)
            row[f"permuted_{nm}_mean_pct"], row[f"permuted_{nm}_p95_pct"] = 100 * pm, 100 * p95
        Q = rem.covdirs()
        row["covariate_directions"] = int(Q.shape[1])
        row["removed_subject_period_pct"] = 100 * rem.removed_share(Q)
        row["covariate_dirs_in_artist128_pct"] = 100 * float(((U_a.T @ Q) ** 2).sum()) / Q.shape[1]
        rows.append(row)

        lab_s = lambda idx: idx[subj[idx] >= 0]                   # noqa: E731
        lab_y = lambda idx: idx[~np.isnan(ydev[idx])]             # noqa: E731
        str_, sva, ste = lab_s(tr), lab_s(va), lab_s(te)
        ytr_, yva_, yte_ = lab_y(tr), lab_y(va), lab_y(te)
        res["year_dev"][yte_] = ydev[yte_]
        for si, s in enumerate(SETTINGS):
            g = funcs[s]
            Gtr, Gva, Gte = unit(g(F[tr])), unit(g(F[va])), unit(g(F[te]))
            yt = y[te]
            res[f"{s}__linear"][te] = ridge_select_predict(Gtr, y[tr], Gva, y[va], Gte, nc) == yt
            res[f"{s}__knn10"][te] = knn_vote(tr[topk(Gte, Gtr, 10)], y, nc) == yt
            p, _ = torch_predict(torch, Gtr, y[tr], Gva, y[va], Gte, nc, seed=11000 * fi + si, device=dev_)
            res[f"{s}__mlp"][te] = p == yt
            if len(str_) and len(sva) and len(ste):
                H = lambda idx: unit(g(F[idx]))                   # noqa: E731
                ps = ridge_select_predict(H(str_), subj[str_], H(sva), subj[sva], H(ste), ns)
                res[f"{s}__subject"][ste] = ps == subj[ste]
            if len(ytr_) and len(yva_) and len(yte_):
                H = lambda idx: unit(g(F[idx]))                   # noqa: E731
                py = ridge_reg_predict(H(ytr_), ydev[ytr_], H(yva_), ydev[yva_], H(yte_))
                res[f"{s}__year_err"][yte_] = py - ydev[yte_]
        line = "  ".join(f"{s} " + "/".join(f"{100 * np.nanmean(res[f'{s}__{r}'][te]):.0f}" for r in READOUTS)
                         for s in SETTINGS)
        print(f"    fold {fi:2d}: explained {row['explained_all_pct']:.1f}% (perm. {row['permuted_all_mean_pct']:.1f}%)"
              f"  lin/10NN/MLP  {line}  ({time.time() - t0:.0f} s)", flush=True)
    return res, {"explained": rows}


def movement_contrasts():
    C = []
    for w, a_, p_ in (("paper", "artist128", "pca_matched"), ("resid", "artist128_resid", "pca_matched_resid")):
        D = {r: {(a_, r): 1, (p_, r): -1} for r in READOUTS}
        for r in READOUTS:
            C.append((f"D_{r}", f"{a_} - {p_}, {r}", D[r], "component", w))
        for name, x, z in (("I1", "linear", "knn10"), ("I2", "linear", "mlp")):
            coef = dict(D[x])
            for k, v in D[z].items():
                coef[k] = coef.get(k, 0) - v
            C.append((name, f"D_{x} - D_{z} (D = {a_} - {p_})", coef,
                      "primary" if w == "resid" else "interaction", w))
    for r in READOUTS:
        C.append((f"E_{r}", f"artist128_resid - artist128, {r}", {("artist128_resid", r): 1, ("artist128", r): -1},
                  "component", "resid_vs_paper"))
    return C


PROBE_CONTRASTS = [("artist128 - none", {"artist128": 1, "none": -1}),
                   ("pca_matched - none", {"pca_matched": 1, "none": -1}),
                   ("artist128 - pca_matched", {"artist128": 1, "pca_matched": -1}),
                   ("artist128_resid - none", {"artist128_resid": 1, "none": -1}),
                   ("artist128_resid - pca_matched_resid", {"artist128_resid": 1, "pca_matched_resid": -1}),
                   ("artist128_resid - artist128", {"artist128_resid": 1, "artist128": -1})]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("ARTEMIS_ROOT", "."))
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--perm", type=int, default=20)
    ap.add_argument("--encoders", nargs="*")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--stop-after", type=float, default=0, help="minutes; for job chains (exit code 3)")
    ap.add_argument("--pilot", action="store_true")
    a = ap.parse_args()
    torch = torch_or_exit(a.threads)
    dev_ = pick_device(torch, a.gpu)
    root = Path(a.root).resolve()
    topk = TopK(a.gpu)
    meta, files, artist, movs, y = load_meta(root)
    nc = len(movs)
    sp = load_splits(root, files)
    years, subj = parse_titles(files)
    folds = [f"kfold_{i:02d}" for i in range(1, 11)]
    todo = [e for e in ENCODERS if not a.encoders or e[1] in a.encoders]
    sfx = "_pilot" if a.pilot else ""
    if a.pilot:
        if not a.encoders:
            todo = [e for e in ENCODERS if e[1] in ("dinov2_vitl14", "siglip2_so400m")]
        folds, a.boot, a.perm = folds[:2], 300, 5
    out = root / "results" / "interpretability"
    ck = out / "rev_ckpt"

    lab = [{"label": "paintings", "count": len(y), "share_pct": 100.0, "artists": int(len(np.unique(artist)))},
           {"label": "with year", "count": int((~np.isnan(years)).sum()), "share_pct": 100 * float((~np.isnan(years)).mean()),
            "artists": int(len(np.unique(artist[~np.isnan(years)])))},
           {"label": "with subject", "count": int((subj >= 0).sum()), "share_pct": 100 * float((subj >= 0).mean()),
            "artists": int(len(np.unique(artist[subj >= 0])))}]
    for k, nm in enumerate(SUBJ_NAMES):
        s = subj == k
        lab.append({"label": f"subject: {nm}", "count": int(s.sum()), "share_pct": 100 * float(s.mean()),
                    "artists": int(len(np.unique(artist[s])))})
    print(f"{len(meta):,} paintings; with a year {lab[1]['count']:,} ({lab[1]['share_pct']:.0f}%), with a subject "
          f"{lab[2]['count']:,} ({lab[2]['share_pct']:.0f}%); {len(todo)} models, {len(folds)} folds", flush=True)

    t_start = time.time()
    tb = TimeBudget(a.stop_after)
    results = {}
    for name, tag in todo:
        path = ck / f"interp19_{tag}{sfx}.npz"
        got = None if a.fresh else ckpt_load(path)
        if got is not None:
            print(f"  {name:22s} from checkpoint", flush=True)
            results[tag] = (name, got[0], got[1])
            continue
        F = load_features(root, tag, files)
        if F is None:
            print(f"  {name:22s} features not found, skipped", flush=True)
            continue
        print(f"  {name:22s} dim {F.shape[1]}", flush=True)
        tb.before()
        t0 = time.time()
        res, info = run_model(F, artist, y, years, subj, sp, folds, nc, torch, dev_, topk, a.perm, t0)
        info["minutes"] = round((time.time() - t0) / 60, 1)
        ckpt_save(path, res, info)
        tb.after()
        results[tag] = (name, res, info)
        del F
    tb.before_summary()
    if not results:
        sys.exit("No features found.")

    acc_rows, con_rows, exp_rows, prb_rows, pcon_rows = [], [], [], [], []
    for tag, (name, res, info) in results.items():
        done = ~np.isnan(res["none__linear"])
        R = {(s, r): res[f"{s}__{r}"] for s in SETTINGS for r in READOUTS}
        pt, bd = measure_table(R, done, artist, y, nc, a.boot, MEASURES)
        acc_rows += accuracy_rows(pt, bd, list(R), MEASURES, {"encoder": name})
        for cname, formula, coef, fam, w in movement_contrasts():
            con_rows += contrast_rows(pt, bd, [(cname, formula, coef, fam)], MEASURES, a.boot,
                                      {"encoder": name, "directions": w})
        exp_rows += [{"encoder": name, **r} for r in info["explained"]]
        # subject probe
        ds = ~np.isnan(res["none__subject"])
        Rs = {(s, "subject"): res[f"{s}__subject"] for s in SETTINGS}
        pts, bds = measure_table(Rs, ds, artist, np.where(subj >= 0, subj, 0), len(SUBJECTS), a.boot, MEASURES)
        # year probe (mean absolute error in years)
        dy = ~np.isnan(res["none__year_err"])
        W, gi = boot_weights(artist[dy], a.boot)
        dv = res["year_dev"][dy].astype(float)
        for s in SETTINGS:
            e = res[f"{s}__year_err"][dy].astype(float)
            pts[((s, "year"), "mae")] = float(np.abs(e).mean())
            bds[((s, "year"), "mae")] = boot_mean(np.abs(e), W, gi) / 100
        for s in SETTINGS:
            e = res[f"{s}__year_err"][dy].astype(float)
            row = {"encoder": name, "setting": s, "subject_paintings": int(ds.sum()), "year_paintings": int(dy.sum())}
            for m in MEASURES:
                row[f"subject_{m}"] = pts[((s, "subject"), m)]
                lo, hi = np.percentile(bds[((s, "subject"), m)], [2.5, 97.5])
                row[f"subject_{m}_lo"], row[f"subject_{m}_hi"] = lo, hi
            row["year_mae"] = pts[((s, "year"), "mae")]
            row["year_mae_lo"], row["year_mae_hi"] = np.percentile(bds[((s, "year"), "mae")], [2.5, 97.5])
            row["year_r2_pct"] = 100 * (1 - (e ** 2).sum() / (dv ** 2).sum())
            prb_rows.append(row)
        for cname, cf in PROBE_CONTRASTS:
            for probe, meas in (("subject", MEASURES), ("year", ("mae",))):
                coef = {(s, probe): c for s, c in cf.items()}
                for r_ in contrast_rows(pts, bds, [(cname, cname, coef, "probe")], meas, a.boot,
                                        {"encoder": name, "probe": probe}):
                    pcon_rows.append(r_)
    con = add_holm(pd.DataFrame(con_rows), ["contrast", "directions", "measure"])
    con.loc[con["family"] == "component", "p_holm"] = np.nan
    pcon = add_holm(pd.DataFrame(pcon_rows), ["probe", "contrast", "measure"])
    exp = pd.DataFrame(exp_rows)
    exp_mean = exp.drop(columns="fold").groupby("encoder", sort=False).mean().reset_index()

    out.mkdir(parents=True, exist_ok=True)
    stem = "interp19_artist_specificity" + sfx
    with excel_writer(out / f"{stem}.xlsx") as w:
        pd.DataFrame(lab).round(2).to_excel(w, sheet_name="labels", index=False)
        exp.round(3).to_excel(w, sheet_name="explained", index=False)
        exp_mean.round(3).to_excel(w, sheet_name="explained_mean", index=False)
        pd.DataFrame(acc_rows).round(3).to_excel(w, sheet_name="accuracy", index=False)
        con.round(4).to_excel(w, sheet_name="contrasts", index=False)
        pd.DataFrame(prb_rows).round(3).to_excel(w, sheet_name="probes", index=False)
        pcon.round(4).to_excel(w, sheet_name="probe_contrasts", index=False)
        pd.Series({"bootstrap": a.boot, "bootstrap_unit": "artist (paired)", "permutations": a.perm, "seed": 42,
                   "folds": len(folds), "settings": ", ".join(SETTINGS),
                   "year": "four-digit year 1750-2029 at the end of the title part of the file name; deviation from "
                           "the movement mean of the fold's training paintings",
                   "subject": "; ".join(f"{k}: {', '.join(sorted(v[0]) + [' '.join(b) for b in v[1]])}"
                                        for k, v in SUBJECTS.items()) + " (exactly one category must match)",
                   "covariates": "year deviation (decades), its square, missing-year indicator, 7 subject indicators",
                   "artist128_resid": "top 128 right singular vectors of the Equation (3) matrix after weighted least "
                                      "squares on the group covariate deviations",
                   "explained": "share of the weighted between-artist scatter (trace) fitted by the covariates; "
                                "permuted = covariate rows permuted between groups of the same movement",
                   "primary": "I1 and I2 with the _resid directions, overall accuracy; Holm over models",
                   "holm": "over models within contrast x directions x measure (components without Holm); probes "
                           "within probe x contrast x measure",
                   "device": dev_, "minutes_this_run": round((time.time() - t_start) / 60, 1)}).to_frame(
            "value").to_excel(w, sheet_name="settings")
    np.savez_compressed(out / f"interp19_correct{sfx}.npz", years=years, subject=subj,
                        **{f"{tag}__{k}": v for tag, (_, res, _) in results.items() for k, v in res.items()})
    print(f"\nWritten: {out / (stem + '.xlsx')}  ({(time.time() - t_start) / 60:.1f} min)")
    print(f"  explained by subject and period: {exp_mean['explained_all_pct'].min():.1f} to "
          f"{exp_mean['explained_all_pct'].max():.1f}% (permuted {exp_mean['permuted_all_mean_pct'].min():.1f} to "
          f"{exp_mean['permuted_all_mean_pct'].max():.1f}%); overlap of the 128 directions "
          f"{exp_mean['subspace_overlap_pct'].min():.1f} to {exp_mean['subspace_overlap_pct'].max():.1f}%")
    for w_ in ("paper", "resid"):
        for cname in ("I1", "I2"):
            g = con[(con.contrast == cname) & (con.directions == w_) & (con.measure == "overall")]
            print(f"  {w_:5s} {cname} ({g.formula.iloc[0]}): {g.estimate.min():6.1f} to {g.estimate.max():6.1f};"
                  f" Holm p < 0.05 in {int((g.p_holm < 0.05).sum())}/{len(g)}")


if __name__ == "__main__":
    main()
