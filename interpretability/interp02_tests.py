"""Interpretability study, step 1b: statistical tests for the nearest-neighbour analysis (no training, CPU only).

Part A  Paired differences between encoders
        Artist-disjoint 10-NN accuracy (all other artists may be neighbours, the painting's own artist never).
        For every pair of encoders, the difference with a 95% CI and a two-sided p-value from a paired
        cluster bootstrap (the same resampled artists for both encoders); Holm correction over all pairs.
Part B  Nearest neighbours on the paper's 10 artist-disjoint folds
        In each fold, the test paintings get their 10 nearest neighbours from the training paintings of that
        fold only (the validation artists are left out, as for the classifier). The 10 fold accuracies are
        compared with the 10 fold accuracies of the trained classifier of the paper (results/cv workbooks)
        with the Nadeau-Bengio corrected paired t-test; Holm correction over the encoders.

Input  (ARTEMIS folder)
  data/metadata/image_list.csv.gz
  splits/splits_artist_disjoint_L20.csv.gz           (from the artemis-wikiart repository, folder splits/)
  cache/embeddings/gpu/wikiart_<model>_full.npy + _index.parquet, cache/embeddings/embeddings.npy (ResNet50)
  results/cv/classification_cv_results_full_artist_disjoint_L20[_<model>-full].xlsx
Output
  results/interpretability/interp02_tests.xlsx                 sheets: pairwise, kfold_tests, kfold_folds, settings
  results/interpretability/interp02_knn_correct.npz            per-painting results (for later analyses)

Usage (from the ARTEMIS folder):
    python interpretability/interp02_tests.py --pilot      # 2 encoders, 2 folds: about 2 minutes
    python interpretability/interp02_tests.py              # all encoders found: about 30-40 minutes
"""
import argparse
import itertools
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from interp01_neighbours import ENCODERS, load_features, neighbours, knn_vote  # noqa: E402


def topk_from(Fq, Fr, k, chunk=1024):
    """k nearest reference rows (indices into Fr) for every query row."""
    out = np.empty((Fq.shape[0], k), dtype=np.int32)
    for s in range(0, Fq.shape[0], chunk):
        S = Fq[s:s + chunk] @ Fr.T
        part = np.argpartition(-S, k, axis=1)[:, :k]
        order = np.argsort(-np.take_along_axis(S, part, axis=1), axis=1)
        out[s:s + chunk] = np.take_along_axis(part, order, axis=1)
    return out


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


def nadeau_bengio(d, ratio):
    """Corrected resampled t-test (Nadeau and Bengio 2003): d = per-fold differences, ratio = n_test/n_train."""
    from scipy import stats
    k = len(d)
    m, s2 = d.mean(), d.var(ddof=1)
    se = np.sqrt((1.0 / k + ratio) * s2)
    t = m / se if se > 0 else np.inf
    p = 2 * stats.t.sf(abs(t), k - 1)
    h = stats.t.ppf(0.975, k - 1) * se
    return m, m - h, m + h, t, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("ARTEMIS_ROOT", "."))
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--pilot", action="store_true")
    a = ap.parse_args()
    root = Path(a.root).resolve()

    meta = pd.read_csv(root / "data" / "metadata" / "image_list.csv.gz")
    sp_path = root / "splits" / "splits_artist_disjoint_L20.csv.gz"
    if not sp_path.exists():
        sys.exit(f"Split file not found: {sp_path}\nCopy splits_artist_disjoint_L20.csv.gz from the artemis-wikiart "
                 f"repository (folder splits) into a folder 'splits' in the ARTEMIS folder.")
    sp = pd.read_csv(sp_path).set_index("filename").reindex(meta["filename"])
    if sp["kfold_01"].isna().any():
        sys.exit("The split file does not match image_list.csv.gz.")
    files = meta["filename"].astype(str).to_numpy()
    artist = pd.factorize(meta["artist"])[0]
    movs = sorted(meta["movement"].unique())
    y = meta["movement"].map({m: i for i, m in enumerate(movs)}).to_numpy()
    folds = [f"kfold_{i:02d}" for i in range(1, 11)]
    todo = ENCODERS
    if a.pilot:
        todo = [e for e in ENCODERS if e[1] in ("dinov2_vitl14", "clip_vitl14")]
        folds = folds[:2]
        a.boot = 300
    print(f"{len(meta):,} paintings, {artist.max() + 1} artists, k = {a.k}, bootstrap {a.boot}", flush=True)

    fair, fold_rows, names = {}, [], []
    for name, tag in todo:
        t0 = time.time()
        F = load_features(root, tag, files)
        if F is None:
            print(f"  {name:22s} features not found, skipped", flush=True)
            continue
        names.append(name)
        # Part A: all other artists may be neighbours
        nb = neighbours(F, artist, a.k, exclude_artist=True)
        fair[name] = (knn_vote(nb, y, len(movs)) == y).astype(np.float32)
        # Part B: the paper's folds, neighbours from the training paintings only
        wb = root / "results" / "cv" / ("classification_cv_results_full_artist_disjoint_L20.xlsx" if tag == "resnet50"
                                        else f"classification_cv_results_full_artist_disjoint_L20_{tag}-full.xlsx")
        if not wb.exists():      # look for the workbook anywhere under the ARTEMIS folder (e.g. the repository copy)
            hits = sorted(root.rglob(wb.name))
            wb = hits[0] if hits else wb
        mlp = None
        if wb.exists():
            print(f"    classifier results: {wb.relative_to(root)}", flush=True)
            fo = pd.read_excel(wb, sheet_name="Folds")
            fo = fo[fo["scheme"] == "kfold"].set_index("split")
            mlp = fo
        else:
            print(f"    classifier results not found: {wb.name}", flush=True)
        for fi, col in enumerate(folds, start=1):
            v = sp[col].to_numpy()
            tr, va, te = (np.where(v == s)[0] for s in ("train", "val", "test"))
            nbf = topk_from(F[te], F[tr], a.k)
            pred = knn_vote(tr[nbf], y, len(movs))     # neighbour indices back to the full index
            trv = np.concatenate([tr, va])
            pred2 = knn_vote(trv[topk_from(F[te], F[trv], a.k)], y, len(movs))
            fold_rows.append({"encoder": name, "fold": fi, "n_train": len(tr), "n_val": len(va), "n_test": len(te),
                              "knn_acc": 100 * (pred == y[te]).mean(),
                              "knn_acc_train_val": 100 * (pred2 == y[te]).mean(),
                              "mlp_acc": 100 * mlp.loc[fi, "accuracy"] if mlp is not None and fi in mlp.index else np.nan})
        fr = pd.DataFrame([r for r in fold_rows if r["encoder"] == name])
        print(f"  {name:22s} artist-disjoint 10-NN {100 * fair[name].mean():5.1f}%   folds: 10-NN "
              f"{fr.knn_acc.mean():5.1f}%  classifier {fr.mlp_acc.mean():5.1f}%  ({time.time() - t0:.0f} s)", flush=True)
        del F

    if not names:
        sys.exit("No features found.")
    # Part A: paired cluster bootstrap
    a_codes, ai = np.unique(artist, return_inverse=True)
    cnt = np.bincount(ai).astype(float)
    sums = {n: np.bincount(ai, weights=fair[n]) for n in names}
    rng = np.random.default_rng(42)
    m = len(a_codes)
    W = np.zeros((a.boot, m))
    for b in range(a.boot):
        np.add.at(W[b], rng.integers(0, m, m), 1.0)
    den = W @ cnt
    boot = {n: 100 * (W @ sums[n]) / den for n in names}
    pw = []
    for x, z in itertools.combinations(names, 2):
        d = boot[x] - boot[z]
        est = 100 * (fair[x].mean() - fair[z].mean())
        p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()) + 1.0 / a.boot)
        pw.append({"encoder_A": x, "encoder_B": z, "acc_A": 100 * fair[x].mean(), "acc_B": 100 * fair[z].mean(),
                   "diff_A_minus_B": est, "ci_lo": np.percentile(d, 2.5), "ci_hi": np.percentile(d, 97.5), "p": p})
    pw = pd.DataFrame(pw)
    pw["p_holm"] = holm(pw["p"])
    # Part B: Nadeau-Bengio, classifier minus 10-NN
    fdf = pd.DataFrame(fold_rows)
    kt = []
    for n in names:
        g = fdf[fdf.encoder == n].dropna(subset=["mlp_acc"])
        if len(g) < 2:
            continue
        ratio = (g.n_test / (g.n_train + g.n_val)).mean()   # as in the paper
        mdiff, lo, hi, t, p = nadeau_bengio((g.mlp_acc - g.knn_acc).to_numpy(), ratio)
        kt.append({"encoder": n, "knn_mean": g.knn_acc.mean(), "mlp_mean": g.mlp_acc.mean(),
                   "mlp_minus_knn": mdiff, "nb_ci_lo": lo, "nb_ci_hi": hi, "t": t, "p": p})
    kt = pd.DataFrame(kt)
    if len(kt):
        kt["p_holm"] = holm(kt["p"])

    out = root / "results" / "interpretability"
    out.mkdir(parents=True, exist_ok=True)
    stem = "interp02_tests" + ("_pilot" if a.pilot else "")
    with pd.ExcelWriter(out / f"{stem}.xlsx") as w:
        pw.round(4).to_excel(w, sheet_name="pairwise", index=False)
        kt.round(4).to_excel(w, sheet_name="kfold_tests", index=False)
        fdf.round(3).to_excel(w, sheet_name="kfold_folds", index=False)
        pd.DataFrame([{"paintings": len(meta), "k": a.k, "bootstrap": a.boot, "bootstrap_unit": "artist (paired)",
                       "seed": 42, "folds": len(folds), "reference_set_in_folds": "training paintings (validation excluded)",
                       "test_B": "Nadeau-Bengio corrected paired t-test, classifier minus 10-NN",
                       "multiple_testing": "Holm"}]).to_excel(w, sheet_name="settings", index=False)
    np.savez_compressed(out / f"{stem.replace('tests', 'knn_correct')}.npz", **{n: fair[n] for n in names},
                        filenames=files)
    print(f"written: {out / (stem + '.xlsx')}")


if __name__ == "__main__":
    main()
