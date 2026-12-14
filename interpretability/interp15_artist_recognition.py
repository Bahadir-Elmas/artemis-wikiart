"""Revision analysis A (reviewers 1 and 2, academic editor): how much ARTIST information does each removal take away?

Author: Bahadır Elmas

Artist recognition is measured before and after every removal, with three independent readouts:
  linear  ridge on one-hot artist targets (strength chosen on an inner 20% split, refit on all training paintings;
          the artist probe of interp03 Part A)
  10-NN   vote of the 10 nearest training paintings (cosine)
  MLP     the MLP of interp11 (512 ReLU units, early stopping on an inner 20% split)
Removals (learned on training paintings only, exactly as for the movement results of the paper)
  none, artist 128, pca matched (top-r PCA directions with the variance of artist 128), pca 128 (same number of
  directions), shuffled 128 (artist directions estimated after shuffling the artist labels within each movement),
  wmpca matched (top-r directions of the movement-centred features, variance matched), movement LEACE

Part U (primary): UNSEEN artists, the setting of the paper. On each of the 10 artist-disjoint folds the removals
  are learned on the training paintings; the artists of the TEST paintings (only artists with at least
  --min-test paintings) are then recognised among themselves: the paintings of every test artist are split at random
  into two halves; readouts are trained on one half and tested on the other, and vice versa, so every selected
  painting is predicted once. This measures how much artist information of artists never seen by the removal is
  still accessible, which is what the same-artist neighbour share of the paper (Table 4) refers to.
Part S (secondary): SEEN artists. Artists with at least 20 paintings, 5-fold cross-validation stratified by artist
  (as interp03 Part A); the removals are learned on the training paintings of the same artists. Without removal the
  linear result reproduces the artist probe of interp03 (Table A2 of the paper).

Measures: accuracy and artist-balanced accuracy (mean over artists of the per-artist accuracy). 95% CIs and paired
p-values from the artist-level cluster bootstrap (B = 10,000). Contrasts for every readout: each removal minus none,
and artist 128 minus each control. Holm over the 10 models within part x readout x contrast x measure; primary
family: Part U, overall accuracy, "artist128 - none" and "artist128 - pca_matched".

Output  results/interpretability/interp15_artist_recognition.xlsx   sheets accuracy, contrasts, artists, removed,
        settings;  results/interpretability/interp15_correct.npz   per-painting results
        results/interpretability/rev_ckpt/   one checkpoint per model and part (a stopped run continues from there)
Usage (Anaconda Prompt, artemis-gpu environment, from the repository folder):
    python interpretability/interp15_artist_recognition.py --pilot      # 2 models, 2 folds: a test run
    python interpretability/interp15_artist_recognition.py              # all models (about 4 hours on the CPU)
Options: --parts U S   --readouts linear knn10 mlp   --gpu   --threads N   --fresh (ignore checkpoints)
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from interp_rev_common import (ENCODERS, TopK, load_features, load_meta, load_splits, Removals,  # noqa: E402
                               build_settings, unit, ridge_refit_predict, knn_predict, torch_predict,
                               measure_table, contrast_rows, add_holm, accuracy_rows, ckpt_load, ckpt_save, TimeBudget,
                               torch_or_exit, pick_device, excel_writer)

SPEC = [("none", "none", 0), ("artist128", "artist", 128), ("pca_matched", "pca", "match"),
        ("pca128", "pca", 128), ("shuffled128", "shuffle", 128), ("wmpca_matched", "wmpca", "match"),
        ("leace", "leace", 0)]
SETTINGS = [s[0] for s in SPEC]
CONTROLS = ("pca_matched", "pca128", "shuffled128", "wmpca_matched")
MEASURES = ("overall", "artist_macro")


def run_readouts(torch, dev, topk, Gtr, ltr, Gte, n_cls, readouts, seed):
    from sklearn.model_selection import train_test_split
    out = {}
    if "linear" in readouts:
        out["linear"] = ridge_refit_predict(Gtr, ltr, Gte, n_cls)
    if "knn10" in readouts:
        out["knn10"] = knn_predict(topk, Gte, Gtr, ltr, n_cls)
    if "mlp" in readouts:
        itr, iva = train_test_split(np.arange(len(ltr)), test_size=0.2, stratify=ltr, random_state=42)
        out["mlp"], _ = torch_predict(torch, Gtr[itr], ltr[itr], Gtr[iva], ltr[iva], Gte, n_cls, seed, device=dev)
    return out


def part_unseen(F, artist, y, sp, folds, min_test, readouts, torch, dev, topk, t0):
    n = len(y)
    res = {f"{s}__{r}": np.full(n, np.nan, np.float32) for s in SETTINGS for r in readouts}
    info = {"folds": []}
    for fi, col in enumerate(folds, start=1):
        v = sp[col].to_numpy()
        tr, te = np.where(v == "train")[0], np.where(v == "test")[0]
        rem = Removals(F, tr, artist, y, seed=42 + fi)
        funcs, rs, targets = build_settings(rem, SPEC)
        cnt = np.bincount(artist[te], minlength=artist.max() + 1)
        sel = te[cnt[artist[te]] >= min_test]
        lab = pd.factorize(artist[sel])[0]
        n_a = int(lab.max()) + 1
        rng = np.random.default_rng(42 + fi)
        half = np.zeros(len(sel), int)
        for a_ in range(n_a):
            idx = np.where(lab == a_)[0]
            idx = idx[rng.permutation(len(idx))]
            half[idx[len(idx) // 2:]] = 1
        for si, s in enumerate(SETTINGS):
            G = unit(funcs[s](F[sel]))
            for h in (0, 1):
                trn, tst = np.where(half == h)[0], np.where(half != h)[0]
                pr = run_readouts(torch, dev, topk, G[trn], lab[trn], G[tst], n_a, readouts,
                                  seed=10000 * fi + 100 * si + h)
                for r, p in pr.items():
                    res[f"{s}__{r}"][sel[tst]] = (p == lab[tst])
        info["folds"].append({"fold": fi, "test_artists": n_a, "paintings": int(len(sel)),
                              "removed_artist128_pct": 100 * targets["artist"],
                              **{f"r_{k}": v_ for k, v_ in rs.items() if k != "none"}})
        line = "  ".join(f"{s} {100 * np.nanmean(res[f'{s}__{readouts[0]}'][sel]):.1f}" for s in SETTINGS)
        print(f"    U fold {fi:2d}: {n_a} test artists, {len(sel)} paintings; {readouts[0]}: {line} "
              f"({time.time() - t0:.0f} s)", flush=True)
    return res, info


def part_seen(F, artist, y, min_works, n_splits, readouts, torch, dev, topk, t0, pilot):
    from sklearn.model_selection import StratifiedKFold
    n = len(y)
    res = {f"{s}__{r}": np.full(n, np.nan, np.float32) for s in SETTINGS for r in readouts}
    cnt = np.bincount(artist)
    selA = np.where(cnt[artist] >= min_works)[0]
    artA = pd.factorize(artist[selA])[0]
    n_a = int(artA.max()) + 1
    FS, yS = F[selA], y[selA]
    info = {"folds": [], "artists": n_a, "paintings": int(len(selA))}
    for k, (trS, teS) in enumerate(StratifiedKFold(n_splits, shuffle=True, random_state=42).split(FS, artA)):
        if pilot and k >= 2:
            break
        rem = Removals(FS, trS, artA, yS, seed=100 + k)
        funcs, rs, targets = build_settings(rem, SPEC)
        for si, s in enumerate(SETTINGS):
            g = funcs[s]
            Gtr, Gte = unit(g(FS[trS])), unit(g(FS[teS]))
            pr = run_readouts(torch, dev, topk, Gtr, artA[trS], Gte, n_a, readouts, seed=20000 * (k + 1) + 100 * si)
            for r, p in pr.items():
                res[f"{s}__{r}"][selA[teS]] = (p == artA[teS])
        info["folds"].append({"fold": k + 1, "removed_artist128_pct": 100 * targets["artist"],
                              **{f"r_{kk}": v_ for kk, v_ in rs.items() if kk != "none"}})
        line = "  ".join(f"{s} {100 * np.nanmean(res[f'{s}__{readouts[0]}'][selA[teS]]):.1f}" for s in SETTINGS)
        print(f"    S fold {k + 1}: {n_a} artists; {readouts[0]}: {line} ({time.time() - t0:.0f} s)", flush=True)
    return res, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("ARTEMIS_ROOT", "."))
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--parts", nargs="*", default=["U", "S"])
    ap.add_argument("--readouts", nargs="*", default=["linear", "knn10", "mlp"])
    ap.add_argument("--min-test", type=int, default=10, help="Part U: least paintings of a test artist")
    ap.add_argument("--min-works", type=int, default=20, help="Part S: least paintings of an artist")
    ap.add_argument("--encoders", nargs="*")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--stop-after", type=float, default=0, help="minutes; for job chains (exit code 3)")
    ap.add_argument("--pilot", action="store_true")
    a = ap.parse_args()
    torch = torch_or_exit(a.threads) if "mlp" in a.readouts else None
    dev = pick_device(torch, a.gpu) if torch is not None else "cpu"
    root = Path(a.root).resolve()
    topk = TopK(a.gpu)
    meta, files, artist, movs, y = load_meta(root)
    sp = load_splits(root, files)
    folds = [f"kfold_{i:02d}" for i in range(1, 11)]
    todo = [e for e in ENCODERS if not a.encoders or e[1] in a.encoders]
    sfx = "_pilot" if a.pilot else ""
    if a.pilot:
        if not a.encoders:
            todo = [e for e in ENCODERS if e[1] in ("dinov2_vitl14", "siglip2_so400m")]
        folds, a.boot = folds[:2], 300
    out = root / "results" / "interpretability"
    ck = out / "rev_ckpt"
    readouts = list(a.readouts)
    print(f"{len(meta):,} paintings, {len(todo)} models, parts {' '.join(a.parts)}, readouts {' '.join(readouts)}",
          flush=True)

    t_start = time.time()
    tb = TimeBudget(a.stop_after)
    results = {}                                   # (part, tag) -> (name, res, info)
    for name, tag in todo:
        F = None
        for part in a.parts:
            path = ck / f"interp15_{part}_{tag}{sfx}.npz"
            got = None if a.fresh else ckpt_load(path)
            if got is not None and all(f"{s}__{r}" in got[0] for s in SETTINGS for r in readouts):
                print(f"  {name:22s} part {part}: from checkpoint", flush=True)
                results[(part, tag)] = (name, got[0], got[1])
                continue
            if F is None:
                F = load_features(root, tag, files)
                if F is None:
                    print(f"  {name:22s} features not found, skipped", flush=True)
                    break
                print(f"  {name:22s} dim {F.shape[1]}", flush=True)
            tb.before()
            t0 = time.time()
            if part == "U":
                res, info = part_unseen(F, artist, y, sp, folds, a.min_test, readouts, torch, dev, topk, t0)
            else:
                res, info = part_seen(F, artist, y, a.min_works, 5, readouts, torch, dev, topk, t0, a.pilot)
            info["minutes"] = round((time.time() - t0) / 60, 1)
            ckpt_save(path, res, info)
            tb.after()
            results[(part, tag)] = (name, res, info)
        del F

    tb.before_summary()
    if not results:
        sys.exit("No features found.")
    acc_rows, con_rows, art_rows, rem_rows = [], [], [], []
    for (part, tag), (name, res, info) in results.items():
        done = ~np.isnan(res[f"none__{readouts[0]}"])
        R = {(s, r): res[f"{s}__{r}"] for s in SETTINGS for r in readouts}
        pt, bd = measure_table(R, done, artist, y, len(movs), a.boot, MEASURES)
        acc_rows += accuracy_rows(pt, bd, list(R), MEASURES, {"part": part, "encoder": name})
        for r in readouts:
            cons = [(f"{s} - none", f"{s} minus none, {r}", {(s, r): 1, ("none", r): -1},
                     "primary" if (part == "U" and s == "artist128") else "exploratory")
                    for s in SETTINGS if s != "none"]
            cons += [(f"artist128 - {c}", f"artist128 minus {c}, {r}", {("artist128", r): 1, (c, r): -1},
                      "primary" if (part == "U" and c == "pca_matched") else "exploratory") for c in CONTROLS]
            rows = contrast_rows(pt, bd, cons, MEASURES, a.boot, {"part": part, "encoder": name, "readout": r})
            for row in rows:
                if row["measure"] != "overall":
                    row["family"] = "exploratory"
            con_rows += rows
        if part == "U":
            for fr in info["folds"]:
                art_rows.append({"encoder": name, **fr})
        else:
            art_rows.append({"encoder": name, "part": "S", "artists": info["artists"], "paintings": info["paintings"]})
        for fr in info["folds"]:
            rem_rows.append({"part": part, "encoder": name, **fr})
    con = add_holm(pd.DataFrame(con_rows), ["part", "readout", "contrast", "measure"])
    acc = pd.DataFrame(acc_rows)

    out.mkdir(parents=True, exist_ok=True)
    stem = "interp15_artist_recognition" + sfx
    with excel_writer(out / f"{stem}.xlsx") as w:
        acc.round(3).to_excel(w, sheet_name="accuracy", index=False)
        con.round(4).to_excel(w, sheet_name="contrasts", index=False)
        pd.DataFrame(art_rows).round(3).to_excel(w, sheet_name="artists", index=False)
        pd.DataFrame(rem_rows).round(3).to_excel(w, sheet_name="removed", index=False)
        pd.Series({"bootstrap": a.boot, "bootstrap_unit": "artist (paired over settings and readouts)", "seed": 42,
                   "part_U": f"unseen artists: removals learned on the training paintings of each artist-disjoint "
                             f"fold; test artists with >= {a.min_test} paintings recognised among themselves, "
                             f"two random halves per artist (train on one, test on the other, and vice versa)",
                   "part_S": f"seen artists: artists with >= {a.min_works} paintings, 5-fold stratified by artist; "
                             f"removals learned on the training paintings of the same artists",
                   "settings": ", ".join(SETTINGS),
                   "readouts": "linear = ridge (inner 20% split for the strength, refit); 10-NN; MLP (interp11, "
                               "early stopping on an inner 20% split)",
                   "measures": "overall accuracy; artist-balanced accuracy (mean over artists)",
                   "holm": "over models within part x readout x contrast x measure",
                   "primary": "part U, overall accuracy, artist128 - none and artist128 - pca_matched",
                   "folds_used": len(folds), "device": dev,
                   "minutes_this_run": round((time.time() - t_start) / 60, 1)}).to_frame("value").to_excel(
            w, sheet_name="settings")
    np.savez_compressed(out / f"interp15_correct{sfx}.npz",
                        **{f"{part}__{tag}__{k}": v for (part, tag), (_, res, _) in results.items()
                           for k, v in res.items()})
    print(f"\nWritten: {out / (stem + '.xlsx')}  ({(time.time() - t_start) / 60:.1f} min)")
    for part in a.parts:
        for r in readouts:
            g = acc[(acc.part == part) & (acc.readout == r)]
            if not len(g):
                continue
            piv = g.pivot(index="encoder", columns="setting", values="overall")[SETTINGS]
            print(f"  part {part}, {r}: artist accuracy (%) none {piv['none'].min():.1f}-{piv['none'].max():.1f}, "
                  f"artist 128 {piv['artist128'].min():.1f}-{piv['artist128'].max():.1f}, pca matched "
                  f"{piv['pca_matched'].min():.1f}-{piv['pca_matched'].max():.1f}")


if __name__ == "__main__":
    main()
