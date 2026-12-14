"""Revision analysis G (reviewer 2, point 5; the editor's "NGA dataset"): the readout interaction tested directly on
the National Gallery of Art (NGA) paintings, with overall and balanced accuracy.

Author: Bahadır Elmas

As interp12 (everything learned on WikiArt, applied unchanged to the NGA paintings; the validation artists of
kfold_01 for the ridge strength and early stopping, all other WikiArt paintings for training), with
  removals  none, artist 128, pca matched, movement LEACE (as in interp12), shuffled 128 and wmpca matched
            (the neutral controls of interp16)
  readouts  linear (ridge), 10-NN, MLP (interp11) and linsgd (linear softmax trained like the MLP)
The per-painting results are kept, so that the interaction contrasts can be tested on NGA itself:
  D_R(c) = acc(R, artist 128) - acc(R, c);  I1(c) = D_linear - D_10NN,  I2(c) = D_linear - D_MLP,
  I4(c) = D_linsgd - D_MLP;  L_R = acc(R, LEACE) - acc(R, none);  J1 = L_linear - L_10NN, J2 = L_linear - L_MLP
Subsets: paintings by artists not in WikiArt (primary, 693 in the paper) and all NGA paintings.
Measures: overall accuracy and balanced accuracy (mean over the movements present; two movements make up most of
the external set, so balanced accuracy gives every movement the same weight).
Cluster bootstrap over the NGA artist attributions (B = 10,000, paired); Holm over models within
subset x contrast x control x measure.

Output  results/interpretability/interp18_nga_interaction.xlsx   sheets accuracy, contrasts, composition,
        variance_matching, settings;  results/interpretability/interp18_correct.npz
Usage (Anaconda Prompt, artemis-gpu environment, from the repository folder):
    python interpretability/interp18_nga_interaction.py --pilot
    python interpretability/interp18_nga_interaction.py            # all models (about half an hour on the CPU)
Run without --gpu: on the CPU the four interp12 settings reproduce interp12's numbers exactly (verified).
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
                               build_settings, unit, knn_vote, ridge_select_predict, torch_predict,
                               measure_table, contrast_rows, add_holm, accuracy_rows, torch_or_exit, pick_device,
                               excel_writer)
from interp12_nga_replication import norm, match_artist, load_nga, NOT_IN_WIKIART, IN_WIKIART  # noqa: E402

SPEC = [("none", "none", 0), ("artist128", "artist", 128), ("pca_matched", "pca", "match"),
        ("leace", "leace", 0), ("shuffled128", "shuffle", 128), ("wmpca_matched", "wmpca", "match")]
SETTINGS = [s[0] for s in SPEC]
SEED12 = ("none", "artist128", "pca_matched", "leace")          # MLP seeds of interp12 for these settings
READOUTS = ("linear", "knn10", "mlp", "linsgd")
CONTROLS = ("pca_matched", "shuffled128", "wmpca_matched")
MEASURES = ("overall", "balanced")


def contrasts():
    C = []
    for c in CONTROLS:
        D = {r: {("artist128", r): 1, (c, r): -1} for r in READOUTS}
        for r in READOUTS:
            C.append((f"D_{r}", f"artist128 - {c}, {r}", D[r], "component", c))
        for name, x, z in (("I1", "linear", "knn10"), ("I2", "linear", "mlp"), ("I4", "linsgd", "mlp")):
            coef = dict(D[x])
            for k, v in D[z].items():
                coef[k] = coef.get(k, 0) - v
            C.append((name, f"D_{x} - D_{z} (D = artist128 - {c})", coef,
                      "primary" if (c == "pca_matched" and name in ("I1", "I2")) else "interaction", c))
    L = {r: {("leace", r): 1, ("none", r): -1} for r in READOUTS}
    for r in READOUTS:
        C.append((f"L_{r}", f"leace - none, {r}", L[r], "component", "leace"))
    for name, x, z in (("J1", "linear", "knn10"), ("J2", "linear", "mlp"), ("J4", "linsgd", "mlp")):
        coef = dict(L[x])
        for k, v in L[z].items():
            coef[k] = coef.get(k, 0) - v
        C.append((name, f"L_{x} - L_{z} (L = leace - none)", coef, "interaction", "leace"))
    return C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("ARTEMIS_ROOT", "."))
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--encoders", nargs="*")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--stop-after", type=float, default=0, help="accepted for job chains; this analysis is short "
                                                                   "and runs in one job")
    a = ap.parse_args()
    torch = torch_or_exit(a.threads)
    dev = pick_device(torch, a.gpu)
    root = Path(a.root).resolve()
    topk = TopK(a.gpu)
    meta, files, artist, movs, y = load_meta(root)
    nc = len(movs)
    sp = load_splits(root, files)
    va = np.where(sp["kfold_01"].to_numpy() == "val")[0]
    tr = np.where(sp["kfold_01"].to_numpy() != "val")[0]

    ext = pd.read_parquet(root / "data" / "external_nga" / "nga_metadata.parquet")
    ext = ext[ext["movement"].isin(movs)].reset_index(drop=True)
    y_ext = ext["movement"].map({m: i for i, m in enumerate(movs)}).to_numpy()
    wiki = {w: norm(w).split() for w in meta["artist"].unique()}
    names = ext["artist"].astype(str).to_numpy(dtype=object)
    mt = {n_: match_artist(n_, wiki) for n_ in np.unique(names)}
    for n_ in NOT_IN_WIKIART:
        mt[n_] = None
    seen = np.array([(mt[n_] is not None) or (n_ in IN_WIKIART) for n_ in names])
    attr = pd.factorize(pd.Series(names))[0]
    print(f"WikiArt: {len(tr):,} training and {len(va):,} validation paintings; NGA: {len(ext):,} paintings, "
          f"{int((~seen).sum())} by artists not in WikiArt", flush=True)

    todo = [e for e in ENCODERS if not a.encoders or e[1] in a.encoders]
    sfx = "_pilot" if a.pilot else ""
    if a.pilot:
        if not a.encoders:
            todo = [e for e in ENCODERS if e[1] in ("dinov2_vitl14", "siglip2_so400m")]
        a.boot = 300
    t_start = time.time()
    models, var_rows = [], []
    for name, tag in todo:
        G = load_nga(root, tag, ext)
        if G is None:
            print(f"  {name:22s} NGA features not found, skipped", flush=True)
            continue
        Xn, keep = G
        F = load_features(root, tag, files)
        if F is None:
            continue
        t0 = time.time()
        rem = Removals(F, tr, artist, y, seed=42)
        funcs, rs, targets = build_settings(rem, SPEC)
        var_rows.append({"encoder": name, "removed_artist128_pct": 100 * targets["artist"],
                         **{f"r_{k}": v for k, v in rs.items() if k != "none"},
                         "nga_paintings_with_features": int(keep.sum())})
        res = {}
        for j, s in enumerate(SETTINGS):
            g = funcs[s]
            Gtr, Gva, Gn = unit(g(F[tr])), unit(g(F[va])), unit(g(Xn))
            res[(s, "linear")] = (ridge_select_predict(Gtr, y[tr], Gva, y[va], Gn, nc) == y_ext).astype(np.float32)
            res[(s, "knn10")] = (knn_vote(tr[topk(Gn, Gtr, 10)], y, nc) == y_ext).astype(np.float32)
            seed = 1000 + (SEED12.index(s) if s in SEED12 else 10 + j)
            p, _ = torch_predict(torch, Gtr, y[tr], Gva, y[va], Gn, nc, seed=seed, device=dev)
            res[(s, "mlp")] = (p == y_ext).astype(np.float32)
            p, _ = torch_predict(torch, Gtr, y[tr], Gva, y[va], Gn, nc, seed=3000 + j, hidden=0, device=dev)
            res[(s, "linsgd")] = (p == y_ext).astype(np.float32)
        m = keep & ~seen
        line = "  ".join(f"{s} " + "/".join(f"{100 * res[(s, r)][m].mean():.0f}" for r in READOUTS) for s in SETTINGS)
        print(f"  {name:22s} not in WikiArt, lin/10NN/MLP/linsgd: {line}  ({time.time() - t0:.0f} s)", flush=True)
        models.append((name, tag, res, keep))
        del F

    if not models:
        sys.exit("No NGA features found.")
    acc_rows, con_rows = [], []
    for name, tag, res, keep in models:
        for subset, mask in (("artists_not_in_wikiart", keep & ~seen), ("all_nga", keep)):
            pt, bd = measure_table(res, mask, attr, y_ext, nc, a.boot, MEASURES)
            acc_rows += accuracy_rows(pt, bd, list(res), MEASURES, {"encoder": name, "subset": subset,
                                                                    "paintings": int(mask.sum())})
            for cname, formula, coef, fam, ctrl in contrasts():
                con_rows += contrast_rows(pt, bd, [(cname, formula, coef, fam)], MEASURES, a.boot,
                                          {"encoder": name, "subset": subset, "control": ctrl})
    con = pd.DataFrame(con_rows)
    con.loc[con["subset"] != "artists_not_in_wikiart", "family"] = con["family"].replace({"primary": "interaction"})
    con = add_holm(con, ["subset", "contrast", "control", "measure"])
    con.loc[con["family"] == "component", "p_holm"] = np.nan
    comp = []
    for subset, mask in (("artists_not_in_wikiart", ~seen), ("all_nga", np.ones(len(ext), bool))):
        vc = pd.Series(np.array(movs)[y_ext[mask]]).value_counts()
        for mv, k in vc.items():
            comp.append({"subset": subset, "movement": mv, "paintings": int(k), "share_pct": 100 * k / mask.sum()})

    out = root / "results" / "interpretability"
    out.mkdir(parents=True, exist_ok=True)
    stem = "interp18_nga_interaction" + sfx
    with excel_writer(out / f"{stem}.xlsx") as w:
        pd.DataFrame(acc_rows).round(3).to_excel(w, sheet_name="accuracy", index=False)
        con.round(4).to_excel(w, sheet_name="contrasts", index=False)
        pd.DataFrame(comp).round(2).to_excel(w, sheet_name="composition", index=False)
        pd.DataFrame(var_rows).round(3).to_excel(w, sheet_name="variance_matching", index=False)
        pd.Series({"bootstrap": a.boot, "bootstrap_unit": "NGA artist attribution (paired)",
                   "wikiart_training": "all WikiArt paintings except the validation artists of kfold_01",
                   "wikiart_validation": "validation artists of kfold_01 (ridge strength, early stopping)",
                   "settings": ", ".join(SETTINGS), "readouts": ", ".join(READOUTS),
                   "primary": "artists not in WikiArt; I1 and I2 with pca matched; overall and balanced accuracy",
                   "holm": "over models within subset x contrast x control x measure (components without Holm)",
                   "device": dev, "minutes": round((time.time() - t_start) / 60, 1)}).to_frame("value").to_excel(
            w, sheet_name="settings")
    np.savez_compressed(out / f"interp18_correct{sfx}.npz", y_ext=y_ext, attribution=attr, in_wikiart=seen,
                        **{f"{tag}__{s}__{r}": v for _, tag, res, _ in models for (s, r), v in res.items()},
                        **{f"{tag}__has_features": keep for _, tag, _, keep in models})
    print(f"\nWritten: {out / (stem + '.xlsx')}  ({(time.time() - t_start) / 60:.1f} min)")
    for meas in MEASURES:
        for cname in ("I1", "I2", "I4"):
            g = con[(con.subset == "artists_not_in_wikiart") & (con.contrast == cname) & (con.control == "pca_matched")
                    & (con.measure == meas)]
            print(f"  NGA not in WikiArt, {meas:8s} {cname}: {g.estimate.min():6.1f} to {g.estimate.max():6.1f}; "
                  f"Holm p < 0.05 in {int((g.p_holm < 0.05).sum())}/{len(g)}")


if __name__ == "__main__":
    main()
