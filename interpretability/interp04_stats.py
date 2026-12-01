"""Interpretability study, step 2b: statistical tests for the artist-direction removal (reads the saved results, no recomputation).

The framework follows the published paper (Elmas 2026, Appl. Sci.): a small pre-specified family of PRIMARY
comparisons with Holm adjustment, and EXPLORATORY comparisons reported with unadjusted p-values.

Primary family (one Holm family, 10 encoders x 5 = 50 tests)
  P1-P3  artist 128 versus PCA at the SAME removed variance (variance-matched), for
         same-artist share, 10-NN movement accuracy and linear movement accuracy.
         The PCA value at the artist setting's removed variance is interpolated linearly between the two PCA
         settings that bracket it (none = 0%, pca 8 / 32 / 128 / 256), painting by painting.
  P4-P5  movement LEACE versus no removal (positive control), 10-NN and linear movement accuracy.
Exploratory (unadjusted)
  artist r versus variance-matched PCA for r = 8, 32, 256 and all measures (also k = 5, 20);
  every setting versus no removal, all measures.

Balanced accuracy (added 24 Nov 2026; exploratory): the same comparisons with movement-balanced accuracy (mean of
the per-movement accuracies), because the ridge readout of step 2 has no class weights and favours large movements.
Per movement (exploratory): artist 128 minus variance-matched PCA (linear, 10-NN) and the effect of LEACE, averaged
over the encoders painting by painting, with bootstrap CIs.

Tests: paired artist-level cluster bootstrap (the same resampled artists for both sides), --boot resamples
(default 10,000), 95% percentile CI; two-sided p from the bootstrap distribution (smallest possible value
1/boot); a normal-approximation p (estimate / bootstrap SD) is reported next to it for very small values.

Input  results/interpretability/interp03_removal_correct.npz, results/interpretability/interp03_probe.xlsx (sheet removal),
       data/metadata/image_list.csv.gz
Output results/interpretability/interp04_stats.xlsx   sheets: primary, exploratory_artist_vs_pca, exploratory_vs_none,
                                           summary_artist_vs_pca, balanced_accuracy, per_movement, settings

Usage (from the ARTEMIS folder):
    python interpretability/interp04_stats.py           # a few minutes
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from interp01_neighbours import ENCODERS  # noqa: E402
from interp02_tests import holm  # noqa: E402

MEASURES = ["same_artist", "knn5", "knn10", "knn20", "linear"]
NAMES = {"same_artist": "same-artist share", "knn5": "5-NN movement acc.", "knn10": "10-NN movement acc.",
         "knn20": "20-NN movement acc.", "linear": "linear movement acc."}


def key(s):
    return s.replace(" ", "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("ARTEMIS_ROOT", "."))
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--npz", default=None)
    ap.add_argument("--xlsx", default=None)
    a = ap.parse_args()
    root = Path(a.root).resolve()
    res_dir = root / "results" / "interpretability"
    z = np.load(a.npz or res_dir / "interp03_removal_correct.npz", allow_pickle=True)
    rem = pd.read_excel(a.xlsx or res_dir / "interp03_probe.xlsx", sheet_name="removal")
    meta = pd.read_csv(root / "data" / "metadata" / "image_list.csv.gz").set_index("filename")
    files = z["filenames"].astype(str)
    meta = meta.reindex(files)
    if meta["artist"].isna().any():
        sys.exit("image_list.csv.gz does not match the result file.")
    _, gi = np.unique(meta["artist"].to_numpy(), return_inverse=True)
    m = gi.max() + 1
    cnt = np.bincount(gi, minlength=m).astype(float)
    rng = np.random.default_rng(42)
    print(f"{len(files):,} paintings, {m} artists, bootstrap {a.boot}", flush=True)
    W = np.zeros((a.boot, m), np.float32)
    for b in range(a.boot):
        np.add.at(W[b], rng.integers(0, m, m), 1.0)
    den = W @ cnt
    movs = sorted(meta["movement"].unique())
    mi = meta["movement"].map({mv: i for i, mv in enumerate(movs)}).to_numpy()
    M = len(movs)
    cell = gi * M + mi
    Cn = np.bincount(cell, minlength=m * M).reshape(m, M).astype(np.float32)
    denM = W @ Cn                                              # B x M

    def macro_test(d):
        """Movement-balanced mean of d (per painting): estimate, CI, p (bootstrap), per-movement dists."""
        Sd = np.bincount(cell, weights=d, minlength=m * M).reshape(m, M).astype(np.float32)
        with np.errstate(invalid="ignore", divide="ignore"):
            perm = 100 * (W @ Sd) / denM                        # B x M
        dist = np.nanmean(perm, axis=1)
        est = 100 * np.mean([d[mi == j].mean() for j in range(M)])
        p_boot = min(1.0, 2 * min((dist <= 0).mean(), (dist >= 0).mean()) + 1.0 / a.boot)
        return est, np.percentile(dist, 2.5), np.percentile(dist, 97.5), p_boot, perm

    def test(d):
        """Paired bootstrap of the mean difference d (per painting), in points."""
        dist = 100 * (W @ np.bincount(gi, weights=d, minlength=m)) / den
        est = 100 * d.mean()
        sd = dist.std(ddof=1)
        from scipy import stats
        p_norm = 2 * stats.norm.sf(abs(est) / sd) if sd > 0 else 0.0
        p_boot = min(1.0, 2 * min((dist <= 0).mean(), (dist >= 0).mean()) + 1.0 / a.boot)
        return est, np.percentile(dist, 2.5), np.percentile(dist, 97.5), p_boot, p_norm

    encs = [(n, t) for n, t in ENCODERS if f"{t}__none__knn10" in z.files]
    if not encs:
        sys.exit("No encoders found in the result file.")
    prim, ex_avp, ex_none, bal, acc_pm = [], [], [], [], {}
    for name, tag in encs:
        r = rem[rem.encoder == name].set_index("setting")
        pca = r[r.kind.isin(["none", "pca"])].sort_values("removed_variance_pct")
        settings = list(r.index)

        def vec(setting, meas):
            return z[f"{tag}__{key(setting)}__{meas}"].astype(np.float64)

        def pca_at(v, meas):
            """Per-painting PCA values interpolated at removed variance v (%)."""
            xs = pca["removed_variance_pct"].to_numpy()
            j = int(np.clip(np.searchsorted(xs, v), 1, len(xs) - 1))
            w = float(np.clip((v - xs[j - 1]) / (xs[j] - xs[j - 1]), 0, 1))
            lo, hi = pca.index[j - 1], pca.index[j]
            return (1 - w) * vec(lo, meas) + w * vec(hi, meas), f"{lo} / {hi} (w = {w:.2f})"

        for s in settings:
            if r.loc[s, "kind"] != "artist":
                continue
            v = r.loc[s, "removed_variance_pct"]
            for meas in MEASURES:
                ref, how = pca_at(v, meas)
                est, lo, hi, pb, pn = test(vec(s, meas) - ref)
                row = {"encoder": name, "comparison": f"{s} - PCA (variance-matched)", "measure": NAMES[meas],
                       "removed_variance_pct": round(v, 1), "pca_reference": how,
                       "artist_value": 100 * vec(s, meas).mean(), "pca_value": 100 * ref.mean(),
                       "difference": est, "ci_lo": lo, "ci_hi": hi, "p_boot": pb, "p_normal": pn}
                if s == "artist 128" and meas in ("same_artist", "knn10", "linear"):
                    prim.append(row)
                else:
                    ex_avp.append(row)
        for s in settings:
            if s == "none":
                continue
            for meas in MEASURES:
                est, lo, hi, pb, pn = test(vec(s, meas) - vec("none", meas))
                row = {"encoder": name, "comparison": f"{s} - none", "measure": NAMES[meas],
                       "removed_variance_pct": round(r.loc[s, "removed_variance_pct"], 1),
                       "value": 100 * vec(s, meas).mean(), "none_value": 100 * vec("none", meas).mean(),
                       "difference": est, "ci_lo": lo, "ci_hi": hi, "p_boot": pb, "p_normal": pn}
                if s == "movement LEACE" and meas in ("knn10", "linear"):
                    prim.append(row)
                else:
                    ex_none.append(row)
        # balanced accuracy (exploratory)
        for s_ in settings:
            kind = r.loc[s_, "kind"]
            if kind not in ("artist", "leace"):
                continue
            for meas, mname in (("linear", "linear movement acc."), ("knn10", "10-NN movement acc.")):
                if kind == "artist":
                    ref, how = pca_at(r.loc[s_, "removed_variance_pct"], meas)
                    comp = f"{s_} - PCA (variance-matched)"
                else:
                    ref, how = vec("none", meas), "none"
                    comp = f"{s_} - none"
                est, lo, hi, pb, _ = macro_test(vec(s_, meas) - ref)
                bal.append({"encoder": name, "comparison": comp, "measure": "balanced " + mname,
                            "none_balanced": 100 * np.mean([vec("none", meas)[mi == j].mean() for j in range(M)]),
                            "difference": est, "ci_lo": lo, "ci_hi": hi, "p_boot": pb})
        # per-movement differences, kept for the average over encoders
        v128 = r.loc["artist 128", "removed_variance_pct"]
        for meas in ("linear", "knn10"):
            ref, _ = pca_at(v128, meas)
            acc_pm.setdefault(("artist 128 - PCA", meas), []).append(vec("artist 128", meas) - ref)
            acc_pm.setdefault(("LEACE - none", meas), []).append(vec("movement LEACE", meas) - vec("none", meas))
            acc_pm.setdefault(("none", meas), []).append(vec("none", meas))
        print(f"  {name:22s} done", flush=True)

    prim = pd.DataFrame(prim)
    prim["p_holm"] = holm(prim["p_boot"])
    prim["p_holm_normal"] = holm(prim["p_normal"])
    ex_avp, ex_none = pd.DataFrame(ex_avp), pd.DataFrame(ex_none)
    # direction summary: in how many encoders artist removal keeps more than variance-matched PCA
    allavp = pd.concat([prim[prim.comparison.str.contains("PCA")], ex_avp])
    allavp["r"] = allavp.comparison.str.extract(r"artist (\d+)")[0].astype(int)
    summ = (allavp.assign(pos=lambda d: d.difference > 0, sig_pos=lambda d: d.ci_lo > 0, sig_neg=lambda d: d.ci_hi < 0)
            .groupby(["measure", "r"]).agg(encoders=("encoder", "size"), mean_difference=("difference", "mean"),
                                           min_difference=("difference", "min"),
                                           max_difference=("difference", "max"),
                                           artist_higher=("pos", "sum"), ci_above_0=("sig_pos", "sum"),
                                           ci_below_0=("sig_neg", "sum")).reset_index())
    bal = pd.DataFrame(bal)
    pm_rows = []
    for j, mv in enumerate(movs):
        row = {"movement": mv, "paintings": int((mi == j).sum()), "artists": int(len(np.unique(gi[mi == j])))}
        for meas in ("linear", "knn10"):
            row[f"none_{meas}"] = 100 * np.mean(acc_pm[("none", meas)], axis=0)[mi == j].mean()
        for (comp, meas), vs in acc_pm.items():
            if comp == "none":
                continue
            davg = np.mean(vs, axis=0)
            _, _, _, _, perm = macro_test(davg)
            dist = perm[:, j]
            dist = dist[np.isfinite(dist)]
            k = ("artist128_vs_pca_" if comp.startswith("artist") else "leace_") + meas
            row[k] = 100 * davg[mi == j].mean()
            row[k + "_lo"], row[k + "_hi"] = np.percentile(dist, 2.5), np.percentile(dist, 97.5)
        pm_rows.append(row)
    pm_tab = pd.DataFrame(pm_rows)
    out = res_dir / "interp04_stats.xlsx"
    with pd.ExcelWriter(out) as w:
        prim.round(6).to_excel(w, sheet_name="primary", index=False)
        ex_avp.round(6).to_excel(w, sheet_name="exploratory_artist_vs_pca", index=False)
        ex_none.round(6).to_excel(w, sheet_name="exploratory_vs_none", index=False)
        summ.round(3).to_excel(w, sheet_name="summary_artist_vs_pca", index=False)
        bal.round(6).to_excel(w, sheet_name="balanced_accuracy", index=False)
        pm_tab.round(3).to_excel(w, sheet_name="per_movement", index=False)
        pd.Series({"paintings": len(files), "artists": m, "bootstrap": a.boot, "bootstrap_unit": "artist (paired)",
                   "seed": 42, "primary_family": "artist 128 vs variance-matched PCA (same-artist share, 10-NN, "
                                                 "linear) + LEACE vs none (10-NN, linear); Holm over all encoders",
                   "variance_matching": "per-painting linear interpolation between bracketing PCA settings",
                   "p_boot_minimum": 1.0 / a.boot,
                   "exploratory": "unadjusted p",
                   "balanced_accuracy": "mean of per-movement accuracies; artist-level bootstrap (exploratory)",
                   "per_movement": "average over encoders painting by painting; artist-level bootstrap"}).to_frame("value").to_excel(w, sheet_name="settings")
    print(prim[["encoder", "comparison", "measure", "difference", "ci_lo", "ci_hi", "p_holm"]].round(4).to_string())
    print(f"written: {out}")


if __name__ == "__main__":
    main()
