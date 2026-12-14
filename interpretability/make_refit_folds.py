"""New artist-disjoint 10-fold assignments for the refitting analysis (Reviewer 3, comment 5).

Author: Bahadır Elmas

The procedure of the previous paper (notebooks/03_classification.ipynb), unchanged except for the seed:
StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=s) with artists as groups and movements as strata;
inside every training part, 10% of the training artists form the validation set
(GroupShuffleSplit(test_size=0.1, random_state=s + 1000 * i)). With s = 42 this reproduces the paper's folds
exactly under scikit-learn 1.7.2 (checked); the new assignments use s = 101, 102, 103, 104, 105.
Output: splits/splits_refit_L20.csv.gz with columns filename, movement, artist, s101_kfold_01 ... s105_kfold_10.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, sklearn
from sklearn.model_selection import StratifiedGroupKFold, GroupShuffleSplit

assert sklearn.__version__ == "1.7.2", "use scikit-learn 1.7.2 (the version of the paper's splits)"
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
CHECK = "--no-check" not in sys.argv          # --no-check: synthetic test data only
sp = pd.read_csv(src)
y = pd.factorize(sp["movement"], sort=True)[0]; g = sp["artist"].to_numpy(); X = np.zeros(len(sp))

def make(seed):
    cols = {}
    for i, (tr, te) in enumerate(StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=seed).split(X, y, g)):
        a, b = next(iter(GroupShuffleSplit(n_splits=1, test_size=0.1, random_state=seed + 1000 * i)
                         .split(np.zeros(len(tr)), groups=g[tr])))
        col = np.full(len(sp), "", dtype=object)
        col[tr[a]], col[tr[b]], col[te] = "train", "val", "test"
        assert not (set(g[tr]) & set(g[te])) and not (set(g[tr[a]]) & set(g[tr[b]]))
        cols[f"kfold_{i + 1:02d}"] = col
    return cols

paper = make(42)
if CHECK:
    assert all((paper[k] == sp[k].to_numpy()).all() for k in paper), "seed 42 does not reproduce the paper's folds"
out = sp[["filename", "movement", "artist"]].copy()
for s in (101, 102, 103, 104, 105):
    for k, col in make(s).items():
        out[f"s{s}_{k}"] = col
out.to_csv(dst, index=False)
print("written", dst, out.shape)
for s in (101, 102, 103, 104, 105):
    te = [int((out[f"s{s}_kfold_{i:02d}"] == "test").sum()) for i in range(1, 11)]
    same = np.mean([(out[f"s{s}_kfold_{i:02d}"] == sp[f"kfold_{i:02d}"]).mean() for i in range(1, 11)])
    print(f"seed {s}: test paintings per fold {min(te)}-{max(te)}; share of identical roles vs paper folds {same:.2f}")
