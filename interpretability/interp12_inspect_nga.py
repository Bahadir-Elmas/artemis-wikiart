"""Interpretability study, helper for interp12: find the NGA (National Gallery of Art) files of the external validation.

Lists every file in the ARTEMIS folder whose name contains "nga" (tables, feature arrays, indices) and shows the
shape and the first rows of each table, so that the replication script can read them. Reads only; writes nothing.

Usage (Anaconda Prompt, ARTEMIS folder):
    python interpretability/interp12_inspect_nga.py
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(os.environ.get("ARTEMIS_ROOT", ".")).resolve()
EXT = (".csv", ".csv.gz", ".parquet", ".npy", ".npz", ".json", ".xlsx", ".txt")
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)
found = []
for d, dirs, files in os.walk(root):
    dirs[:] = [x for x in dirs if not x.startswith(".") and x not in ("__pycache__", ".git")]
    for f in files:
        if "nga" in f.lower() and f.lower().endswith(EXT):
            found.append(Path(d) / f)
print(f"ARTEMIS folder: {root}\n{len(found)} files with 'nga' in the name\n")
for p in sorted(found):
    rel = p.relative_to(root)
    size = p.stat().st_size / 1e6
    print(f"== {rel}  ({size:.1f} MB)")
    try:
        name = p.name.lower()
        if name.endswith(".npy"):
            a = np.load(p, mmap_mode="r")
            print(f"   array {a.shape} {a.dtype}")
        elif name.endswith(".npz"):
            z = np.load(p)
            print("   keys:", list(z.keys())[:10])
        elif name.endswith(".parquet"):
            t = pd.read_parquet(p)
            print(f"   table {t.shape}; columns: {list(t.columns)}")
            print("   " + t.head(3).to_string().replace("\n", "\n   "))
        elif name.endswith((".csv", ".csv.gz")):
            t = pd.read_csv(p)
            print(f"   table {t.shape}; columns: {list(t.columns)}")
            print("   " + t.head(3).to_string().replace("\n", "\n   "))
            for c in t.columns:
                if t[c].dtype == object and 2 <= t[c].nunique() <= 30:
                    print(f"   values of {c}: {t[c].value_counts().to_dict()}")
        elif name.endswith(".xlsx"):
            print("   sheets:", pd.ExcelFile(p).sheet_names)
    except Exception as ex:
        print("   (could not read:", ex, ")")
    print()
sys.exit(0)
