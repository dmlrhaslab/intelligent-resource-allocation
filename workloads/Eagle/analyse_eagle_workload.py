"""
Descriptive analysis of the Eagle workload on raw data.
"""
import os
import glob
import re

import numpy as np
import pandas as pd

DATA_DIR = "raw"
FILE_GLOB = "**/eagle_cleaned_mem_coalloc.parquet"         
EXCLUDE = ("eagle_cleaned.parquet",)
OUTPUT_FILE = "dataset_analysis_eagle_coalloc_cleaned.txt"

MEM_COL = "mem_req"
NODES_COL = "nodes_req"
STATE_COL = "state"


# ── Read ───────────────────────────────────────────────────────────────────

paths = sorted(glob.glob(os.path.join(DATA_DIR, FILE_GLOB), recursive=True))
paths = [p for p in paths if not p.endswith(EXCLUDE)]

if not paths:
    raise FileNotFoundError(f"No parquet file found in {DATA_DIR}/{FILE_GLOB}")

df = pd.concat((pd.read_parquet(p) for p in paths), ignore_index=True)


# ── Memory parsing ────────────────────────────────────────────────────────

UNIT_TO_GB = {"K": 1 / 1048576.0, "M": 1 / 1024.0, "G": 1.0, "T": 1024.0}
_RE = re.compile(r"^\s*([0-9]+\.?[0-9]*)\s*([KMGT])?", re.I)


def mem_to_gb(series: pd.Series) -> pd.Series:
    """Converts the memory column to GB.

    Numeric  -> assume MB, which is the unit of sacct from Eagle.
    String   -> read the suffix K/M/G/T, without suffix assume MB.
    """
    if pd.api.types.is_numeric_dtype(series):
        return series.astype("float64") / 1024.0

    def one(v):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return np.nan
        m = _RE.match(str(v).upper())
        if not m:
            return np.nan
        val = float(m.group(1))
        return val * UNIT_TO_GB.get(m.group(2) or "M", 1 / 1024.0)

    return series.map(one).astype("float64")


def describe_gb(f, label: str, s: pd.Series) -> None:
    s = s.dropna()
    f.write(f"{label}_n: {s.size}\n")
    if s.empty:
        f.write(f"{label}: sem dados\n")
        return
    f.write(f"{label}_mean: {s.mean()}\n")
    f.write(f"{label}_median: {s.median()}\n")
    f.write(f"{label}_min: {s.min()}\n")
    f.write(f"{label}_max: {s.max()}\n")
    f.write(f"{label}_p25: {s.quantile(0.25)}\n")
    f.write(f"{label}_p75: {s.quantile(0.75)}\n")


# ── write ───────────────────────────────────────────────────────────────────

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:

    f.write("===== Files =====\n")
    for p in paths:
        f.write(f"{p}\n")
    f.write("\n")

    f.write("===== FIRST 50 LINES =====\n")
    f.write(df.head(50).to_string())
    f.write("\n\n")

    f.write("===== DIMENSION =====\n")
    f.write(f"Rows: {df.shape[0]}\n")
    f.write(f"Columns: {df.shape[1]}\n\n")

    f.write("===== DATA TYPES =====\n")
    f.write(df.dtypes.to_string())
    f.write("\n\n")

    f.write("===== DESCRIPTIVE STATISTICS (Numerical) =====\n")
    f.write(df.describe().to_string())
    f.write("\n\n")

    f.write("===== DESCRIPTIVE STATISTICS (All Columns) =====\n")
    f.write(df.describe(include="all").to_string())
    f.write("\n\n")

    f.write("===== MISSING VALUES =====\n")
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    f.write("No missing values.\n" if missing.empty else missing.to_string() + "\n")
    f.write("\n")

    f.write("===== NUMBER OF UNIQUE VALUES =====\n")
    for col in df.columns:
        f.write(f"{col}: {df[col].nunique()}\n")
    f.write("\n")

    # ── states ───────────────────────────────────────────────────────────────
    if STATE_COL in df.columns:
        f.write("===== STATES =====\n")
        vc = df[STATE_COL].value_counts(dropna=False)
        total = len(df)
        for state, count in vc.items():
            f.write(f"{state}: {count} ({100.0 * count / total:.4f}%)\n")
        f.write(f"sum: {int(vc.sum())} of {total}\n\n")

    # ── memory ───────────────────────────────────────────────────────────────
    if MEM_COL in df.columns:
        f.write("===== MEM_REQ =====\n")
        raw = df[MEM_COL]

        n_null = int(raw.isna().sum())
        if pd.api.types.is_numeric_dtype(raw):
            n_zero = int((raw == 0).sum())
        else:
            n_zero = int(raw.astype(str).str.strip().str.upper()
                         .isin(["0", "0K", "0M", "0G", "0T", ""]).sum())

        f.write(f"nulls: {n_null}\n")
        f.write(f"zeros (memory not specified): {n_zero} "
                f"({100.0 * n_zero / len(df):.2f}%)\n")
        f.write(f"total of records: {len(df)}\n\n")

        unit_gb = mem_to_gb(raw)
        keep = unit_gb.notna() & (unit_gb > 0)
        nodes = df[NODES_COL].clip(lower=1) if NODES_COL in df.columns else 1

        describe_gb(f, "as_submitted", unit_gb[keep])
        f.write("\n")
        describe_gb(f, "job_total", unit_gb[keep] * (nodes[keep] if NODES_COL in df.columns else 1))
        f.write("\n")

    # ── correlation ────────────────────────────────────────────────────────────
    numeric_df = df.select_dtypes(include=["number"])
    if numeric_df.shape[1] > 1:
        f.write("===== CORRELATION MATRIX =====\n")
        f.write(numeric_df.corr().to_string())
        f.write("\n")

print(f"Analysis completed. Result saved to '{OUTPUT_FILE}'.")