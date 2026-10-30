"""
pre_processing_eagle_mem_coalloc.py
=====================================
Process equal to pre_processing_data_eaglev1_normal.py with a difference in Step 10.

Steps:
  1. Drop anonymized/useless columns
  2. Keep only COMPLETED, TIMEOUT, OUT_OF_MEMORY jobs
  3. Encode state as categorical
  4. Remove rows with missing start_time / end_time
  5. Fix wallclock_req NaNs and pre-existing violations (wallclock < run_time)
  6. Remove physically impossible jobs (processors_req > 36 * nodes_req)
  7. Remove extreme mem_req outliers (99.9th percentile)
  8. Remove jobs where run_time == 0 and runtime > 14 days (cluster limit)
  9. Remove jobs with nodes_req == 0
  10. Hybrid imputation for missing/zero mem_req and Synthetic memory for co-allocation
  11. Save & final report

Reduced memory imputation to enable co-allocation because `mem_req` in the Eagle workload is 
automatically populated by the Slurm manager.

Even when a job occupies only one core and requests one node, the Slurm manager automatically 
assigns the default memory capacity of the node (~83.25 GB/node for Standard nodes). 
Without modification, the majority of jobs therefore effectively occupy the entire node (96 GB), 
preventing the agent from learning co-allocation because there are no sufficiently lightweight 
jobs to share a node.

Solution (synthetic memory for co-allocation):

- For jobs with `mem_req == 0`, assign `default_memory X COALLOC_FRACTION X nodes_req`.
- Jobs with `mem_req > 0` retain their original values.
- `COALLOC_FRACTION = 0.45` → ~37.5 GB/node for Standard nodes.
- Two such jobs can be co-allocated: 37.5 + 37.5 = 75 GB < 96 GB.
- Jobs with a real `mem_req > 0` continue to use their actual memory requirements.


OUTPUT:
  eagle_cleaned_mem_coalloc.parquet
"""

import pandas as pd
import numpy as np

# ── Config ────────────────────────────────────────────────────────────────────
INPUT_PATH  = "Eagle_Data/eagle_data.parquet"
OUTPUT_PATH = "Eagle_Data/eagle_cleaned_mem_coalloc.parquet"

CORES_PER_NODE      = 36            # 2 sockets x 18 cores (Xeon Gold 6154)
WALLCLOCK_MARGIN    = 0.05          # 5% margin above run_time when imputing wallclock_req
MAX_MEM_PER_NODE_MB = 768 * 1024    # largest pool (huge/gpu): 768 GB/node
MEM_REF_DATE        = "2022-01-01"  # data that mem_req is reliable from
COALLOC_FRACTION = 0.45             # Fraction of default memory used for co-allocation

# ── Load ──────────────────────────────────────────────────────────────────────
print("Loading dataset...")
df = pd.read_parquet(INPUT_PATH)
print(f"  Rows loaded:  {len(df):,}")

# ── Step 1: Drop anonymized / useless columns ─────────────────────────────────
DROP_COLS = ["name", "work_dir", "submit_line"]
df.drop(columns=DROP_COLS, inplace=True)
print(f"\n[1] Dropped columns: {DROP_COLS}")

# ── Step 2: Filter job states ─────────────────────────────────────────────────
states_before = df["state"].value_counts()
print(f"\n[2] Job states before filter:\n{states_before.to_string()}")

KEEP_STATES = ["COMPLETED", "TIMEOUT", "OUT_OF_MEMORY"]
df = df[df["state"].isin(KEEP_STATES)].copy()
print(f"    Rows after keeping {KEEP_STATES}: {len(df):,}")
print(f"    State breakdown:\n{df['state'].value_counts().to_string()}")

# ── Step 3: Encode state as categorical ───────────────────────────────────────
state_map = {"COMPLETED": 0, "TIMEOUT": 1, "OUT_OF_MEMORY": 2}
df["state"] = df["state"].map(state_map).astype("int8")
print(f"\n[3] Encoded 'state' column: {state_map}")

# ── Step 4: Remove rows with missing start_time or end_time ───────────────────
missing_times = df[["start_time", "end_time"]].isnull().sum()
print(f"\n[4] Missing time values:\n{missing_times.to_string()}")
df.dropna(subset=["start_time", "end_time"], inplace=True)
print(f"    Rows after dropping missing times: {len(df):,}")

# ── Step 5: Handle wallclock_req NaNs ─────────────────────────────────────────
nan_wall = df["wallclock_req"].isnull().sum()
print(f"\n[5] wallclock_req NaNs: {nan_wall}")

if nan_wall > 0:
    wall_median = df["wallclock_req"].median()
    print(f"    Global median wallclock_req: {wall_median:.1f}s")

    nan_mask       = df["wallclock_req"].isnull()
    runtime_at_nan = df.loc[nan_mask, "run_time"]

    imputed = np.where(
        wall_median > runtime_at_nan,
        wall_median,
        runtime_at_nan * (1 + WALLCLOCK_MARGIN)
    )
    df.loc[nan_mask, "wallclock_req"] = imputed

    violations = (df["wallclock_req"] < df["run_time"]).sum()
    print(f"    Imputed {nan_wall} NaNs. Remaining wallclock < run_time violations: {violations}")

# ── Step 6: Remove physically impossible jobs ─────────────────────────────────
impossible_mask = df["processors_req"] > (CORES_PER_NODE * df["nodes_req"])
n_impossible    = impossible_mask.sum()
print(f"\n[6] Physically impossible jobs (processors > 36 * nodes): {n_impossible:,}")
df = df[~impossible_mask].copy()
print(f"    Rows after removing impossible jobs: {len(df):,}")

# ── Step 7: Remove extreme mem_req outliers ───────────────────────────────────
mem_cap      = df.loc[df["mem_req"] > 0, "mem_req"].quantile(0.999)
outliers_mem = (df["mem_req"] > mem_cap).sum()
print(f"\n[7] mem_req outliers above 99.9th percentile of non-zero values "
      f"({mem_cap/1024:.1f} GB): {outliers_mem:,}")
df = df[df["mem_req"] <= mem_cap].copy()
print(f"    Rows after removing mem_req outliers: {len(df):,}")

# ── Step 8: Remove jobs where run_time == 0 ───────────────────────────────────
zero_runtime = (df["run_time"] == 0).sum()
print(f"\n[8] Jobs with run_time == 0: {zero_runtime:,}")
df = df[df["run_time"] > 0].copy()
print(f"    Rows after removing zero run_time: {len(df):,}")

# ── Step 9: Remove jobs with nodes_req == 0 ───────────────────────────────────
zero_nodes = (df["nodes_req"] == 0).sum()
print(f"\n[9] Jobs with nodes_req == 0 (division-by-zero guard): {zero_nodes:,}")
df = df[df["nodes_req"] > 0].copy()
print(f"    Rows after removing zero nodes_req: {len(df):,}")

# ── Step 10: Input and normalization of mem_req ──────────────────────────────
ref_mask            = (df["submit_time"] >= MEM_REF_DATE) & (df["nodes_req"] == 1) & (df["mem_req"] > 0)
default_mb_per_node = df.loc[ref_mask, "mem_req"].median()
default_gb_per_node = default_mb_per_node / 1024
impute_mb_per_node  = default_mb_per_node * COALLOC_FRACTION
impute_gb_per_node  = impute_mb_per_node / 1024

print(f"\n[10] mem_req: imputation and normalization:")
print(f"     Dynamic default calculated from jobs after {MEM_REF_DATE} "
      f"with nodes_req==1: {default_gb_per_node:.2f} GB/node")
print(f"     COALLOC_FRACTION: {COALLOC_FRACTION}  →  "
      f"imputed value: {impute_gb_per_node:.2f} GB/node")
print(f"     Two imputed jobs on a Standard node: "
      f"{impute_gb_per_node:.1f} + {impute_gb_per_node:.1f} = "
      f"{2*impute_gb_per_node:.1f} GB  {'< 96 GB' if 2*impute_gb_per_node < 96 else '≥ 96 GB'}")

n_zero    = (df["mem_req"] == 0).sum()
n_nonzero = (df["mem_req"] >  0).sum()
print(f"     Jobs with mem_req == 0 (to be imputed with {impute_gb_per_node:.1f} GB/node x nodes_req): {n_zero:,}")
print(f"     Jobs with mem_req >  0 (x {COALLOC_FRACTION}): {n_nonzero:,}")

# Input zeros with the fraction of the default x nodes_req
zero_mask                    = df["mem_req"] == 0
df.loc[zero_mask, "mem_req"] = impute_mb_per_node * df.loc[zero_mask, "nodes_req"]

# Apply COALLOC_FRACTION to all jobs with mem_req > 0
nonzero_mask                    = ~zero_mask
df.loc[nonzero_mask, "mem_req"] = df.loc[nonzero_mask, "mem_req"] * COALLOC_FRACTION

# Convert to MB/node
df["mem_req"] = df["mem_req"] / df["nodes_req"]

# Clip to phisical maximum
above_max     = (df["mem_req"] > MAX_MEM_PER_NODE_MB).sum()
df["mem_req"] = df["mem_req"].clip(upper=MAX_MEM_PER_NODE_MB)

print(f"     After imputation and normalization:")
print(f"       mean:   {df['mem_req'].mean()/1024:.2f} GB/node")
print(f"       median: {df['mem_req'].median()/1024:.2f} GB/node")
print(f"       Clipped {above_max:,} jobs above {MAX_MEM_PER_NODE_MB//1024} GB/node")

# ── Step 11: Final report ──────────────────────────────────────────────────────────────
print(f"\n{'='*55}")
print(f"  FINAL DATASET: {len(df):,} rows")
print(f"  Columns: {list(df.columns)}")
print(f"\n  Numeric summary:")
numeric_cols = ["state", "wallclock_req", "nodes_req", "processors_req",
                "gpus_req", "mem_req", "run_time"]
print(df[numeric_cols].describe().to_string())
print(f"{'='*55}")

# ── Save ──────────────────────────────────────────────────────────────────────
df.to_parquet(OUTPUT_PATH, index=False)
print(f"\nSaved co-allocated cleaned dataset to: {OUTPUT_PATH}")