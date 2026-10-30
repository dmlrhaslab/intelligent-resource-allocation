"""
Preprocessing pipeline for NREL Eagle workload dataset (2018-2023)
Eagle node specs: Intel Xeon Gold 6154, 2 sockets x 18 cores = 36 cores/node

Steps:
  1. Drop anonymized/useless columns
  2. Keep only COMPLETED, TIMEOUT, OUT_OF_MEMORY jobs
  3. Encode state as categorical
  4. Remove rows with missing start_time / end_time
  5. Fix wallclock_req NaNs and pre-existing violations (wallclock < run_time)
  6. Remove physically impossible jobs (processors_req > 36 * nodes_req)
  7. Hybrid imputation for missing/zero mem_req (Sampling + Fallback)
  8. Remove extreme mem_req outliers (99.9th percentile)
  9. Remove jobs where run_time == 0 and runtime > 14 days (cluster limit)
  10. Basic sanity checks & final report
"""

import pandas as pd
import numpy as np

# ── Config ────────────────────────────────────────────────────────────────────
INPUT_PATH  = "Eagle_Data/eagle_data.parquet"
OUTPUT_PATH = "Eagle_Data/eagle_cleaned.parquet"

CORES_PER_NODE = 36          # 2 sockets x 18 cores (Xeon Gold 6154)
WALLCLOCK_MARGIN = 0.05      # 5% margin above run_time when imputing wallclock_req
MIN_SAMPLES_MEM = 50         # Minimum number of samples for stochastic imputation
MAX_RUNTIME_DAYS = 14        # Maximum limit for the Eagle cluster

# ── Load ──────────────────────────────────────────────────────────────────────
print("Loading dataset...")
df = pd.read_parquet(INPUT_PATH)
print(f"  Rows loaded:  {len(df):,}")

# ── Step 1: Drop anonymized  ─────────────────────────────────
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

# ── Step 3: Encode state as categorical (useful feature for PPO context) ───────
state_map = {"COMPLETED": 0, "TIMEOUT": 1, "OUT_OF_MEMORY": 2}
df["state"] = df["state"].map(state_map).astype("int8")
print(f"\n[3] Encoded 'state' column: {state_map}")

# ── Step 4: Remove rows with missing start_time or end_time ───────────────────
missing_times = df[["start_time", "end_time"]].isnull().sum()
print(f"\n[4] Missing time values:\n{missing_times.to_string()}")
df.dropna(subset=["start_time", "end_time"], inplace=True)
print(f"    Rows after dropping missing times: {len(df):,}")

# ── Step 5: Handle wallclock_req NaNs and pre-existing violations ─────────────
nan_wall = df["wallclock_req"].isnull().sum()
print(f"\n[5] wallclock_req NaNs: {nan_wall}")

# 5a. Input NaNs
if nan_wall > 0:
    wall_median = df["wallclock_req"].median()
    nan_mask = df["wallclock_req"].isnull()
    runtime_at_nan = df.loc[nan_mask, "run_time"]
    imputed = np.where(
        wall_median > runtime_at_nan,
        wall_median,
        runtime_at_nan * (1 + WALLCLOCK_MARGIN)
    )
    df.loc[nan_mask, "wallclock_req"] = imputed

# 5b. Correct pre-existing violations (wallclock_req < run_time)
violations_mask = df["wallclock_req"] < df["run_time"]
n_violations = violations_mask.sum()
print(f"    [FIX] Fixing {n_violations:,} existing wallclock < run_time violations...")

if n_violations > 0:
    # wallclock_req must always be >= run_time.
    # Is addicted a small margin of 5% to simulate the cleanup time of Slurm.
    df.loc[violations_mask, "wallclock_req"] = df.loc[violations_mask, "run_time"] * (1 + WALLCLOCK_MARGIN)
    
final_violations = (df["wallclock_req"] < df["run_time"]).sum()
print(f"Remaining wallclock < run_time violations: {final_violations}")

# ── Step 6: Remove physically impossible jobs ─────────────────────────────────
impossible_mask = df["processors_req"] > (CORES_PER_NODE * df["nodes_req"])
n_impossible = impossible_mask.sum()
print(f"\n[6] Physically impossible jobs (processors > 36 * nodes): {n_impossible:,}")
df = df[~impossible_mask].copy()
print(f"Rows after removing impossible jobs: {len(df):,}")

# ── Step 7: Hybrid Imputation for mem_req (0 or NaN) ──────────────────────────
print("\n[7] Iniciando imputação híbrida de mem_req...")
df["mem_req"] = df["mem_req"].replace(0, np.nan)
missing_mask = df["mem_req"].isna()
missing_mem_initial = missing_mask.sum()
print(f"Jobs com mem_req em falta (NaN ou 0): {missing_mem_initial:,}")

if missing_mem_initial > 0:
    rng = np.random.default_rng(seed=42)
    df_valid = df[~missing_mask].copy()
    
    # Calculate global median memory per node for the fallback
    df_valid["temp_mem_per_node"] = df_valid["mem_req"] / df_valid["nodes_req"].replace(0, 1)
    global_mem_per_node_median = df_valid["temp_mem_per_node"].median()
    print(f"Global median memory per node (fallback): {global_mem_per_node_median:.2f} MB")

    valid_mem_by_nodes = {
        nodes: group["mem_req"].values 
        for nodes, group in df_valid.groupby("nodes_req")
    }
    
    missing_nodes_req = df.loc[missing_mask, "nodes_req"].unique()
    total_sampled = 0
    total_fallback = 0

    for nodes in missing_nodes_req:
        idx_missing = df.index[missing_mask & (df["nodes_req"] == nodes)]
        n_to_impute = len(idx_missing)
        if n_to_impute == 0:
            continue
            
        valid_array = valid_mem_by_nodes.get(nodes, np.array([]))
        
        if len(valid_array) >= MIN_SAMPLES_MEM:
            # Scenario A: Sufficient history -> Preserve real distribution
            sampled_values = rng.choice(valid_array, size=n_to_impute, replace=True)
            total_sampled += n_to_impute
        else:
            # Scenario B: Insufficient history -> Deterministic fallback
            sampled_values = np.full(n_to_impute, global_mem_per_node_median * nodes)
            total_fallback += n_to_impute
            
        df.loc[idx_missing, "mem_req"] = sampled_values

    print(f"[SUCCESS] Completion:")
    print(f"- Imputed by sampling (N >= {MIN_SAMPLES_MEM}): {total_sampled:,}")
    print(f"- Imputed by deterministic fallback (N < {MIN_SAMPLES_MEM}): {total_fallback:,}")
    
    df.drop(columns=["temp_mem_per_node"], inplace=True, errors='ignore')

# ── Step 8: Remove extreme mem_req outliers ───────────────────────────────────
mem_cap = df["mem_req"].quantile(0.999)
outliers_mem = (df["mem_req"] > mem_cap).sum()
print(f"\n[8] mem_req outliers above 99.9th percentile ({mem_cap:,.0f} MB): {outliers_mem:,}")
df = df[df["mem_req"] <= mem_cap].copy()
print(f"Rows after removing mem_req outliers: {len(df):,}")

# ── Step 9: Remove jobs where run_time == 0 AND runtime > 14 days ─────────────
zero_runtime = (df["run_time"] == 0).sum()
print(f"\n[9] COMPLETED jobs with run_time == 0: {zero_runtime:,}")
df = df[df["run_time"] > 0].copy()

max_runtime_seconds = MAX_RUNTIME_DAYS * 24 * 3600
extreme_runtime = (df["run_time"] > max_runtime_seconds).sum()
print(f"Jobs with run_time > {max_runtime_seconds}s ({MAX_RUNTIME_DAYS} days): {extreme_runtime:,}")
df = df[df["run_time"] <= max_runtime_seconds].copy()

print(f"Rows after time cleanups: {len(df):,}")

# ── Step 10: Derive useful features ─────
# wait_time: how long the job waited in the queue before starting
#df["wait_time"] = (df["start_time"] - df["submit_time"]).dt.total_seconds()

# wallclock_accuracy: ratio of actual runtime to requested wallclock
#df["wallclock_accuracy"] = df["run_time"] / df["wallclock_req"].replace(0, np.nan)

# processors_per_node: useful derived feature, more informative than raw counts
#df["processors_per_node"] = df["processors_req"] / df["nodes_req"].replace(0, np.nan)

# Sanity: negative wait_time (submit after start - data issue)
#neg_wait = (df["wait_time"] < 0).sum()
#print(f"\n[10] Derived features added. Jobs with negative wait_time (data issue): {neg_wait:,}")
#df = df[df["wait_time"] >= 0].copy()
#print(f"    Rows after removing negative wait_time: {len(df):,}")

# ── Step 10: Final report ──────────────────────────────────────────────────────────────
print(f"\n{'='*65}")
print(f"FINAL DATASET: {len(df):,} rows")
print(f"Columns: {list(df.columns)}")
print(f"\n Numeric summary:")
numeric_cols = ["state", "wallclock_req", "nodes_req", "processors_req", "gpus_req",
                "mem_req", "run_time"]
print(df[numeric_cols].describe().to_string())
print(f"{'='*65}")

# ── Save ──────────────────────────────────────────────────────────────────────
df.to_parquet(OUTPUT_PATH, index=False)
print(f"\nSaved normal cleaned dataset to: {OUTPUT_PATH}")