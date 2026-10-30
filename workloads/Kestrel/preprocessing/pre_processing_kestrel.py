"""
pre_processing_kestrel.py
=========================
Pipeline to clean and feature engineering for the Kestrel dataset.

Steps:
    1. Load data using DuckDB (run_time, queue_wait and wallclock_req in seconds)
    2. Remove unnecessary columns (hashes, redundant fields, decomposed temporal
       features and `partition`, which would leak the pool chosen by the agent)
    3. Filter relevant SLURM states
    4. Remove jobs without `start_time` / `end_time`
    5. Check `run_time` (`end_time - start_time`) and remove negative values
    6. Check `queue_wait` (`start_time - submit_time`) and remove negative values
    7. Convert `memory_req` from string (e.g., `"2400M"`, `"75G"`) to numeric MB
    8. Handle missing `memory_req` values (global median imputation)
    9. Remove physically impossible jobs
    10. Remove jobs with `run_time == 0`
    11. Remove jobs with `run_time` above `wallclock_req` x tolerance
    12. Clip and remove `mem_req` outliers
    13. Encode `state_simple` and `qos`
    14. Handle `shared_job_count` (impute 0 where missing)
    15. Handle `consumed_energy_raw_watt_hours` (impute -1 where missing)
    16. Cast types for consistency
    17. Generate final report and save

OUTPUT:
  kestrel_cleaned.parquet
"""

import re
import warnings
import duckdb
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ── Config ────────────────────────────────────────────────────────────────────
INPUT_PATH  = "Kestrel_Data/**/*.parquet"
OUTPUT_PATH = "Kestrel_Data/kestrel_cleaned.parquet"

# Kestrel hardware constants
CORES_PER_NODE          = 128
MAX_MEM_PER_NODE_MB     = 2_000 * 1024  
WALLCLOCK_MARGIN        = 0.05

# ── Step 1: Load data via DuckDB ─────────────────────────────────────────
print("=" * 60)
print("KESTREL PRE-PROCESSING")
print("=" * 60)

print("\n[1] Loading data via DuckDB...")
con = duckdb.connect()
df = con.execute(f"""
    SELECT
        job_id,
        submit_time,
        start_time,
        end_time,
        nodes_req,
        processors_req,
        processors_used,
        nodes_used,
        memory_req,
        wallclock_req / 1e9            AS wallclock_req,
        wallclock_used / 1e9           AS wallclock_used,
        epoch(end_time - start_time)   AS run_time,
        epoch(start_time - submit_time) AS queue_wait_sec,
        COALESCE(gpus_requested, 0)    AS gpus_req,
        COALESCE(shared_job_count, 0)  AS shared_job_count,
        COALESCE(consumed_energy_raw_watt_hours, -1) AS consumed_energy_raw_watt_hours,
        LEAST(cpu_eff, 1.0)            AS cpu_eff,
        LEAST(max_mem_eff, 1.0)        AS max_mem_eff,
        LEAST(min_mem_eff, 1.0)        AS min_mem_eff,
        LEAST(avg_mem_eff, 1.0)        AS avg_mem_eff,
        state_simple,
        qos
    FROM read_parquet('{INPUT_PATH}', union_by_name=True)
    WHERE state_simple IN ('COMPLETED', 'TIMEOUT', 'OUT_OF_MEMORY')
      AND start_time IS NOT NULL
      AND end_time IS NOT NULL
""").df()

print(f"    Rows loaded:    {len(df):,}")
print(f"    Columns:        {len(df.columns)}")

# ── Step 2: Remove unnecessary columns ──────────────────────────────────────────────
DROP_COLS = [
    # Anonymization hashes
    "name_hash", "user_hash", "account_hash",
    "submit_line_hash", "work_dir_hash", "submit_script_hash", "job_type_hash",
    # Redundancies
    "id",               # == job_id as a string
    "state",            # equal to state_simple
    "nodelist",         # post-execution information, not used
    "nodes_shared",     # 74% missing, captured by shared_job_count
    "jobs_shared",      # same
    "array_pos",        # 93% missing
    "array_range",      # same
    "python_job",       # Almost always False
    "reframe_job",      # same
    # Decomposed timestamps, redundant with submit_time
    "day", "day_of_week", "hour", "minute", "month", "year",
    # estimated Energy estimated by TDP (less reliable than the direct measurement)
    "cpu_energy_tdp_estimated_max_watt_hours",
    "cpu_energy_tdp_estimated_used_watt_hours",
    "consumed_energy_joules",   # string with suffix "K", replaced by the numeric version
    # Partition: leakage, because the agent decides the pool, should not know the target partition
    "partition",
    # original queue_wait in nanoseconds
    "queue_wait",
]
# Only drop columns that exist in the dataframe
DROP_COLS = [c for c in DROP_COLS if c in df.columns]
df.drop(columns=DROP_COLS, inplace=True)
print(f"\n[2] Removed {len(DROP_COLS)} unnecessary columns.")
print(f"   Remaining Columns: {list(df.columns)}")

# ── Step 3: Filter SLURM States ─────────────────────────────────────────────
print(f"\n[3] state before filtering:\n{df['state_simple'].value_counts().to_string()}")

KEEP_STATES = ["COMPLETED", "TIMEOUT", "OUT_OF_MEMORY", "DEADLINE"]
df = df[df["state_simple"].isin(KEEP_STATES)].copy()
print(f"    Rows after keeping {KEEP_STATES}: {len(df):,}")
print(f"    Distribution:\n{df['state_simple'].value_counts().to_string()}")

# ── Step 4: Remove jobs without start_time / end_time ────────────────────────────
missing_times = df[["start_time", "end_time"]].isnull().sum()
print(f"\n[4] Values missing in times:\n{missing_times.to_string()}")
df.dropna(subset=["start_time", "end_time"], inplace=True)
print(f"    Rows after removal: {len(df):,}")

# Submit_time, start_time, end_time should be datetime64
for col in ["submit_time", "start_time", "end_time"]:
    if not pd.api.types.is_datetime64_any_dtype(df[col]):
        df[col] = pd.to_datetime(df[col], utc=True)

# ── Step 5: Calculate run_time (end_time - start_time) in seconds ─────────────────────────────────────
neg_runtime = (df["run_time"] < 0).sum()
print(f"\n[5] run_time already calculated by DuckDB.")
print(f"    Jobs with negative run_time: {neg_runtime:,}")
df = df[df["run_time"] >= 0].copy()

# ── Step 6: Calculate queue_wait in seconds ───────────────────────────────────
neg_wait = (df["queue_wait_sec"] < 0).sum()
print(f"\n[6] queue_wait_sec already calculated by DuckDB.")
print(f"    Jobs with negative queue_wait: {neg_wait:,}")
df = df[df["queue_wait_sec"] >= 0].copy()

# ── Step 7: Convert memory_req from string ──────────────────
def parse_memory_mb(val) -> float:
    """Change string of SLURM memory to numeric MB."""
    if pd.isnull(val):
        return np.nan
    val = str(val).strip().upper()
    match = re.match(r"^([\d.]+)\s*([KMGT]?)$", val)
    if not match:
        return np.nan
    number, unit = float(match.group(1)), match.group(2)
    multipliers  = {"K": 1/1024, "M": 1, "G": 1024, "T": 1024**2, "": 1}
    return number * multipliers.get(unit, 1)

print(f"\n[7] Converting memory_req from string to MB...")
df["mem_req"] = df["memory_req"].apply(parse_memory_mb)
df.drop(columns=["memory_req"], inplace=True)

n_parse_fail = df["mem_req"].isnull().sum()
print(f"    Parsing failures: {n_parse_fail:,}")
print(f"    Examples of values after conversion: "
      f"mean={df['mem_req'].mean()/1024:.1f} GB  "
      f"median={df['mem_req'].median()/1024:.1f} GB")

# ── Step 8: Handle missing memory_req values ──────────────────────────────────────
nan_mem = df["mem_req"].isnull().sum()
print(f"\n[8] mem_req NaNs: {nan_mem:,}")
if nan_mem > 0:
    mem_median = df["mem_req"].median()
    df["mem_req"].fillna(mem_median, inplace=True)
    print(f"    Imputed {nan_mem:,} NaNs with global median ({mem_median/1024:.1f} GB).")

# ── Step 9: Remove physically impossible jobs ─────────────────────────────────────
# processors_req > 128 * nodes_req, so impossible on Kestrel Standard and nodes_req == 0
zero_nodes      = (df["nodes_req"] == 0).sum()
impossible_mask = (
    (df["processors_req"] > CORES_PER_NODE * df["nodes_req"]) |
    (df["nodes_req"] == 0) |
    (df["processors_req"] == 0)
)
n_impossible    = impossible_mask.sum()
print(f"\n[9] Physically impossible jobs "
      f"(processors > 128 x nodes, or nodes==0): {n_impossible:,}")
df = df[~impossible_mask].copy()
print(f"     Rows after removal: {len(df):,}")

# ── Step 10: Remove jobs with run_time == 0 ───────────────────────────────────
zero_rt = (df["run_time"] == 0).sum()
print(f"\n[10] Jobs with run_time == 0: {zero_rt:,}")
df = df[df["run_time"] > 0].copy()
print(f"     Rows after removal: {len(df):,}")

# ── Step 11: Remove jobs with run_time > wallclock_req * tolerance ──────────────
# Jobs where run_time significantly exceeds wallclock_req are recording artefacts
WALLCLOCK_TOLERANCE = 1.10
violations_mask = df["run_time"] > df["wallclock_req"] * WALLCLOCK_TOLERANCE
n_violations    = violations_mask.sum()
print(f"\n[11] Jobs with run_time > wallclock_req x {WALLCLOCK_TOLERANCE}: "
      f"{n_violations:,} ({n_violations/len(df)*100:.2f}%)")
df = df[~violations_mask].copy()
print(f"      Rows after removal: {len(df):,}")

# ── Step 12: Clip and remove mem_req outliers ───────────────────────────
above_max     = (df["mem_req"] > MAX_MEM_PER_NODE_MB).sum()
df["mem_req"] = df["mem_req"].clip(upper=MAX_MEM_PER_NODE_MB)
print(f"\n[12] Jobs with mem_req above physical maximum "
      f"({MAX_MEM_PER_NODE_MB//1024} GB): {above_max:,} → clipped.")

# Remove statistical outliers above the 99.9th percentile
mem_cap      = df["mem_req"].quantile(0.999)
outliers_mem = (df["mem_req"] > mem_cap).sum()
df = df[df["mem_req"] <= mem_cap].copy()
print(f"     Outliers above the 99.9th percentile after clipping "
      f"({mem_cap/1024:.0f} GB): {outliers_mem:,} → removed.")

# ── Step 13: Encode state_simple and qos ──────────────────────────────────
state_map = {"COMPLETED": 0, "TIMEOUT": 1, "OUT_OF_MEMORY": 2, "DEADLINE": 3}
df["state"] = df["state_simple"].map(state_map).astype("int8")
df.drop(columns=["state_simple"], inplace=True)
print(f"\n[13] state_simple → state (int8): {state_map}")

qos_order = {"standby": 0, "normal": 1, "high": 2}
df["qos_enc"] = df["qos"].map(qos_order)
# Impute Unknown with normal (1)
df["qos_enc"] = df["qos_enc"].fillna(1).astype("int8")
df.drop(columns=["qos"], inplace=True)
print(f"     qos → qos_enc (int8): {qos_order}")

# ── Step 14: shared_job_count - impute 0 ────────────────────────────────────
n_missing_shared    = df["shared_job_count"].isnull().sum()
df["shared_job_count"] = df["shared_job_count"].fillna(0).astype("int32")
print(f"\n[14] shared_job_count: {n_missing_shared:,} NaNs → 0 "
      f"(job not shared).")

# ── Step 15: consumed_energy_raw_watt_hours - impute -1 ─────────────────────
# -1 indicates "unknown value", distinguishable from 0
n_missing_energy = df["consumed_energy_raw_watt_hours"].isnull().sum()
df["consumed_energy_raw_watt_hours"] = (
    df["consumed_energy_raw_watt_hours"].fillna(-1).astype("float32")
)
print(f"\n[15] consumed_energy_raw_watt_hours: {n_missing_energy:,} NaNs → -1 "
      f"(unknown value).")

# ── Step 16: Cast types for consistency ──────────────────────────────────────
for col in ["wallclock_req", "run_time", "queue_wait_sec",
            "mem_req", "wallclock_used"]:
    df[col] = df[col].astype("float32")

for col in ["nodes_req", "processors_req", "nodes_used", "processors_used"]:
    df[col] = df[col].astype("int32")

if "gpus_requested" in df.columns:
    df["gpus_requested"] = df["gpus_requested"].fillna(0).astype("int32")
    df.rename(columns={"gpus_requested": "gpus_req"}, inplace=True)

# ── Step 17: Final report ──────────────────────────────────────────────────
print(f"\n{'='*60}")
print(f"  FINAL DATASET: {len(df):,} rows")
print(f"  Columns ({len(df.columns)}): {list(df.columns)}")
print(f"\n  Numerical summary:")
numeric_cols = [
    "wallclock_req", "nodes_req", "processors_req",
    "gpus_req", "mem_req", "run_time", "queue_wait_sec",
    "shared_job_count", "cpu_eff",
    "max_mem_eff", "min_mem_eff", "avg_mem_eff",
]
numeric_cols = [c for c in numeric_cols if c in df.columns]
print(df[numeric_cols].describe().to_string())
print(f"\n  State distribution:\n{df['state'].value_counts().to_string()}")
print(f"  QoS distribution:\n{df['qos_enc'].value_counts().to_string()}")
print(f"{'='*60}")

# ── Save ──────────────────────────────────────────────────────────────────────
df.to_parquet(OUTPUT_PATH, index=False)
print(f"\nSaved to: {OUTPUT_PATH}")
