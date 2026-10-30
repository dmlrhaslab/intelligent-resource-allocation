import os
import pandas as pd

DATA_DIR = "Kestrel_cleaned_data"
OUTPUT_FILE = "dataset_cleaned_analysis_kestrel.txt"

# Find the cleaned Parquet file
files = [f for f in os.listdir(DATA_DIR) if f.endswith("cleaned.parquet")]

if not files:
    raise FileNotFoundError(
        "No cleaned Parquet file found in Kestrel_cleaned_data"
    )

file_path = os.path.join(DATA_DIR, files[0])

df = pd.read_parquet(file_path)

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:

    f.write(f"Analysing file: {file_path}\n\n")

    # ===== HEAD =====
    f.write("===== FIRST 50 ROWS =====\n")
    f.write(df.head(50).to_string())
    f.write("\n\n")

    # ===== DIMENSION =====
    f.write("===== DATASET DIMENSION =====\n")
    f.write(f"Rows: {df.shape[0]:,}\n")
    f.write(f"Columns: {df.shape[1]}\n\n")

    # ===== DATA TYPES =====
    f.write("===== DATA TYPES =====\n")
    f.write(df.dtypes.to_string())
    f.write("\n\n")

    # ===== NUMERICAL DESCRIPTIVE STATISTICS =====
    f.write("===== DESCRIPTIVE STATISTICS (NUMERICAL) =====\n")
    f.write(df.describe().to_string())
    f.write("\n\n")

    # ===== MISSING VALUES =====
    f.write("===== MISSING VALUES =====\n")

    missing = df.isnull().sum()
    missing = missing[missing > 0]

    if len(missing) == 0:
        f.write("No missing values.\n")
    else:
        f.write(missing.to_string())

    f.write("\n\n")

    # ===== UNIQUE VALUES =====
    f.write("===== NUMBER OF UNIQUE VALUES =====\n")

    for col in df.columns:
        f.write(f"{col}: {df[col].nunique():,}\n")

    f.write("\n")

    # ===== STATES =====
    if "state" in df.columns:
        f.write("===== JOB STATES =====\n")

        states = df["state"].value_counts(dropna=False)
        total = len(df)

        for state, count in states.items():
            perc = count * 100.0 / total
            f.write(f"{state}: {count:,} ({perc:.2f}%)\n")

        f.write("\n")

    # ===== QOS =====
    if "qos_enc" in df.columns:
        f.write("===== QOS =====\n")

        qos = df["qos_enc"].value_counts(dropna=False).sort_index()
        total = len(df)

        for q, count in qos.items():
            perc = count * 100.0 / total
            f.write(f"{q}: {count:,} ({perc:.2f}%)\n")

        f.write("\n")

    # ===== MEMORY =====
    if "mem_req" in df.columns:
        f.write("===== MEMORY REQUEST =====\n")

        mem_zero = (
            df["mem_req"].isna() |
            (df["mem_req"] == 0)
        ).sum()

        total = len(df)
        perc = mem_zero * 100.0 / total

        f.write(
            f"Jobs with missing/zero mem_req: "
            f"{mem_zero:,} ({perc:.2f}%)\n"
        )

        f.write("\n")

    # ===== RESOURCE REQUEST DISTRIBUTIONS =====
    f.write("===== RESOURCE REQUEST DISTRIBUTIONS =====\n")

    resource_columns = [
        "nodes_req",
        "processors_req",
        "mem_req",
        "gpus_req",
        "wallclock_req",
        "run_time",
        "queue_wait_sec",
    ]

    for col in resource_columns:
        if col not in df.columns:
            continue

        series = df[col].dropna()

        if series.empty:
            continue

        percentiles = series.quantile(
            [0.50, 0.90, 0.95, 0.99]
        )

        f.write(f"\n--- {col} ---\n")
        f.write(f"Min:    {series.min():.4f}\n")
        f.write(f"Mean:   {series.mean():.4f}\n")
        f.write(f"Median: {percentiles.loc[0.50]:.4f}\n")
        f.write(f"P90:    {percentiles.loc[0.90]:.4f}\n")
        f.write(f"P95:    {percentiles.loc[0.95]:.4f}\n")
        f.write(f"P99:    {percentiles.loc[0.99]:.4f}\n")
        f.write(f"Max:    {series.max():.4f}\n")

    f.write("\n")

    # ===== ZERO / SINGLE-NODE JOBS =====
    f.write("===== JOB SIZE DISTRIBUTION =====\n")

    if "nodes_req" in df.columns:
        single_node = (df["nodes_req"] == 1).sum()
        total = len(df)

        f.write(
            f"Single-node jobs: "
            f"{single_node:,} ({single_node * 100.0 / total:.2f}%)\n"
        )

    if "nodes_req" in df.columns:
        multi_node = (df["nodes_req"] > 1).sum()

        f.write(
            f"Multi-node jobs: "
            f"{multi_node:,} ({multi_node * 100.0 / total:.2f}%)\n"
        )

    f.write("\n")

    # ===== GPU USAGE =====
    if "gpus_req" in df.columns:
        f.write("===== GPU USAGE =====\n")

        total = len(df)

        gpu_jobs = (df["gpus_req"] > 0).sum()
        cpu_only = (df["gpus_req"] == 0).sum()

        f.write(
            f"GPU jobs: "
            f"{gpu_jobs:,} ({gpu_jobs * 100.0 / total:.2f}%)\n"
        )

        f.write(
            f"CPU-only jobs: "
            f"{cpu_only:,} ({cpu_only * 100.0 / total:.2f}%)\n"
        )

        f.write("\n")

        f.write("GPU request distribution:\n")
        f.write(df["gpus_req"].value_counts().sort_index().to_string())

        f.write("\n\n")

    # ===== CORRELATION =====
    numeric_df = df.select_dtypes(include=["number"])

    if numeric_df.shape[1] > 1:
        f.write("===== NUMERICAL CORRELATION MATRIX =====\n")
        f.write(numeric_df.corr().to_string())
        f.write("\n")
    else:
        f.write(
            "No sufficient numerical columns for correlation analysis.\n"
        )

print(
    f"Analysis completed. Results saved to '{OUTPUT_FILE}'."
)