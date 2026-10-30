"""
Visual analysis of the NREL Eagle cleaned workload dataset.
Requires: eagle_data.parquet

Figures generated:
  1.  runtime_estimation.pdf         - Over vs underutilization (run_time / wallclock_req)
  2.  runtime_distribution.pdf       - Runtime CDF + histogram (heavy short-job pattern)
  3.  job_size_nodes.pdf             - Node count distribution (log scale)
  4.  gpu_vs_cpu_jobs.pdf            - GPU vs CPU job breakdown + resource usage
  5.  mem_req_distribution_monthly.pdf - Monthly memory request distribution (0 vs >0)
  6.  job_arrival_interarrival.pdf   - Inter-arrival time distribution & CDF
  7.  temporal_load.pdf               - Monthly job submissions over 2018-2023
  8.  resource_requests_per_node.pdf - CPU cores & memory requested per node
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from matplotlib.ticker import FuncFormatter

# ── Config ────────────────────────────────────────────────────────────────────
INPUT_PATH  = "Eagle_Data/eagle_data.parquet"
FIGURES_DIR = "figures_Doc"

os.makedirs(FIGURES_DIR, exist_ok=True)
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.size": 12,
    "axes.titlesize": 18,
    "axes.labelsize": 16,
 #   "xtick.labelsize": 14,
 #   "ytick.labelsize": 14,
    "legend.fontsize": 12,
})
                     
BOX_KW = dict(
    boxstyle="round,pad=0.3",
    facecolor="white",
    edgecolor="black",
    alpha=1.0
)

def save(name):
    path = os.path.join(FIGURES_DIR, name)
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")

# ── Load dataset ──────────────────────────────────────────────────────────────────────
print("Loading dataset...")
df = pd.read_parquet(INPUT_PATH)
print(f"  {len(df):,} jobs loaded | columns: {list(df.columns)}\n")

# Pre-compute ratio
df["wc_ratio"] = df["run_time"] / df["wallclock_req"].replace(0, np.nan)

# ─────────────────────────────────────────────────────────────────────────────
# 1. RUNTIME ESTIMATION: Over vs Under-utilization
# ─────────────────────────────────────────────────────────────────────────────
print("[v01] Runtime estimation accuracy...")
ratio = df["wc_ratio"].dropna()
# Remove extreme outliers only for visualisatio
ratio_plot = ratio.clip(1e-4, 10)

# Three zones: under (<0.99), perfect (0.99-1.01 tolerance), over (>1.01)
TOLERANCE = 0.01
under   = ratio_plot[ratio_plot < (1 - TOLERANCE)]
perfect = ratio_plot[(ratio_plot >= (1 - TOLERANCE)) & (ratio_plot <= (1 + TOLERANCE))]
over    = ratio_plot[ratio_plot > (1 + TOLERANCE)]
total   = len(ratio_plot)

bins_wc = np.logspace(np.log10(ratio_plot.min()), np.log10(ratio_plot.max()), 120)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Histogram
ax = axes[0]
ax.hist(under,   bins=bins_wc, alpha=0.75, log=True, color="steelblue",       ec="white", lw=0.5,
        label=f"Underutilization: {len(under)/total*100:.1f}%")
ax.hist(perfect, bins=bins_wc, alpha=0.90, log=True, color="mediumseagreen",  ec="white", lw=0.5,
        label=f"Perfect estimate: {len(perfect)/total*100:.1f}%")
ax.hist(over,    bins=bins_wc, alpha=0.75, log=True, color="tomato",          ec="white", lw=0.5,
        label=f"Overutilization: {len(over)/total*100:.1f}%")
ax.axvline(1, color="black", ls="--", lw=1.5)
ax.set_xscale("log")
ax.set_xlabel("runtime / wallclock requested")
ax.set_ylabel("Jobs (log scale)")
ax.set_title("Runtime Estimation Accuracy", fontweight="bold")
ax.legend(loc="upper center", fontsize=10)
ax.grid(axis="y", alpha=0.4)  

# CDF with zone shading
ax = axes[1]
sorted_r = np.sort(ratio_plot)
cdf = np.arange(1, len(sorted_r)+1) / len(sorted_r)
ax.plot(sorted_r, cdf, color="navy", lw=1.5)
ax.axvspan(ratio_plot.min(), 1 - TOLERANCE, alpha=0.08, color="steelblue",      label="Underutilization")
ax.axvspan(1 - TOLERANCE, 1 + TOLERANCE,   alpha=0.25, color="mediumseagreen",  label="Perfect ±1%")
ax.axvspan(1 + TOLERANCE, ratio_plot.max(), alpha=0.08, color="tomato",         label="Overutilization")
ax.axvline(1, color="black", ls="--", lw=1.2)
ax.set_xscale("log")
ax.set_xlabel("runtime / wallclock requested")
ax.set_ylabel("CDF")
ax.set_title("CDF of Runtime Estimation Ratio", fontweight="bold")
ax.legend()
ax.grid(alpha=0.3) 

print(f"  Underutilization (<{1-TOLERANCE:.2f}): {len(under)/total*100:.1f}%  |"
      f"  Perfect: {len(perfect)/total*100:.1f}%  |"
      f"  Overutilization (>{1+TOLERANCE:.2f}): {len(over)/total*100:.1f}%")
plt.tight_layout()
save("fig1_runtime_estimation.pdf")

# ─────────────────────────────────────────────────────────────────────────────
# 2. RUNTIME DISTRIBUTION
# ─────────────────────────────────────────────────────────────────────────────
print("[2] Runtime distribution...")
rt = df["run_time"]

rt_plot = rt.clip(lower=0.1, upper=rt.quantile(0.999))
bins_log = np.logspace(np.log10(rt_plot.min()), np.log10(rt_plot.max()), 150)
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Histogram
ax = axes[0]
ax.hist(rt_plot, bins=bins_log, log=True, color="steelblue", edgecolor="white", lw=0.5)
ax.set_xscale("log")

xmin, xmax = rt_plot.min(), rt_plot.max()
ax.set_xlim(xmin, xmax)

ax.set_xlabel("Run time (seconds, log scale)")
ax.set_ylabel("Jobs (log scale)")
ax.set_title("Runtime Distribution",fontweight="bold")

short = (rt < 300).mean() * 100
ax.text(0.97, 0.95, f"{short:.1f}% jobs < 5 min",
        transform=ax.transAxes, ha="right", va="top",
        bbox=BOX_KW)

ax.grid(axis="y", alpha=0.4)
ax.grid(axis="x", which="both", ls="--", alpha=0.2)

#cdf plot
ax = axes[1]
sorted_rt = np.sort(rt.clip(lower=0.1))
cdf = np.arange(1, len(sorted_rt)+1) / len(sorted_rt)
ax.plot(sorted_rt, cdf, color="navy", lw=1.5)
ax.set_xscale("log")

ax.set_xlim(xmin, xmax)

ax.set_xlabel("Run time (seconds, log scale)")
ax.set_ylabel("CDF")
ax.set_title("CDF of Runtime",fontweight="bold")

for q, c in [(0.5,"gray"), (0.9,"orange"), (0.99,"red")]:
    v = np.quantile(rt, q)
    ax.axvline(max(v, 0.1), ls="--", color=c, lw=2, label=f"p{int(q*100)}={v:.0f}s")

ax.legend(fontsize=12)
ax.grid(alpha=0.3)

plt.tight_layout()
save("fig2_runtime_distribution.pdf")


# ─────────────────────────────────────────────────────────────────────────────
# 3. JOB SIZE
# ─────────────────────────────────────────────────────────────────────────────
print("[3] Job size (nodes)...")
node_counts = df["nodes_req"].value_counts().sort_index()
single = (df["nodes_req"] == 1).mean() * 100

fig, ax = plt.subplots(figsize=(12, 5))
ax.bar(node_counts.index.astype(str), node_counts.values, color="steelblue", width=0.8)
ax.set_yscale("log")
ax.set_xlabel("Nodes requested")
ax.set_ylabel("Jobs (log scale)")
ax.set_title("Distribution of Nodes Requested",fontweight="bold")
ax.text(0.97, 0.95, f"{single:.1f}% single-node jobs",
        transform=ax.transAxes, ha="right", va="top",
        bbox=BOX_KW)
# Only show a subset of x-ticks to avoid crowding
ax.xaxis.set_major_locator(mticker.MaxNLocator(nbins=30, integer=True))
plt.xticks(rotation=45, ha="right", fontsize=10)
plt.tight_layout()
save("fig3_job_size_nodes.pdf")


# ─────────────────────────────────────────────────────────────────────────────
# 4. INTER-ARRIVAL TIME
# ─────────────────────────────────────────────────────────────────────────────
print("[4] Inter-arrival time...")
df_sorted = df.sort_values("submit_time")
inter = df_sorted["submit_time"].diff().dt.total_seconds().dropna()
inter = inter[(inter >= 0) & (inter < inter.quantile(0.999))]

inter_plot = inter.clip(lower=0.1)
bins_log = np.logspace(np.log10(inter_plot.min()), np.log10(inter_plot.max()), 150)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].hist(inter_plot, bins=bins_log, log=True, color="darkorange", edgecolor="white", lw=0.5)
axes[0].set_xscale("log")
xmin, xmax = inter_plot.min(), inter_plot.max()
axes[0].set_xlim(xmin, xmax)
axes[0].set_xlabel("Inter-arrival time (seconds, log scale)")
axes[0].set_ylabel("Jobs (log scale)")
axes[0].set_title("Inter-arrival Time Distribution",fontweight="bold")
burst = (inter == 0).mean() * 100
axes[0].text(0.97, 0.95, f"{burst:.1f}% simultaneous submissions",
             transform=axes[0].transAxes, ha="right", va="top",
             bbox=BOX_KW)
axes[0].grid(axis="y", alpha=0.4)
axes[0].grid(axis="x", which="both", ls="--", alpha=0.2)

sorted_ia = np.sort(inter_plot)
cdf = np.arange(1, len(sorted_ia)+1) / len(sorted_ia)
axes[1].plot(sorted_ia, cdf, color="darkorange", lw=1.5)
axes[1].set_xscale("log")
axes[1].set_xlim(xmin, xmax)
axes[1].set_xlabel("Inter-arrival time (seconds, log scale)")
axes[1].set_ylabel("CDF")
axes[1].set_title("CDF of Inter-arrival Time", fontweight="bold")
axes[1].grid(alpha=0.3)

plt.tight_layout()
save("fig4_job_arrival_interarrival.pdf")


# ─────────────────────────────────────────────────────────────────────────────
# 5. TEMPORAL LOAD
# ─────────────────────────────────────────────────────────────────────────────
print("[5] Temporal load...")
df["month"] = df["submit_time"].dt.to_period("M")
monthly = df.groupby("month").agg(
    job_count=("run_time", "count"),
    total_node_hours=("run_time", lambda x: (x * df.loc[x.index, "nodes_req"]).sum() / 3600)
).reset_index()
monthly["month_str"] = monthly["month"].astype(str)

fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

axes[0].bar(monthly["month_str"], monthly["job_count"], color="#4F6D7A", edgecolor="none")
axes[0].set_ylabel("Job submissions")
axes[0].yaxis.set_major_formatter(
    FuncFormatter(lambda x, p: f"{x/1e3:.0f}k")
)
axes[0].set_title("Monthly Workload - NREL Eagle (2018-2023)",fontweight="bold")

axes[1].bar(monthly["month_str"], monthly["total_node_hours"], color="#34495E", edgecolor="none")
axes[1].set_ylabel("Total node-hours (millions)")
axes[1].set_xlabel("Month")

step = max(1, len(monthly) // 20)
axes[1].set_xticks(range(0, len(monthly), step))
axes[1].set_xticklabels(monthly["month_str"].iloc[::step], rotation=45, ha="right", fontsize=8)

axes[1].yaxis.set_major_formatter(
    FuncFormatter(lambda x, p: f"{x/1e6:.1f}")
)

plt.tight_layout()
save("fig5_temporal_load.pdf")


# ----------------------------------------
# 6. GPU vs CPU jobs & Device Utilization
# ----------------------------------------

print("[6] GPU vs CPU jobs & Device Utilization...")

df["job_type"] = np.where(df["gpus_req"] > 0, "GPU", "CPU")
type_counts = df["job_type"].value_counts()

gpu_jobs = df[df["job_type"] == "GPU"].copy()
GPUS_PER_NODE = 2

if len(gpu_jobs) > 0:
    gpu_jobs["total_gpu_devices"] = gpu_jobs["nodes_req"] * GPUS_PER_NODE

    total_devices = int(gpu_jobs["total_gpu_devices"].sum())
    used_devices  = int(gpu_jobs["gpus_req"].sum())
    idle_devices  = total_devices - used_devices

    cpu_jobs = int(type_counts.get("CPU", 0))
    gpu_job_count = int(type_counts.get("GPU", 0))

    # Percentages
    cpu_pct = 100 * cpu_jobs / len(df)
    gpu_pct = 100 * gpu_job_count / len(df)

    active_pct = 100 * used_devices / total_devices
    idle_pct   = 100 * idle_devices / total_devices

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8), gridspec_kw={"width_ratios": [1.05, 1]})

    # Left: Job Type Distribution
    ax = axes[0]
    labels = ["CPU", "GPU"]
    values = [cpu_jobs, gpu_job_count]
    bars = ax.barh(labels, values, height=0.68, color=["#4C78A8", "#F28E2B"], 
                   edgecolor="white", linewidth=1.5 )

    ax.invert_yaxis()
    # Percentage + absolute count
    ax.text(cpu_jobs + len(df) * 0.015, 0, f"{cpu_pct:.1f}%  ({cpu_jobs:,})",
        va="center", fontsize=12)
    ax.text(gpu_job_count + len(df) * 0.015, 1, f"{gpu_pct:.1f}%  ({gpu_job_count:,})",
        va="center", fontsize=12)
    ax.set_xlim(0, len(df) * 1.12)
    ax.set_xlabel("Number of jobs")
    ax.set_title("Job Type Distribution", fontweight="bold")
    ax.text(0.5, -0.18, f"{len(df):,} total jobs", transform=ax.transAxes,
        ha="center", fontsize=11, color="0.35")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)

    ax.grid(axis="x", linestyle=":", linewidth=1.1, alpha=0.5)
    ax.set_axisbelow(True)

    # Right: GPU Device Utilization
    ax = axes[1]
    values = [used_devices, idle_devices]

    wedges, _ = ax.pie(values, startangle=90, counterclock=False, 
                       colors=["#59A14F", "#BDBDBD"], wedgeprops=dict(
                           width=0.34, edgecolor="white", linewidth=2))

    # Central percentage
    ax.text(0, 0.05, f"{active_pct:.1f}%", ha="center", va="center",
            fontsize=22, fontweight="bold")

    ax.text(0, -0.15, "active GPUs", ha="center",
        va="center", fontsize=11, color="0.35"
    )

    # Active GPU annotation
    ax.annotate(f"Active GPU devices\n{used_devices:,}", xy=(-0.55, -0.55), xytext=(-1.15, -1.10),
                ha="center", va="center", fontsize=12, arrowprops=dict(
                    arrowstyle="-", color="0.45", linewidth=1))

    # Idle GPU annotation
    ax.annotate(f"Idle GPU devices\n{idle_devices:,} ({idle_pct:.1f}%)",
                xy=(-0.48, 0.78), xytext=(-1.05, 1.08), ha="center", va="center",
                fontsize=12, arrowprops=dict(
                    arrowstyle="-", color="0.45", linewidth=1))

    ax.set_title( "GPU Device Utilization", fontweight="bold")

    ax.text(0.5, -0.18, f"{total_devices:,} physical GPU devices allocated", transform=ax.transAxes,
        ha="center", fontsize=11, color="0.35"
    )

    # Layout
    fig.subplots_adjust(left=0.08, right=0.95, top=0.86, bottom=0.18, wspace=0.32)

    save("fig6_gpu_cpu_pies.pdf")

else:
    print("  No GPU jobs found.")

# ----------------------------------------
# 7. Memory Request Distribution (Monthly)
# ----------------------------------------

print("[7] Memory Request Distribution (Monthly)")

df = df.sort_values("submit_time")
df["year_month"] = df["submit_time"].dt.to_period("M")

monthly = df.groupby("year_month").agg(
    total=("mem_req", "count"),
    zero_mem=("mem_req", lambda x: (x == 0).sum()),
    nonzero_mem=("mem_req", lambda x: (x > 0).sum()),
    mean_mem_nonzero=("mem_req", lambda x: x[x > 0].mean() / 1024 if (x > 0).any() else 0),
).reset_index()

monthly["pct_zero"]    = monthly["zero_mem"]    / monthly["total"] * 100
monthly["pct_nonzero"] = monthly["nonzero_mem"] / monthly["total"] * 100
monthly["year_month_str"] = monthly["year_month"].astype(str)

print(
    monthly[
        [
            "year_month_str",
            "total",
            "zero_mem",
            "nonzero_mem",
            "pct_zero",
            "mean_mem_nonzero",
        ]
    ].to_string(index=False)
)

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

ax1.bar(monthly["year_month_str"], monthly["zero_mem"], label="mem_req == 0", color="steelblue")

ax1.bar(monthly["year_month_str"], monthly["nonzero_mem"], label="mem_req > 0", color="coral",
        bottom=monthly["zero_mem"])

ax1.set_ylabel("Number of jobs")
ax1.yaxis.set_major_formatter(
    FuncFormatter(lambda x, p: f"{x/1e3:.0f}k")
)
ax1.set_title("Monthly Job Volume by Memory Requirement",fontweight="bold")
ax1.legend()

ax2.plot(monthly["year_month_str"], monthly["pct_nonzero"], color="coral", marker="o", 
         markersize=3, linewidth=1.5)

ax2.set_ylabel("% of jobs with mem_req > 0")
ax2.set_xlabel("Month")
ax2.set_title("Proportion of jobs with specified memory requirements", fontweight="bold")
ax2.set_ylim(0, 105)
ax2.axhline(100, color="gray", linestyle="--", linewidth=1)

plt.xticks(rotation=45, ha="right", fontsize=7)
plt.tight_layout()

save("fig7_mem_req_distribution_monthly.pdf")

# ─────────────────────────────────────────────────────────────────────────────
# 8. Resource Requests per Node 
# ─────────────────────────────────────────────────────────────────────────────
print("[8] Resource requests per node...")

# CPUs per node
cpu_per_node = (df.loc[df["nodes_req"] > 0, "processors_req"].div(df.loc[df["nodes_req"] > 0, "nodes_req"]))

# Memory per node (GB)
mem_mask = ((df["nodes_req"] > 0) & (df["mem_req"] > 0))

mem_per_node_gb = ( df.loc[mem_mask, "mem_req"].div(1024).div(df.loc[mem_mask, "nodes_req"]))

# Display limits
MAX_CPUS_DISPLAY = 48
MAX_MEM_DISPLAY  = 1024

cpu_plot = cpu_per_node[cpu_per_node <= MAX_CPUS_DISPLAY]
mem_plot = mem_per_node_gb[mem_per_node_gb <= MAX_MEM_DISPLAY]

cpu_outliers = len(cpu_per_node) - len(cpu_plot)
mem_outliers = len(mem_per_node_gb) - len(mem_plot)

# Figure
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Fig1: CPU REQUESTS PER NODE
axes[0].hist(cpu_plot, bins=np.arange(0.5, MAX_CPUS_DISPLAY + 1.5, 1), color="steelblue", 
             edgecolor="white", log=True)

# Physical limit line
axes[0].axvline(36, color="black", linestyle="--", linewidth=2.5, 
                label="Intel Xeon Gold 6154 (36 CPUs/node)")

axes[0].set_xlim(0, MAX_CPUS_DISPLAY)

axes[0].set_xlabel("Requested CPUs cores per node")
axes[0].set_ylabel("Jobs (log scale)")
axes[0].set_title("CPU Cores Requests per Node",fontweight="bold", pad=45)

axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, 1.12), ncol=1,
               frameon=True, fancybox=True, framealpha=0.95, edgecolor="gray")

#axes[0].text(0.7, 0.93, f"{cpu_outliers:,} jobs omitted (> {MAX_CPUS_DISPLAY} CPUs/node)",
#             transform=axes[0].transAxes, ha="right", va="top", fontsize=10.5, bbox=BOX_KW)

# Fig2: MEMORY REQUESTS PER NODE 
axes[1].hist(mem_plot, bins=120, color="#2E8B57", edgecolor="white", log=True)

# Memory thresholds
for thr, label, color in [
    (96,  "standard (96 GB)",  "darkblue"),
    (192, "large (192 GB)", "darkorange"),
    (768, "huge/gpu (768 GB)", "black"),
]:
    axes[1].axvline(thr, color=color, linestyle="--", linewidth=2.5, label=label)

axes[1].set_xlim(0, MAX_MEM_DISPLAY)

axes[1].set_xlabel("Requested memory per node (GB)")
axes[1].set_ylabel("Jobs (log scale)")
axes[1].set_title("Memory Requests per Node",fontweight="bold", pad=45)

axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, 1.12), ncol=3, 
               frameon=True, fancybox=True, framealpha=0.95, edgecolor="gray")

#axes[1].text(0.7, 0.93, f"{mem_outliers:,} jobs omitted (> {MAX_MEM_DISPLAY} GB/node)",
#             transform=axes[1].transAxes, ha="right", va="top", fontsize=10.5, bbox=BOX_KW)

# Same Y scale on both plots
# ymax = max(
#     axes[0].get_ylim()[1],
#     axes[1].get_ylim()[1]
# )

# for ax in axes:
#     ax.set_ylim(1, ymax)

plt.tight_layout()

save("fig8_resource_requests_per_node.pdf")

print("\nAll figures saved to:", FIGURES_DIR)