"""
Visual analysis of the NREL Kestrel workload.

Plots generated:
  v01_runtime_estimation.pdf          - Wallclock over/under-utilization (hist + CDF)
  v02_runtime_distribution.pdf        - Runtime CDF + histogram (short-job pattern)
  v03_job_size_nodes.pdf              - Distribution of requested nodes (log scale)
  v04_interarrival_time.pdf           - Inter-arrival time (hist + CDF)
  v05_temporal_load.pdf               - Monthly submissions + node-hours
  v06_gpu_cpu_pies.pdf                - Pie job type + GPU device utilization
  v07_resource_requests_per_node.pdf  - CPU and memory requested per node
  v08_cpu_mem_efficiency.pdf          - CPU/memory efficiency by partition
  

Requirements: duckdb, matplotlib, numpy, pandas, seaborn, re
"""

import os
import re
import duckdb
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import warnings

warnings.filterwarnings("ignore")

# ── Config ────────────────────────────────────────────────────────────────────
PATH      = "Kestrel_Data/**/*.parquet"
SAVE_PATH = "Kestrel_figures_doc/"
con       = duckdb.connect()

os.makedirs(SAVE_PATH, exist_ok=True)

NS_TO_H  = 1e9 * 3600.0    # nanosseconds → hours
NS_TO_S  = 1e9             # nanosseconds → seconds

# ── Style  ────────────────────────────────────────────────────
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.size": 12,
    "axes.titlesize": 18,
    "axes.labelsize": 16,
    "legend.fontsize": 12,
})

PALETTE = [
    "steelblue",        # 0
    "darkorange",       # 1
    "mediumseagreen",   # 2
    "tomato",           # 3
    "mediumpurple",     # 4
    "goldenrod",        # 5
    "#4F6D7A",          # 6
    "#34495E",          # 7
]

BOX_KW = dict(
    boxstyle="round,pad=0.3",
    facecolor="white",
    edgecolor="black",
    alpha=1.0
)


def q(sql):       return con.execute(sql).fetchdf()
def fmt_k(x, _): return f"{x/1e3:.0f}k"  if x >= 1e3 else f"{x:.0f}"
def fmt_m(x, _): return f"{x/1e6:.1f}M"  if x >= 1e6 else (f"{x/1e3:.0f}k" if x >= 1e3 else f"{x:.0f}")


def save(fig, name):
    fig.savefig(name, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ {name}")


def parse_mem_gb(s):
    """Convert '2366M', '85G', '246064M' → GB (float)."""
    if not isinstance(s, str):
        return np.nan
    s = s.strip().upper()
    m = re.match(r"^(\d+(?:\.\d+)?)\s*([MGT]?)$", s)
    if not m:
        return np.nan
    val, unit = float(m.group(1)), m.group(2)
    return val / 1024 if unit == "M" else val if unit == "G" else val * 1024


# ── Single vs multi-node summary ──────────────────────────────────────────────
df_nc = q(f"""
SELECT
    CASE
        WHEN nodes_req = 1 THEN 'Single-node'
        ELSE 'Multi-node'
    END AS job_type,

    COUNT(*) AS jobs,
    SUM(wallclock_used / {NS_TO_H} * nodes_req) AS node_hours

FROM read_parquet('{PATH}', union_by_name=True)

GROUP BY job_type;
""")

df_nc["job_pct"] = 100 * df_nc["jobs"] / df_nc["jobs"].sum()
df_nc["nodehour_pct"] = 100 * df_nc["node_hours"] / df_nc["node_hours"].sum()

print(df_nc)


# ════════════════════════════════════════════════════════════════════════════
# v01 - WALLCLOCK ESTIMATION ACCURACY
# ════════════════════════════════════════════════════════════════════════════
print("[v01] Wallclock estimation accuracy …")

df_wc = q(f"""
    SELECT
        CAST(wallclock_used AS DOUBLE) /
        NULLIF(CAST(wallclock_req  AS DOUBLE), 0) AS wc_ratio
    FROM read_parquet('{PATH}', union_by_name=True)
    WHERE wallclock_req  > 0
      AND wallclock_used > 0
""")

TOLERANCE = 0.01
ratio_plot = df_wc["wc_ratio"].dropna().clip(1e-4, 10)

under   = ratio_plot[ratio_plot < (1 - TOLERANCE)]
perfect = ratio_plot[(ratio_plot >= (1 - TOLERANCE)) & (ratio_plot <= (1 + TOLERANCE))]
over    = ratio_plot[ratio_plot > (1 + TOLERANCE)]
total   = len(ratio_plot)

bins_wc = np.logspace(np.log10(ratio_plot.min()), np.log10(ratio_plot.max()), 120)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

ax = axes[0]
ax.hist(under,   bins=bins_wc, alpha=0.75, log=True, color="steelblue", ec="white", lw=0.5,
        label=f"Underutilization: {len(under)/total*100:.1f}%")
ax.hist(perfect, bins=bins_wc, alpha=0.90, log=True, color="mediumseagreen", ec="white", lw=0.5,
        label=f"Perfect estimate: {len(perfect)/total*100:.1f}%")
ax.hist(over,    bins=bins_wc, alpha=0.75, log=True, color="tomato", ec="white", lw=0.5,
        label=f"Overutilization:  {len(over)/total*100:.1f}%")
ax.axvline(1, color="black", ls="--", lw=1.5)
ax.set_xscale("log")
ax.set_xlabel("runtime / wallclock requested")
ax.set_ylabel("Jobs (log scale)")
ax.set_title("Runtime Estimation Accuracy", fontweight="bold")
ax.legend(fontsize=9)
ax.grid(axis="y", alpha=0.4)

ax = axes[1]
sorted_r = np.sort(ratio_plot)
cdf = np.arange(1, len(sorted_r) + 1) / len(sorted_r)
ax.plot(sorted_r, cdf, color="navy", lw=1.5)
ax.axvspan(ratio_plot.min(), 1 - TOLERANCE, alpha=0.08, color="steelblue",      label="Underutilization")
ax.axvspan(1 - TOLERANCE,   1 + TOLERANCE,  alpha=0.25, color="mediumseagreen", label="Perfect ±1%")
ax.axvspan(1 + TOLERANCE,   ratio_plot.max(), alpha=0.08, color="tomato",       label="Overutilization")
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
fig.tight_layout()
save(fig, f"{SAVE_PATH}v01_runtime_estimation.pdf")


# ════════════════════════════════════════════════════════════════════════════
# v02 - RUNTIME DISTRIBUTION
# ════════════════════════════════════════════════════════════════════════════
print("[v02] Runtime distribution …")

df_rt = q(f"""
    SELECT wallclock_used / {NS_TO_S} AS run_time_s
    FROM read_parquet('{PATH}', union_by_name=True)
    WHERE wallclock_used IS NOT NULL AND wallclock_used >= 0
""")

rt_full = df_rt["run_time_s"]
rt_plot = rt_full.clip(lower=0.1, upper=rt_full.quantile(0.999))
bins_log = np.logspace(np.log10(rt_plot.min()), np.log10(rt_plot.max()), 150)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

ax = axes[0]
ax.hist(rt_plot, bins=bins_log, log=True, color="steelblue", edgecolor="white", lw=0.5)
ax.set_xscale("log")

xmin, xmax = rt_plot.min(), rt_plot.max()
ax.set_xlim(xmin, xmax)

ax.set_xlabel("Run Time (seconds, log scale)")
ax.set_ylabel("Jobs (log scale)")
ax.set_title("Runtime Distribution", fontweight="bold")

short = (rt_full < 300).mean() * 100
ax.text(0.97, 0.95, f"{short:.1f}% jobs < 5 min",
        transform=ax.transAxes, ha="right", va="top", bbox=BOX_KW)

ax.grid(axis="y", alpha=0.4)
ax.grid(axis="x", which="both", ls="--", alpha=0.2)

ax = axes[1]
sorted_rt = np.sort(rt_full.clip(lower=0.1))
cdf = np.arange(1, len(sorted_rt) + 1) / len(sorted_rt)
ax.plot(sorted_rt, cdf, color="navy", lw=1.5)
ax.set_xscale("log")
ax.set_xlim(xmin, xmax)
ax.set_xlabel("Run Time (seconds, log scale)")
ax.set_ylabel("CDF")
ax.set_title("CDF of Runtime", fontweight="bold")

for qt, c in [(0.5, "gray"), (0.9, "orange"), (0.99, "red")]:
    v = np.quantile(rt_full, qt)
    ax.axvline(max(v, 0.1), ls="--", color=c, lw=1.5, label=f"p{int(qt*100)}={v:.0f}s")

ax.legend()
ax.grid(alpha=0.3)

fig.tight_layout()
save(fig, f"{SAVE_PATH}v02_runtime_distribution.pdf")


# ════════════════════════════════════════════════════════════════════════════
# v03 - JOB SIZE: NODES
# ════════════════════════════════════════════════════════════════════════════
print("[v03] Job size - nodes …")

df_n = q(f"""
    SELECT nodes_req, COUNT(*) AS freq
    FROM read_parquet('{PATH}', union_by_name=True)
    WHERE nodes_req IS NOT NULL AND nodes_req > 0
    GROUP BY nodes_req
    ORDER BY nodes_req
""")

cap = int(np.percentile(np.repeat(df_n.nodes_req, df_n.freq.clip(upper=1_000_000)), 99))
df_n = df_n[df_n.nodes_req <= cap]

total_n    = df_n.freq.sum()
pct_1      = df_n.loc[df_n.nodes_req == 1, "freq"].sum() / total_n * 100
pct_below8 = df_n.loc[df_n.nodes_req < 8, "freq"].sum() / total_n * 100

fig, ax = plt.subplots(figsize=(12, 5))
ax.bar(df_n.nodes_req, df_n.freq, color="cornflowerblue", width=0.85)
ax.set_yscale("log")
ax.set_xlabel("Nodes Requested per Job")
ax.set_ylabel("Number of Jobs (log scale)")
ax.set_title(f"Distribution of Nodes Requested per Job  (p99 cap = {cap} nodes)", fontweight="bold")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(fmt_m))
ax.grid(axis="y", alpha=0.5)
ax.set_xlim(0, cap + 1)
ax.text(0.97, 0.95,
        f"1 node:   {pct_1:.1f}%\n<8 nodes: {pct_below8:.1f}%",
        transform=ax.transAxes, ha="right", va="top", bbox=BOX_KW)
fig.tight_layout()
save(fig, f"{SAVE_PATH}v03_job_size_nodes.pdf")


# ════════════════════════════════════════════════════════════════════════════
# v04 - INTER-ARRIVAL TIME
# ════════════════════════════════════════════════════════════════════════════
print("[v04] Inter-arrival time …")

df_arr = q(f"""
    SELECT submit_time
    FROM read_parquet('{PATH}', union_by_name=True)
    WHERE submit_time IS NOT NULL
""")

df_arr["submit_time"] = pd.to_datetime(df_arr["submit_time"], utc=True)
df_arr = df_arr.sort_values("submit_time")
inter = df_arr["submit_time"].diff().dt.total_seconds().dropna()
inter = inter[(inter >= 0) & (inter < inter.quantile(0.999))]

inter_plot = inter.clip(lower=0.1)
bins_log = np.logspace(np.log10(inter_plot.min()), np.log10(inter_plot.max()), 150)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].hist(inter_plot, bins=bins_log, log=True, color="darkorange", edgecolor="white", lw=0.5)
axes[0].set_xscale("log")
xmin, xmax = inter_plot.min(), inter_plot.max()
axes[0].set_xlim(xmin, xmax)
axes[0].set_xlabel("Inter-arrival Time (seconds, log scale)")
axes[0].set_ylabel("Jobs (log scale)")
axes[0].set_title("Inter-arrival Time Distribution", fontweight="bold")
burst = (inter == 0).mean() * 100
axes[0].text(0.97, 0.95, f"{burst:.1f}% simultaneous submissions",
             transform=axes[0].transAxes, ha="right", va="top", bbox=BOX_KW)
axes[0].grid(axis="y", alpha=0.4)
axes[0].grid(axis="x", which="both", ls="--", alpha=0.2)

sorted_ia = np.sort(inter_plot)
cdf = np.arange(1, len(sorted_ia) + 1) / len(sorted_ia)
axes[1].plot(sorted_ia, cdf, color="darkorange", lw=1.5)
axes[1].set_xscale("log")
axes[1].set_xlim(xmin, xmax)
axes[1].set_xlabel("Inter-arrival Time (seconds, log scale)")
axes[1].set_ylabel("CDF")
axes[1].set_title("CDF of Inter-arrival Time", fontweight="bold")
axes[1].grid(alpha=0.3)

fig.tight_layout()
save(fig, f"{SAVE_PATH}v04_interarrival_time.pdf")


# ════════════════════════════════════════════════════════════════════════════
# v05 - TEMPORAL LOAD
# ════════════════════════════════════════════════════════════════════════════
print("[v05] Temporal load …")

df_tl = q(f"""
    SELECT
        DATE_TRUNC('month', submit_time::TIMESTAMP) AS month,
        COUNT(*)                                     AS job_count,
        SUM(nodes_req * wallclock_used / {NS_TO_H})  AS node_hours
    FROM read_parquet('{PATH}', union_by_name=True)
    WHERE submit_time IS NOT NULL
      AND nodes_req      > 0
      AND wallclock_used > 0
    GROUP BY DATE_TRUNC('month', submit_time::TIMESTAMP)
    ORDER BY month
""")

df_tl["month"] = pd.to_datetime(df_tl["month"]).dt.tz_localize(None)
df_tl["month_str"] = df_tl["month"].dt.strftime("%Y-%m")

fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

axes[0].bar(df_tl["month_str"], df_tl["job_count"], color="#4F6D7A", edgecolor="none")
axes[0].set_ylabel("Job submissions")
axes[0].set_title("Monthly Workload - NREL Kestrel (2023-2025)", fontweight="bold")
axes[0].yaxis.set_major_formatter(mticker.FuncFormatter(fmt_k))
axes[0].grid(axis="y", alpha=0.4)

axes[1].bar(df_tl["month_str"], df_tl["node_hours"] / 1e6, color="#34495E", edgecolor="none")
axes[1].set_ylabel("Total node-hours (millions)")
axes[1].set_xlabel("Month")
axes[1].grid(axis="y", alpha=0.4)

step = max(1, len(df_tl) // 20)
axes[1].set_xticks(range(0, len(df_tl), step))
axes[1].set_xticklabels(df_tl["month_str"].iloc[::step], rotation=45, ha="right", fontsize=8)

fig.tight_layout()
save(fig, f"{SAVE_PATH}v05_temporal_load.pdf")

# ════════════════════════════════════════════════════════════════════════════
# v06 - GPU vs CPU JOBS + DEVICE UTILIZATION
# ════════════════════════════════════════════════════════════════════════════
print("[v06] GPU vs CPU jobs + device utilization …")

GPUS_PER_NODE = 4   # H100 nodes Kestrel

df_pie = q(f"""
    SELECT
        CASE WHEN gpus_requested > 0 THEN 'GPU' ELSE 'CPU' END AS job_type,
        gpus_requested,
        gpu_nodes_occupied
    FROM read_parquet('{PATH}', union_by_name=True)
""")

type_counts = df_pie["job_type"].value_counts()
gpu_jobs = df_pie[df_pie["job_type"] == "GPU"].copy()
gpu_jobs["total_gpu_devices"] = gpu_jobs["gpu_nodes_occupied"].fillna(0) * GPUS_PER_NODE

total_devices = int(gpu_jobs["total_gpu_devices"].sum())
used_devices = int(gpu_jobs["gpus_requested"].fillna(0).sum())
idle_devices = max(total_devices - used_devices, 0)

cpu_jobs = int(type_counts.get("CPU", 0))
gpu_job_count = int(type_counts.get("GPU", 0))

cpu_pct = 100 * cpu_jobs / len(df_pie)
gpu_pct = 100 * gpu_job_count / len(df_pie)
active_pct = 100 * used_devices / total_devices if total_devices else 0
idle_pct = 100 * idle_devices / total_devices if total_devices else 0

fig, axes = plt.subplots(
    1, 2, figsize=(14, 5.8),
    gridspec_kw={"width_ratios": [1.05, 1]}
)

# --- Job Type Distribution ---

ax = axes[0]
labels = ["CPU", "GPU"]
values = [cpu_jobs, gpu_job_count]

ax.barh(
    labels, values, height=0.68,
    color=["#4C78A8", "#F28E2B"],
    edgecolor="white", linewidth=1.5)
ax.invert_yaxis()

ax.text(
    cpu_jobs + len(df_pie) * 0.015, 0,
    f"{cpu_pct:.1f}%  ({cpu_jobs:,})",
    va="center", fontsize=12)
ax.text(
    gpu_job_count + len(df_pie) * 0.015, 1,
    f"{gpu_pct:.1f}%  ({gpu_job_count:,})",
    va="center", fontsize=12)

ax.set_xlim(0, len(df_pie) * 1.12)
ax.set_xlabel("Number of jobs")
ax.set_title("Job Type Distribution", fontweight="bold")

ax.text(
    0.5, -0.18, f"{len(df_pie):,} total jobs",
    transform=ax.transAxes, ha="center",
    fontsize=12, color="0.35")

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_visible(False)
ax.tick_params(axis="y", length=0)
ax.grid(axis="x", linestyle=":", linewidth=1.1, alpha=0.5)
ax.set_axisbelow(True)

# --- GPU Device Utilization ---

ax = axes[1]

if total_devices > 0:
    ax.pie(
        [used_devices, idle_devices],
        startangle=90, counterclock=False,
        colors=["#59A14F", "#BDBDBD"],
        wedgeprops=dict(width=0.34, edgecolor="white", linewidth=2))

    ax.text(
        0, 0.05, f"{active_pct:.1f}%",
        ha="center", va="center",
        fontsize=22)
    ax.text(
        0, -0.15, "active GPUs",
        ha="center", va="center",
        fontsize=11, color="0.35")

    ax.annotate(
        f"Active GPU devices\n{used_devices:,}",
        xy=(0.72, -0.30),
        xytext=(1.05, -1.05),
        ha="center", va="center",
        fontsize=11,
        arrowprops=dict(
            arrowstyle="-",
            color="0.45",
            linewidth=1
        )
    )

    ax.annotate(
        f"Idle GPU devices\n{idle_devices:,} ({idle_pct:.1f}%)",
        xy=(-0.48, 0.78), xytext=(-1.05, 1.08),
        ha="center", va="center",
        fontsize=12,
        arrowprops=dict(arrowstyle="-", color="0.45", linewidth=1)
    )

    ax.set_title("GPU Device Utilization", fontweight="bold")

    ax.text(
        0.5, -0.18, f"{total_devices:,} physical GPU devices allocated",
        transform=ax.transAxes, ha="center",
        fontsize=12, color="0.35")
else:
    ax.text(0.5, 0.5, "No GPU device data",
            ha="center", va="center",
            transform=ax.transAxes, fontsize=12)
    ax.set_title("GPU Device Utilization", fontsize=13, fontweight="bold")

# --- Layout ---

fig.subplots_adjust(
    left=0.08, right=0.95,
    top=0.86, bottom=0.18,
    wspace=0.32)

save(fig, f"{SAVE_PATH}v06_gpu_cpu_pies.pdf")


# ════════════════════════════════════════════════════════════════════════════
# v07 - RESOURCE REQUESTS PER NODE
# ════════════════════════════════════════════════════════════════════════════
print("[v07] Resource requests per node...")

df_res = q(f"""
    SELECT
        CAST(processors_req AS DOUBLE) AS processors_req,
        CAST(nodes_req AS DOUBLE) AS nodes_req,

        CASE
            WHEN memory_req LIKE '%T'
                THEN CAST(REPLACE(memory_req,'T','') AS DOUBLE) * 1024

            WHEN memory_req LIKE '%G'
                THEN CAST(REPLACE(memory_req,'G','') AS DOUBLE)

            WHEN memory_req LIKE '%M'
                THEN CAST(REPLACE(memory_req,'M','') AS DOUBLE) / 1024

            WHEN memory_req IS NULL
                THEN NULL

            ELSE CAST(memory_req AS DOUBLE) / 1024
        END AS mem_req_gb

    FROM read_parquet('{PATH}', union_by_name=True)
    WHERE nodes_req > 0
""")

cpu_per_node = df_res["processors_req"] / df_res["nodes_req"]

mem_mask = df_res["mem_req_gb"] > 0
mem_per_node_gb = (
    df_res.loc[mem_mask, "mem_req_gb"] / df_res.loc[mem_mask, "nodes_req"]
)

MAX_CPUS_DISPLAY = 160
MAX_MEM_DISPLAY  = 2048

cpu_plot = cpu_per_node[cpu_per_node <= MAX_CPUS_DISPLAY]
mem_plot = mem_per_node_gb[mem_per_node_gb <= MAX_MEM_DISPLAY]

cpu_outliers = len(cpu_per_node) - len(cpu_plot)
mem_outliers = len(mem_per_node_gb) - len(mem_plot)

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# --- CPU requests per node ---
axes[0].hist(
    cpu_plot,
    bins=np.arange(0.5, MAX_CPUS_DISPLAY + 1.5, 1),
    color="steelblue",
    edgecolor="white",
    log=True
)

for thr, label, color in [
    (104, " Intel Sapphire Rapids (104 cores/node)", "darkorange"),
    (128, " AMD Genoa (128 cores/node)",             "black"),
]:
    axes[0].axvline(thr, color=color, linestyle="--", linewidth=2.5, label=label)

axes[0].set_xlim(0, MAX_CPUS_DISPLAY)
axes[0].set_xlabel("Requested CPU cores per node")
axes[0].set_ylabel("Jobs (log scale)")
axes[0].set_title("CPU Core Requests per Node", fontweight="bold", pad=70)
axes[0].legend(
    loc="upper center", bbox_to_anchor=(0.5, 1.24), ncol=1,
    frameon=True, fancybox=True, framealpha=0.95, edgecolor="gray"
)
# axes[0].text(
#     0.99, 0.95,
#     f"{cpu_outliers:,} jobs omitted\n(> {MAX_CPUS_DISPLAY} CPUs/node)",
#     transform=axes[0].transAxes, ha="right", va="top", fontsize=7.5,
#     bbox=BOX_KW
# )

# --- Memory requests per node ---
axes[1].hist(mem_plot, bins=120, color="mediumseagreen", edgecolor="white", log=True)

for thr, label, color in [
    (256,  "cpu_standard (256 GB)",  "darkblue"),
    (384,  "gpu_384 (384 GB)",       "darkorange"),
    (768,  "gpu_768 (768 GB)",       "darkgreen"),
    (1024, "cpu_bigmem (1024 GB)",   "black"),
    (1536, "gpu_1536 (1536 GB)",     "darkred"),
]:
    axes[1].axvline(thr, color=color, linestyle="--", linewidth=2.5, label=label)

axes[1].set_xlim(0, MAX_MEM_DISPLAY)
axes[1].set_xlabel("Requested memory per node (GB)")
axes[1].set_ylabel("Jobs (log scale)")
axes[1].set_title("Memory Requests per Node", fontweight="bold", pad=70)
axes[1].legend(
    loc="upper center", bbox_to_anchor=(0.5, 1.24), ncol=3,
    frameon=True, fancybox=True, framealpha=0.95, edgecolor="gray"
)
# axes[1].text(
#     0.97, 0.95,
#     f"{mem_outliers:,} jobs omitted\n(> {MAX_MEM_DISPLAY} GB/node)",
#     transform=axes[1].transAxes, ha="right", va="top", fontsize=7.5,
#     bbox=BOX_KW
# )

ymax = max(axes[0].get_ylim()[1], axes[1].get_ylim()[1])
for ax in axes:
    ax.set_ylim(1, ymax)

fig.tight_layout(rect=[0, 0, 1, 0.92])
save(fig, f"{SAVE_PATH}v07_resource_requests_per_node.pdf")

del df_res, cpu_per_node, mem_per_node_gb, cpu_plot, mem_plot


# ════════════════════════════════════════════════════════════════════════════
# v08 - CPU & MEMORY EFFICIENCY BY PARTITION
# ════════════════════════════════════════════════════════════════════════════
print("[v08] CPU & Memory efficiency by partition …")

df_eff = q(f"""
    SELECT partition, cpu_eff, avg_mem_eff
    FROM read_parquet('{PATH}', union_by_name=True)
    WHERE state_simple = 'COMPLETED'
      AND cpu_eff BETWEEN 0 AND 1
      AND avg_mem_eff BETWEEN 0 AND 1
""")

main_parts = ["standard", "short", "gpu-h100", "shared", "standard-stdby", "debug"]
df_eff["partition_group"] = df_eff["partition"].apply(
    lambda x: x if x in main_parts else "others"
)

partition_order = main_parts + ["others"]
colors = PALETTE[:6] + ["gray"]

bins_eff = np.linspace(0, 1, 50)

cpu_means = {part: df_eff[df_eff.partition_group == part]["cpu_eff"].mean() for part in partition_order}
mem_means = {part: df_eff[df_eff.partition_group == part]["avg_mem_eff"].mean() for part in partition_order}

cpu_labels = [f"{part} (mean: {cpu_means[part]:.2f})" for part in partition_order]
mem_labels = [f"{part} (mean: {mem_means[part]:.2f})" for part in partition_order]

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

cpu_data = [df_eff[df_eff.partition_group == part]["cpu_eff"].dropna().values for part in partition_order]
mem_data = [df_eff[df_eff.partition_group == part]["avg_mem_eff"].dropna().values for part in partition_order]

ax = axes[0]
ax.hist(cpu_data, bins=bins_eff, stacked=True, color=colors, edgecolor="white", lw=0.5,
        log=True, label=cpu_labels)
ax.set_xlabel("CPU Efficiency (0-1)")
ax.set_ylabel("Jobs (log scale)")
ax.set_title("CPU Efficiency Distribution by Partition", fontweight="bold")
ax.legend(fontsize=8.7, loc="upper center")
ax.grid(axis="y", alpha=0.4)

ax = axes[1]
ax.hist(mem_data, bins=bins_eff, stacked=True, color=colors, edgecolor="white", lw=0.5,
        log=True, label=mem_labels)
ax.set_xlabel("Memory Efficiency (0-1)")
ax.set_ylabel("Jobs (log scale)")
ax.set_title("Memory Efficiency Distribution by Partition", fontweight="bold")
ax.legend(fontsize=9, loc="upper right")
ax.grid(axis="y", alpha=0.4)

fig.tight_layout()
save(fig, f"{SAVE_PATH}v08_cpu_mem_efficiency.pdf")

print("\n Done! All 8 plots saved to", SAVE_PATH)