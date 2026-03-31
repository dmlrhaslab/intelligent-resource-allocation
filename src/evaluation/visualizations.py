"""
Visualization and metrics saving utilities 
===========================================================
All metric keys match EagleHPCEnvWithMetrics.get_metrics() output:
  avg_wait_time_h, avg_turnaround_h, avg_slowdown,
  avg_core_waste_pct, avg_mem_waste_pct, avg_gpu_waste_pct,
  util_standard, util_large, util_huge, util_gpu
"""

import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path
from typing import Dict


# ── Colour palette ────────────────────────────────────────────────────────────
# PPO gets a distinct colour; baselines share a neutral palette.
METHOD_COLORS = {
    "PPO":           "#2ecc71",
    "PPO (Eagle)":   "#2ecc71",
    "FCFS+BestFit":  "#3498db",
    "FCFS+FirstFit": "#5dade2",
    "SJF+BestFit":   "#f39c12",
    "WorstFit":      "#e74c3c",
    "BackfillOnly":  "#e74c3c",
    "Random":        "#95a5a6",
}

def _color(method: str) -> str:
    for key, color in METHOD_COLORS.items():
        if key in method:
            return color
    return "#95a5a6"


# ── Save metrics ──────────────────────────────────────────────────────────────

def save_metrics(metrics_dict: Dict[str, Dict], output_path: str | Path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    clean = {
        method: {k: v for k, v in m.items()
                 if k not in ("completed_jobs_details", "utilization_snapshots")}
        for method, m in metrics_dict.items()
    }
    with open(output_path, "w") as f:
        json.dump(clean, f, indent=2)
    print(f"  Metrics saved: {output_path}")


# ── Main comparison plot ──────────────────────────────────────────────────────

def plot_comparison(metrics_dict: Dict[str, Dict], output_dir: str | Path):
    """
    Produces two figures:
      1. comparison_bar.png   — 6-panel bar chart (main dissertation figure)
      2. comparison_radar.png — radar chart for quick visual summary
      3. utilization.png      — pool utilization breakdown (if data available)
      4. action_dist.png      — action distribution per method (if data available)
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    _plot_bar(metrics_dict, output_dir)
    _plot_radar(metrics_dict, output_dir)
    _plot_pool_utilization(metrics_dict, output_dir)
    _plot_action_distribution(metrics_dict, output_dir)

    print(f"  Plots saved → {output_dir}")


# ── 1. Bar chart ──────────────────────────────────────────────────────────────

def _plot_bar(metrics_dict: Dict[str, Dict], output_dir: Path):
    methods = list(metrics_dict.keys())
    colors  = [_color(m) for m in methods]

    panels = [
        ("avg_wait_time_h",    "Avg wait time (h)",        False),
        ("avg_turnaround_h",   "Avg turnaround (h)",       False),
        ("avg_slowdown",       "Avg slowdown",             False),
        ("avg_core_waste_pct", "Core waste (%)",           False),
        ("avg_mem_waste_pct",  "Memory waste (%)",         False),
        ("jobs_completed",     "Jobs completed",           True),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    fig.suptitle("Scheduling policy comparison — Eagle cluster",
                 fontsize=14, fontweight="bold", y=1.01)

    for ax, (key, label, higher_is_better) in zip(axes.flat, panels):
        values = [metrics_dict[m].get(key, 0) for m in methods]
        bars   = ax.bar(methods, values, color=colors, alpha=0.85,
                        edgecolor="white", linewidth=0.5)

        # Highlight best
        best_idx = int(np.argmax(values) if higher_is_better else np.argmin(values))
        bars[best_idx].set_edgecolor("black")
        bars[best_idx].set_linewidth(2)

        # Value labels
        for bar, v in zip(bars, values):
            h = bar.get_height()
            fmt = f"{v:.0f}" if v >= 100 else f"{v:.2f}"
            ax.text(bar.get_x() + bar.get_width() / 2, h * 1.01,
                    fmt, ha="center", va="bottom", fontsize=8)

        ax.set_title(label, fontsize=11, fontweight="bold")
        ax.set_ylabel(label, fontsize=9)
        ax.tick_params(axis="x", rotation=20, labelsize=8)
        ax.grid(axis="y", alpha=0.3, linestyle="--")
        ax.set_ylim(0, max(values) * 1.18 if max(values) > 0 else 1)

        arrow = "↑ better" if higher_is_better else "↓ better"
        ax.text(0.98, 0.97, arrow, transform=ax.transAxes,
                ha="right", va="top", fontsize=8, color="#666")

    # Legend
    from matplotlib.patches import Patch
    seen = {}
    for m, c in zip(methods, colors):
        label = "PPO agent" if "PPO" in m else "Baseline"
        seen[label] = c
    handles = [Patch(color=c, label=l) for l, c in seen.items()]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles),
               fontsize=9, frameon=False, bbox_to_anchor=(0.5, -0.02))

    plt.tight_layout()
    path = output_dir / "comparison_bar.png"
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Bar chart:   {path.name}")


# ── 2. Radar chart ────────────────────────────────────────────────────────────

def _plot_radar(metrics_dict: Dict[str, Dict], output_dir: Path):
    """
    Radar / spider chart. Metrics are normalised so that 1.0 = worst,
    0.0 = best — so a smaller area means better performance.
    """
    radar_metrics = [
        ("avg_wait_time_h",    "Wait\ntime"),
        ("avg_turnaround_h",   "Turn-\naround"),
        ("avg_slowdown",       "Slow-\ndown"),
        ("avg_core_waste_pct", "Core\nwaste"),
        ("avg_mem_waste_pct",  "Mem\nwaste"),
    ]
    labels = [r[1] for r in radar_metrics]
    keys   = [r[0] for r in radar_metrics]
    N      = len(keys)

    # Raw values per method
    raw = {m: [metrics_dict[m].get(k, 0) for k in keys]
           for m in metrics_dict}

    # Normalise 0–1 across methods (1 = worst)
    col_max = [max(raw[m][i] for m in raw) for i in range(N)]
    col_max = [v if v > 0 else 1 for v in col_max]
    norm    = {m: [raw[m][i] / col_max[i] for i in range(N)] for m in raw}

    angles = [n / N * 2 * np.pi for n in range(N)]
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["25%", "50%", "75%", "100%"], fontsize=7, color="grey")
    ax.grid(color="grey", linestyle="--", linewidth=0.5, alpha=0.5)

    for method, values in norm.items():
        v = values + values[:1]
        ax.plot(angles, v, linewidth=2, color=_color(method), label=method)
        ax.fill(angles, v, alpha=0.08, color=_color(method))

    ax.set_title("Performance radar\n(smaller = better)",
                 fontsize=12, fontweight="bold", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.15), fontsize=9)

    plt.tight_layout()
    path = output_dir / "comparison_radar.png"
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Radar chart: {path.name}")


# ── 3. Pool utilization ───────────────────────────────────────────────────────

def _plot_pool_utilization(metrics_dict: Dict[str, Dict], output_dir: Path):
    pool_keys = ["util_standard", "util_large", "util_huge", "util_gpu"]
    pool_labels = ["Standard", "Large", "Huge", "GPU"]

    # Only include methods that have utilization data
    methods = [m for m in metrics_dict
               if any(k in metrics_dict[m] for k in pool_keys)]
    if not methods:
        return

    x      = np.arange(len(pool_labels))
    width  = 0.8 / max(len(methods), 1)
    offsets = np.linspace(-(len(methods)-1)/2, (len(methods)-1)/2, len(methods))

    fig, ax = plt.subplots(figsize=(10, 5))
    for method, offset in zip(methods, offsets * width):
        vals = [metrics_dict[method].get(k, 0) * 100 for k in pool_keys]
        ax.bar(x + offset, vals, width * 0.9, label=method,
               color=_color(method), alpha=0.85, edgecolor="white")

    ax.set_xticks(x)
    ax.set_xticklabels(pool_labels, fontsize=11)
    ax.set_ylabel("utilization (%)", fontsize=11)
    ax.set_title("Pool utilization by method", fontsize=13, fontweight="bold")
    ax.legend(fontsize=9, frameon=False)
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.set_ylim(0, 110)

    plt.tight_layout()
    path = output_dir / "utilization.png"
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  utilization: {path.name}")


# ── 4. Action distribution ────────────────────────────────────────────────────

def _plot_action_distribution(metrics_dict: Dict[str, Dict], output_dir: Path):
    action_keys   = ["action_standard", "action_large", "action_huge", "action_gpu"]
    action_labels = ["Standard", "Large", "Huge", "GPU"]
    action_colors = ["#3498db", "#f39c12", "#9b59b6", "#2ecc71"]

    methods = [m for m in metrics_dict
               if any(k in metrics_dict[m] for k in action_keys)]
    if not methods:
        return

    fig, axes = plt.subplots(1, len(methods),
                             figsize=(4 * len(methods), 4), sharey=False)
    if len(methods) == 1:
        axes = [axes]

    for ax, method in zip(axes, methods):
        vals = [metrics_dict[method].get(k, 0) * 100 for k in action_keys]
        wedges, texts, autotexts = ax.pie(
            vals, labels=action_labels, colors=action_colors,
            autopct=lambda p: f"{p:.1f}%" if p > 2 else "",
            startangle=90, pctdistance=0.75,
        )
        for t in autotexts:
            t.set_fontsize(9)
        ax.set_title(method, fontsize=10, fontweight="bold")

    fig.suptitle("Action distribution (pool choices)",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    path = output_dir / "action_dist.png"
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Action dist: {path.name}")


# ── utilization time series (single method) ───────────────────────────────────

def plot_utilization_timeseries(snapshots: list, method: str,
                                output_dir: str | Path):
    """
    Plot cluster utilization over simulation time for a single method.
    snapshots = utilization_snapshots from get_metrics()
    """
    if not snapshots:
        return
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    times = [s["time_days"] for s in snapshots]
    util  = [s["utilization"] * 100 for s in snapshots]
    pend  = [s["pending"] for s in snapshots]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6), sharex=True)

    ax1.plot(times, util, linewidth=1, color=_color(method), alpha=0.8)
    ax1.fill_between(times, util, alpha=0.15, color=_color(method))
    ax1.set_ylabel("Cluster utilization (%)", fontsize=10)
    ax1.set_title(f"Cluster utilization over time — {method}",
                  fontsize=12, fontweight="bold")
    ax1.set_ylim(0, 105)
    ax1.grid(alpha=0.3)

    ax2.plot(times, pend, linewidth=1, color="#e74c3c", alpha=0.8)
    ax2.set_ylabel("Pending jobs", fontsize=10)
    ax2.set_xlabel("Simulation time (days)", fontsize=10)
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    safe_name = method.replace("+", "_").replace(" ", "_")
    path = output_dir / f"utilization_ts_{safe_name}.png"
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()