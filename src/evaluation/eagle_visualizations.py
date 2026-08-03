"""
Visualization and metrics saving utilities
===========================================================
All metric keys match EagleHPCEnvWithMetrics.get_metrics() output:
  avg_wait_time_h, avg_turnaround_h, avg_slowdown,
  avg_core_waste_pct, avg_mem_waste_pct, avg_gpu_waste_pct,
  util_standard, util_large, util_huge, util_gpu,
  invalid_action_rate, throughput_jobs_per_hour,
  wait_time_std_h, p95_wait_time_h, jain_fairness_index
"""

import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict
from matplotlib.patches import Patch


# ── Colour palette ────────────────────────────────────────────────────────────
METHOD_COLORS = {
    "PPO":           "#2ecc71",  # verde
    "DQN":           "#1c6b0c",  # verde escuro
    "FirstFit":      "#3498db",  # azul
    "MemoryFitBest": "#f39c12",  # laranja
    "WorstFit":      "#e74c3c",  # vermelho
    "Random":        "#95a5a6",  # cinzento
    "Tetris":        "#d4ac0d",  # dourado
    "BestFitCoalloc":       "#8e44ad",  # roxo escuro
    "GreedyCoalloc": "#9b59b6",  # roxo
    "LoadBalance":   "#16a085",  # teal
}

LEGEND_NAMES = {
    "PPO": "PPO Agent",
    "DQN": "DQN Agent",
    "FirstFit": "First-Fit",
    "MemoryFitBest": "Memory Best-Fit",
    "WorstFit": "Worst-Fit",
    "Random": "Random",
    "Tetris": "Tetris",
    "BestFitCoalloc": "Best-Fit Co-Allocation",
    "GreedyCoalloc": "Greedy Co-Allocation",
    "LoadBalance": "Load Balance",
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
    Produces figures:
      1. comparison_bar.png    - 6-panel bar chart
      2. comparison_radar.png  - radar chart for quick visual summary
      3. utilization.png       - pool utilization breakdown
      4. action_dist.png       - action distribution per method (PPO only)
      5. fairness_bar.png      - Jain Fairness Index + wait time distribution
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    _plot_bar(metrics_dict, output_dir)
    _plot_radar(metrics_dict, output_dir)
    _plot_pool_utilization(metrics_dict, output_dir)
    _plot_action_distribution(metrics_dict, output_dir)
    _plot_fairness(metrics_dict, output_dir)

    print(f"  Plots saved → {output_dir}")


# ── 1. Bar chart ──────────────────────────────────────────────────────────────

def _plot_bar(metrics_dict: Dict[str, Dict], output_dir: Path):
    methods = list(metrics_dict.keys())
    colors  = [_color(m) for m in methods]

    panels = [
        ("avg_wait_time_h",    "Avg wait time (h)",   False),
        ("avg_turnaround_h",   "Avg turnaround (h)",  False),
        ("avg_slowdown",       "Avg slowdown",        False),
        ("avg_core_waste_pct", "Core waste (%)",      False),
        ("avg_mem_waste_pct",  "Memory waste (%)",    False),
        ("avg_gpu_waste_pct",  "GPU waste (%)",       False),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    fig.suptitle("Scheduling policy comparison on Eagle",
                 fontsize=14, fontweight="bold", y=1.01)

    for ax, (key, label, higher_is_better) in zip(axes.flat, panels):
        values = [metrics_dict[m].get(key, 0) for m in methods]
        bars   = ax.bar(methods, values, color=colors, alpha=0.85,
                        edgecolor="white", linewidth=0.5)

        disp = [round(v, 0) if v >= 100 else round(v, 2) for v in values]
        best = max(disp) if higher_is_better else min(disp)
        for bar, v in zip(bars, disp):
            if v == best:
                bar.set_edgecolor("black")
                bar.set_linewidth(2)

        # Value labels
        for bar, v in zip(bars, values):
            h   = bar.get_height()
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

    handles = [Patch(color=_color(m), label=LEGEND_NAMES.get(m, m)) for m in methods]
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
    0.0 = best - so a smaller area means better performance.
    """
    radar_metrics = [
        ("avg_wait_time_h",    "Wait\ntime"),
        ("avg_turnaround_h",   "Turn-\naround"),
        ("avg_slowdown",       "Slow-\ndown"),
        ("avg_core_waste_pct", "Core\nwaste"),
        ("avg_mem_waste_pct",  "Mem\nwaste"),
        ("avg_gpu_waste_pct",  "GPU\nwaste"),
    ]
    labels = [r[1] for r in radar_metrics]
    keys   = [r[0] for r in radar_metrics]
    N      = len(keys)

    raw     = {m: [metrics_dict[m].get(k, 0) for k in keys] for m in metrics_dict}
    col_max = [max(raw[m][i] for m in raw) for i in range(N)]
    col_max = [v if v > 0 else 1 for v in col_max]
    norm    = {m: [raw[m][i] / col_max[i] for i in range(N)] for m in raw}

    angles  = [n / N * 2 * np.pi for n in range(N)]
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
    pool_keys   = ["util_standard", "util_large", "util_huge", "util_gpu"]
    pool_labels = ["Standard", "Large", "Huge", "GPU"]

    # Only include methods that have utilization data
    methods = [m for m in metrics_dict
               if any(k in metrics_dict[m] for k in pool_keys)]
    if not methods:
        return

    x       = np.arange(len(pool_labels))
    width   = 0.8 / max(len(methods), 1)
    offsets = np.linspace(-(len(methods)-1)/2, (len(methods)-1)/2, len(methods))

    fig, ax = plt.subplots(figsize=(10, 5))
    for method, offset in zip(methods, offsets * width):
        vals = [metrics_dict[method].get(k, 0) * 100 for k in pool_keys]
        ax.bar(x + offset, vals, width * 0.9, label=method,
               color=_color(method), alpha=0.85, edgecolor="white")

    ax.set_xticks(x)
    ax.set_xticklabels(pool_labels, fontsize=11)
    ax.set_ylabel("Utilization (%)", fontsize=11)
    ax.set_title("Pool utilization by method", fontsize=13, fontweight="bold")
    ax.legend(fontsize=9, frameon=False)
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.set_ylim(0, 110)

    plt.tight_layout()
    path = output_dir / "utilization.png"
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Utilization: {path.name}")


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

        # Annotate with invalid action rate if available
        inv_rate = metrics_dict[method].get("invalid_action_rate", None)
        if inv_rate is not None:
            ax.set_xlabel(f"Invalid rate: {inv_rate*100:.1f}%", fontsize=9, color="#e74c3c")

        ax.set_title(method, fontsize=10, fontweight="bold")

    fig.suptitle("Action distribution (pool choices)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    path = output_dir / "action_dist.png"
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Action dist: {path.name}")


# ── 5. Fairness & wait distribution ──────────────────────────────────────────

def _plot_fairness(metrics_dict: Dict[str, Dict], output_dir: Path):
    """
    Two-panel chart:
      Left:  Jain Fairness Index per method (higher = fairer)
      Right: p95 wait time vs avg wait time (gap = tail latency problem)
    """
    methods = list(metrics_dict.keys())
    colors  = [_color(m) for m in methods]

    jain   = [metrics_dict[m].get("jain_fairness_index", 0)   for m in methods]
    avg_wt = [metrics_dict[m].get("avg_wait_time_h", 0)        for m in methods]
    p95_wt = [metrics_dict[m].get("p95_wait_time_h", 0)        for m in methods]
    std_wt = [metrics_dict[m].get("wait_time_std_h", 0)        for m in methods]

    # Only plot if we have the data
    if all(j == 0 for j in jain):
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Fairness & Wait Time Distribution", fontsize=13, fontweight="bold")

    # ── Left: Jain Fairness Index ─────────────────────────────────────────────
    bars = ax1.bar(methods, jain, color=colors, alpha=0.85,
                   edgecolor="white", linewidth=0.5)
    best_idx = int(np.argmax(jain))
    bars[best_idx].set_edgecolor("black")
    bars[best_idx].set_linewidth(2)

    for bar, v in zip(bars, jain):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 1.01,
                 f"{v:.3f}", ha="center", va="bottom", fontsize=9)

    ax1.axhline(1.0, color="green", linestyle="--", alpha=0.5, label="Perfect fairness")
    ax1.set_title("Jain Fairness Index\n(higher = fairer)", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Fairness Index", fontsize=10)
    ax1.set_ylim(0, 1.15)
    ax1.tick_params(axis="x", rotation=20, labelsize=8)
    ax1.grid(axis="y", alpha=0.3, linestyle="--")
    ax1.legend(fontsize=8)

    # ── Right: avg vs p95 wait time ───────────────────────────────────────────
    x      = np.arange(len(methods))
    width  = 0.35

    ax2.bar(x - width/2, avg_wt, width, label="Avg wait (h)",
            color=colors, alpha=0.85, edgecolor="white")
    ax2.bar(x + width/2, p95_wt, width, label="P95 wait (h)",
            color=colors, alpha=0.45, edgecolor="white", hatch="//")

    ax2.set_xticks(x)
    ax2.set_xticklabels(methods, rotation=20, fontsize=8)
    ax2.set_title("Avg vs P95 Wait Time\n(gap = tail latency)", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Wait time (h)", fontsize=10)
    ax2.legend(fontsize=9)
    ax2.grid(axis="y", alpha=0.3, linestyle="--")

    plt.tight_layout()
    path = output_dir / "fairness_bar.png"
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Fairness:    {path.name}")

# ── 6. Per-window average wait time ──

def _plot_per_window_wait(averaged: Dict[str, Dict], all_window_results: list,
                         starts: list, output_dir: str | Path,
                         win_labels: list = None):
    """
    Grouped bar chart of avg wait time per evaluation window.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    methods   = list(averaged.keys())
    n_methods = len(methods)
    n_windows = len(starts)

    fig, ax = plt.subplots(figsize=(10, 5))
    fig.suptitle("Per-Window Avg Wait Time (h)", fontsize=13, fontweight="bold")

    w = 0.8 / n_methods
    for j, method in enumerate(methods):
        waits = [wr[method]["avg_wait_time_h"] for wr in all_window_results
                 if method in wr]
        xs    = np.arange(len(waits)) + j * w - (n_methods - 1) * w / 2
        ax.bar(xs, waits, width=w * 0.9,
               color=_color(method), label=LEGEND_NAMES.get(method, method),
               edgecolor="white")

    ax.set_xticks(np.arange(n_windows))
    if win_labels:
        labels = [f"{win_labels[i]}\n(jobs {starts[i]:,}+)" for i in range(n_windows)]
    else:
        labels = [f"Window {i+1}\n(jobs {starts[i]:,}+)" for i in range(n_windows)]
    ax.set_xticklabels(labels)
    ax.set_ylabel("Avg Wait Time (h)")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()

    path = output_dir / "eval_per_window_wait.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Per-window wait: {path.name}")

# ── Utilization time series (single method) ───────────────────────────────────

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

    times = [s["time_days"]    for s in snapshots]
    util  = [s["utilization"] * 100 for s in snapshots]
    pend  = [s["pending"]      for s in snapshots]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6), sharex=True)

    ax1.plot(times, util, linewidth=1, color=_color(method), alpha=0.8)
    ax1.fill_between(times, util, alpha=0.15, color=_color(method))
    ax1.set_ylabel("Cluster utilization (%)", fontsize=10)
    ax1.set_title(f"Cluster utilization over time - {method}",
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