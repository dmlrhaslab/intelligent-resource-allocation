"""
kestrel_visualizations.py
==========================
Shared visualization and metrics-saving utilities for both Kestrel
evaluation scripts.

Kestrel has 5 pools: standard, bigmem, gpu_384, gpu_768, gpu_1536 (NOT the
3-pool standard/bigmem/gpu layout this file assumed before - that was stale
relative to kestrel_env.py / kestrel_env_coalloc.py's actual POOL_SPECS).

Design for "one file, two callers":
  - Panels that only need scalar metrics work unmodified, since
    both KestrelHPCEnv.get_metrics() and KestrelHPCEnvCoalloc.get_metrics()
    populate the same util_<pool> / avg_*_pct / jain_fairness_index keys.
  - Co-allocation-only panel is auto-detected: it only renders if at least 
    one method's metrics dict actually hasthese keys.
  - Action distribution needs an action_labels map ({int: str}) since the
    two envs use different action encodings (6 actions: pool+defer vs 11
    actions: pool+slot+defer).

All metric keys expected from get_metrics() / enrich_metrics():
  avg_wait_time_h, avg_turnaround_h, avg_slowdown,
  avg_core_waste_pct, avg_mem_waste_pct, avg_gpu_waste_pct,
  util_standard, util_bigmem, util_gpu_384, util_gpu_768, util_gpu_1536,
  invalid_action_rate, throughput_jobs_per_hour,
  wait_time_std_h, p95_wait_time_h, jain_fairness_index,
  [coalloc only] half_slot_rate, colocation_rate, avg_defers_per_job,
                 mixed_node_frac, action_counts
"""

import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, Optional
from matplotlib.patches import Patch


# -- Pool layout (canonical, 5 pools) --------------------------------------------

POOL_NAMES = ["standard", "bigmem", "gpu_384", "gpu_768", "gpu_1536"]

POOL_DISPLAY = {
    "standard": "Standard\n(2240n, 104c, 256GB)",
    "bigmem":   "Bigmem\n(64n, 104c, 1024GB)",
    "gpu_384":  "GPU-384\n(108n, 128c, 4xH100)",
    "gpu_768":  "GPU-768\n(24n, 128c, 4xH100)",
    "gpu_1536": "GPU-1536\n(24n, 128c, 4xH100)",
}


# -- Colour palette ---------------------------------------------------------------

METHOD_COLORS = {
    "PPO":           "#2ecc71",
    "FirstFit":      "#3498db",
    "MemoryFitBest": "#f39c12",
    "WorstFit":      "#e74c3c",
    "Random":        "#95a5a6",
    "GreedyCoalloc": "#9b59b6",
    "Tetris":        "#fbff00",
}

LEGEND_NAMES = {
    "PPO":           "PPO Agent",
    "FirstFit":      "First-Fit",
    "MemoryFitBest": "Memory Best-Fit",
    "WorstFit":      "Worst-Fit",
    "Random":        "Random",
    "GreedyCoalloc": "Greedy Co-alloc",
    "Tetris":        "Tetris",
}


def _color(method: str) -> str:
    for key, color in METHOD_COLORS.items():
        if key in method:
            return color
    return "#95a5a6"


# -- Save metrics -------------------------------------------------------------------

def save_metrics(metrics_dict: Dict[str, Dict], output_path) -> None:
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


# -- Main entry point ---------------------------------------------------------------

def plot_comparison(metrics_dict: Dict[str, Dict], output_dir,
                     action_labels: Optional[Dict[int, str]] = None) -> None:
    """
    Produces:
      1. comparison_bar.png    - 6-panel bar chart (wait/turnaround/slowdown/waste)
      2. comparison_radar.png  - radar chart (+ half_slot_rate arm if present)
      3. utilization.png       - 5-pool utilization breakdown
      4. action_dist.png       - action distribution (only if action_labels
                                  given AND at least one method has a
                                  non-all-zero action_counts)
      5. fairness_bar.png      - Jain Fairness Index + wait time distribution
      6. coalloc_metrics.png   - half-slot/colocation/defers (auto-detected,
                                  only if those keys are present)

    action_labels: {action_index: display_name}, built by the caller from
    its own env's constants (POOL_TO_ACTION / ACTION_TO_POOL_SLOT). Pass
    None (default) to skip the action-distribution panel entirely.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    _plot_bar(metrics_dict, output_dir)
    _plot_radar(metrics_dict, output_dir)
    _plot_pool_utilization(metrics_dict, output_dir)

    has_real_action_counts = any(
        sum(m.get("action_counts", {}).values()) > 0 for m in metrics_dict.values()
    )
    if action_labels is not None and has_real_action_counts:
        _plot_action_distribution(metrics_dict, output_dir, action_labels)

    _plot_fairness(metrics_dict, output_dir)

    coalloc_keys = ("half_slot_rate", "colocation_rate", "mixed_node_frac")
    if any(any(k in m for k in coalloc_keys) for m in metrics_dict.values()):
        _plot_coalloc_metrics(metrics_dict, output_dir)

    print(f"  Plots saved -> {output_dir}")


# -- 1. Bar chart ---------------------------------------------------------------------

def _plot_bar(metrics_dict: Dict[str, Dict], output_dir: Path):
    methods = list(metrics_dict.keys())
    colors  = [_color(m) for m in methods]

    panels = [
        ("avg_wait_time_h",    "Avg wait time (h)",   False),
        ("avg_turnaround_h",   "Avg turnaround (h)",  False),
        ("avg_slowdown",       "Avg slowdown",        False),
        ("avg_core_waste_pct", "Core waste (%)",      False),
        ("avg_mem_waste_pct",  "Memory waste (%)",    False),
        ("avg_gpu_waste_pct",  "GPU waste (%)",        False),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    fig.suptitle("Scheduling policy comparison - Kestrel cluster",
                 fontsize=14, fontweight="bold", y=1.01)

    for ax, (key, label, higher_is_better) in zip(axes.flat, panels):
        values = [metrics_dict[m].get(key, 0) for m in methods]
        bars   = ax.bar(methods, values, color=colors, alpha=0.85,
                        edgecolor="white", linewidth=0.5)

        best_value = max(values) if higher_is_better else min(values)
        for bar, value in zip(bars, values):
            if abs(value - best_value) < 1e-2:
                bar.set_edgecolor("black")
                bar.set_linewidth(2)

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

        arrow = "up better" if higher_is_better else "down better"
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


# -- 2. Radar chart ---------------------------------------------------------------------

def _plot_radar(metrics_dict: Dict[str, Dict], output_dir: Path):
    radar_metrics = [
        ("avg_wait_time_h",    "Wait\ntime",   False),
        ("avg_turnaround_h",   "Turn-\naround", False),
        ("avg_slowdown",       "Slow-\ndown",  False),
        ("avg_core_waste_pct", "Core\nwaste",  False),
        ("avg_mem_waste_pct",  "Mem\nwaste",   False),
        ("avg_gpu_waste_pct",  "GPU\nwaste",   False),
    ]
    if any("half_slot_rate" in m for m in metrics_dict.values()):
        radar_metrics.append(("half_slot_rate", "Half-\nslot", True))

    labels = [r[1] for r in radar_metrics]
    keys   = [r[0] for r in radar_metrics]
    invert = {r[0]: r[2] for r in radar_metrics}
    N      = len(keys)

    raw     = {m: [metrics_dict[m].get(k, 0) for k in keys] for m in metrics_dict}
    col_max = [max(max(raw[m][i] for m in raw), 1e-9) for i in range(N)]
    norm    = {}
    for m in raw:
        row = []
        for i, k in enumerate(keys):
            v = raw[m][i] / col_max[i]
            row.append(1 - v if invert[k] else v)
        norm[m] = row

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
        ax.plot(angles, v, linewidth=2, color=_color(method),
                label=LEGEND_NAMES.get(method, method))
        ax.fill(angles, v, alpha=0.08, color=_color(method))

    ax.set_title("Performance radar - Kestrel\n(smaller = better)",
                 fontsize=12, fontweight="bold", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.15), fontsize=9)

    plt.tight_layout()
    path = output_dir / "comparison_radar.png"
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Radar chart: {path.name}")


# -- 3. Pool utilization (5 pools) -------------------------------------------------------

def _plot_pool_utilization(metrics_dict: Dict[str, Dict], output_dir: Path):
    pool_keys   = [f"util_{p}" for p in POOL_NAMES]
    pool_labels = [POOL_DISPLAY[p] for p in POOL_NAMES]

    methods = [m for m in metrics_dict
               if any(k in metrics_dict[m] for k in pool_keys)]
    if not methods:
        return

    x       = np.arange(len(pool_labels))
    width   = 0.8 / max(len(methods), 1)
    offsets = np.linspace(-(len(methods)-1)/2, (len(methods)-1)/2, len(methods))

    fig, ax = plt.subplots(figsize=(14, 5))
    for method, offset in zip(methods, offsets * width):
        vals = [metrics_dict[method].get(k, 0) * 100 for k in pool_keys]
        ax.bar(x + offset, vals, width * 0.9, label=LEGEND_NAMES.get(method, method),
               color=_color(method), alpha=0.85, edgecolor="white")

    ax.set_xticks(x)
    ax.set_xticklabels(pool_labels, fontsize=8)
    ax.set_ylabel("Utilization (%)", fontsize=11)
    ax.set_title("Pool utilization by method - Kestrel cluster (5 pools)",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=9, frameon=False)
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.set_ylim(0, 110)

    plt.tight_layout()
    path = output_dir / "utilization.png"
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Utilization: {path.name}")


# -- 4. Action distribution (needs an explicit action_labels map) -----------------------

def _plot_action_distribution(metrics_dict: Dict[str, Dict], output_dir: Path,
                               action_labels: Dict[int, str]):
    """
    Reads metrics_dict[method]["action_counts"] = {action_idx: count}, as
    produced by kestrel_baselines.py. The PPO runners (run_ppo_on_window in
    scripts 23/25) do not currently populate action_counts - add the same
    counting loop there if you want PPO in this panel too.

    Filters on the real total (not just key presence) - see module
    docstring for why an all-zero action_counts dict is still truthy.
    """
    methods = [m for m in metrics_dict
               if sum(metrics_dict[m].get("action_counts", {}).values()) > 0]
    if not methods:
        return

    action_ids = sorted(action_labels.keys())
    labels     = [action_labels[a] for a in action_ids]
    n_colors   = plt.cm.tab20(np.linspace(0, 1, len(action_ids)))

    fig, axes = plt.subplots(1, len(methods),
                             figsize=(4 * len(methods), 4.5), sharey=False)
    if len(methods) == 1:
        axes = [axes]

    for ax, method in zip(axes, methods):
        counts = metrics_dict[method]["action_counts"]
        total  = sum(counts.get(a, 0) for a in action_ids)
        vals   = [counts.get(a, 0) / total * 100 if total > 0 else 0 for a in action_ids]

        ax.pie(vals, labels=labels, colors=n_colors,
               autopct=lambda p: f"{p:.1f}%" if p > 2 else "",
               startangle=90, pctdistance=0.75,
               textprops={"fontsize": 7})

        inv_rate = metrics_dict[method].get("invalid_action_rate", None)
        if inv_rate is not None:
            ax.set_xlabel(f"Invalid rate: {inv_rate*100:.1f}%",
                          fontsize=9, color="#e74c3c")

        ax.set_title(LEGEND_NAMES.get(method, method), fontsize=10, fontweight="bold")

    fig.suptitle("Action distribution - Kestrel", fontsize=12, fontweight="bold")
    plt.tight_layout()
    path = output_dir / "action_dist.png"
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Action dist: {path.name}")


# -- 5. Fairness & wait distribution ----------------------------------------------------

def _plot_fairness(metrics_dict: Dict[str, Dict], output_dir: Path):
    methods = list(metrics_dict.keys())
    colors  = [_color(m) for m in methods]

    jain   = [metrics_dict[m].get("jain_fairness_index", 0) for m in methods]
    avg_wt = [metrics_dict[m].get("avg_wait_time_h",     0) for m in methods]
    p95_wt = [metrics_dict[m].get("p95_wait_time_h",     0) for m in methods]

    if all(j == 0 for j in jain):
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Fairness & Wait Time Distribution - Kestrel",
                 fontsize=13, fontweight="bold")

    bars = ax1.bar(methods, jain, color=colors, alpha=0.85,
                   edgecolor="white", linewidth=0.5)
    best_idx = int(np.argmax(jain))
    bars[best_idx].set_edgecolor("black")
    bars[best_idx].set_linewidth(2)

    for bar, v in zip(bars, jain):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 1.01,
                 f"{v:.3f}", ha="center", va="bottom", fontsize=9)

    ax1.axhline(1.0, color="green", linestyle="--", alpha=0.5,
                label="Perfect fairness")
    ax1.set_title("Jain Fairness Index\n(higher = fairer)",
                  fontsize=11, fontweight="bold")
    ax1.set_ylabel("Fairness Index", fontsize=10)
    ax1.set_ylim(0, 1.15)
    ax1.tick_params(axis="x", rotation=20, labelsize=8)
    ax1.grid(axis="y", alpha=0.3, linestyle="--")
    ax1.legend(fontsize=8)

    x     = np.arange(len(methods))
    width = 0.35

    ax2.bar(x - width/2, avg_wt, width, label="Avg wait (h)",
            color=colors, alpha=0.85, edgecolor="white")
    ax2.bar(x + width/2, p95_wt, width, label="P95 wait (h)",
            color=colors, alpha=0.45, edgecolor="white", hatch="//")

    ax2.set_xticks(x)
    ax2.set_xticklabels(methods, rotation=20, fontsize=8)
    ax2.set_title("Avg vs P95 Wait Time\n(gap = tail latency)",
                  fontsize=11, fontweight="bold")
    ax2.set_ylabel("Wait time (h)", fontsize=10)
    ax2.legend(fontsize=9)
    ax2.grid(axis="y", alpha=0.3, linestyle="--")

    plt.tight_layout()
    path = output_dir / "fairness_bar.png"
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Fairness:    {path.name}")


# -- 6. Co-allocation metrics (auto-detected, coalloc runs only) -----------------------

def _plot_coalloc_metrics(metrics_dict: Dict[str, Dict], output_dir: Path):
    methods = list(metrics_dict.keys())
    colors  = [_color(m) for m in methods]

    panels = [
        ("half_slot_rate",     "Half-slot rate",      True),
        ("colocation_rate",    "Co-location rate",    True),
        ("avg_defers_per_job", "Avg defers / job",    False),
        ("mixed_node_frac",    "Mixed-node fraction", True),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(18, 4))
    fig.suptitle("Co-allocation behaviour - Kestrel", fontsize=13, fontweight="bold")

    for ax, (key, label, higher_is_better) in zip(axes, panels):
        values = [metrics_dict[m].get(key, 0) for m in methods]
        bars   = ax.bar(methods, values, color=colors, alpha=0.85,
                        edgecolor="white", linewidth=0.5)
        for bar, v in zip(bars, values):
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h * 1.01,
                    f"{v:.3f}", ha="center", va="bottom", fontsize=8)
        ax.set_title(label, fontsize=10, fontweight="bold")
        ax.tick_params(axis="x", rotation=20, labelsize=7)
        ax.grid(axis="y", alpha=0.3, linestyle="--")
        ax.set_ylim(0, max(values) * 1.2 if max(values) > 0 else 1)
        arrow = "up better" if higher_is_better else "down better"
        ax.text(0.98, 0.97, arrow, transform=ax.transAxes,
                ha="right", va="top", fontsize=8, color="#666")

    plt.tight_layout()
    path = output_dir / "coalloc_metrics.png"
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Co-alloc:    {path.name}")


# -- Utilization time series (single method) ---------------------------------------------

def plot_utilization_timeseries(snapshots: list, method: str, output_dir) -> None:
    if not snapshots:
        return
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    times = [s["time_days"]        for s in snapshots]
    util  = [s["utilization"] * 100 for s in snapshots]
    pend  = [s["pending"]           for s in snapshots]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6), sharex=True)

    ax1.plot(times, util, linewidth=1, color=_color(method), alpha=0.8)
    ax1.fill_between(times, util, alpha=0.15, color=_color(method))
    ax1.set_ylabel("Cluster utilization (%)", fontsize=10)
    ax1.set_title(f"Cluster utilization over time - {method} (Kestrel)",
                  fontsize=12, fontweight="bold")
    ax1.set_ylim(0, 105)
    ax1.grid(alpha=0.3)

    ax2.plot(times, pend, linewidth=1, color="#e74c3c", alpha=0.8)
    ax2.set_ylabel("Pending jobs", fontsize=10)
    ax2.set_xlabel("Simulation time (days)", fontsize=10)
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    safe_name = method.replace("+", "_").replace(" ", "_").replace("(", "").replace(")", "")
    path = output_dir / f"utilization_ts_{safe_name}.png"
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()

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