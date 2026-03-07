"""
11_eagle_evaluate.py
====================
Evaluate trained PPO agent vs baselines on the Eagle test set.
Adapts the BW evaluation script to the Eagle environment and metrics.
"""

import sys
import json
from pathlib import Path
from datetime import datetime

import torch
import ray
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.envs.eagle_env import EagleHPCEnv
from src.envs.eagle_metrics import EagleHPCEnvWithMetrics
from src.evaluation.eagle_baselines import (
    evaluate_fcfs_bestfit,
    evaluate_fcfs_firstfit,
    evaluate_sjf_bestfit,
    evaluate_backfill_only,
    evaluate_random,
)
from src.evaluation.visualizations import plot_comparison, save_metrics

# ── Paths ─────────────────────────────────────────────────────────────────────
PROJECT_ROOT   = Path(__file__).parent.parent
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
SPLIT_INFO     = DATA_PROCESSED / "split_infoEagle.json"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints" / "ppo_eagle_scheduler"
RESULTS_DIR    = PROJECT_ROOT / "results" / "eagle"


def load_split_info() -> dict:
    if not SPLIT_INFO.exists():
        print("ERROR: Split info not found. Run 09_eagle_prepare_data.py first.")
        sys.exit(1)
    with open(SPLIT_INFO) as f:
        return json.load(f)


def find_best_checkpoint(checkpoint_dir: Path) -> Path:
    """Find the checkpoint with the highest number (last saved)."""
    ppo_dirs = sorted(checkpoint_dir.glob("PPO_*"), key=lambda p: p.stat().st_mtime)
    if not ppo_dirs:
        raise FileNotFoundError(f"No PPO experiment found in {checkpoint_dir}")
    latest_exp = ppo_dirs[-1]
    print(f"  Experiment dir: {latest_exp.name}")

    checkpoints = list(latest_exp.glob("checkpoint_*"))
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoints found in {latest_exp}")

    best = max(checkpoints, key=lambda p: int(p.name.split("_")[-1]))
    return best


def load_dataset_to_ray(parquet_path: str) -> tuple:
    """
    Load test dataset once into Ray object store.
    Same preprocessing as train script — must be identical.
    """
    NEEDED_COLS = [
        "submit_time", "wallclock_req", "nodes_req", "processors_req",
        "gpus_req", "mem_req", "qos", "run_time",
        "user", "account", "partition",
    ]
    df = pd.read_parquet(parquet_path, columns=NEEDED_COLS)
    df = df.sort_values("submit_time").reset_index(drop=True)

    qos_order = {"standby": 0, "normal": 1, "high": 2}
    df["qos_enc"]      = df["qos"].map(qos_order).fillna(1).astype("float32")
    n = len(df)
    df["user_freq"]    = (df["user"].map(df["user"].value_counts()) / n).astype("float32")
    df["account_freq"] = (df["account"].map(df["account"].value_counts()) / n).astype("float32")
    partition_cats     = pd.Categorical(df["partition"])
    df["partition_enc"] = partition_cats.codes.astype("float32")
    n_partitions       = float(max(partition_cats.codes.max(), 1))
    t0 = df["submit_time"].min()
    df["submit_sec"]   = (df["submit_time"] - t0).dt.total_seconds().astype("float32")
    df = df.drop(columns=["user", "account", "partition", "qos", "submit_time"])
    for col in ["wallclock_req", "nodes_req", "processors_req",
                "gpus_req", "mem_req", "run_time"]:
        df[col] = df[col].astype("float32")

    col_index  = {c: i for i, c in enumerate(df.columns)}
    data_array = df.to_numpy(dtype="float32")
    data_ref   = ray.put({"data": data_array, "col_index": col_index,
                          "n_partitions": n_partitions})
    print(f"  Test dataset in object store: {data_array.nbytes/1e6:.0f} MB "
          f"({len(data_array):,} jobs)")
    return data_ref, len(data_array)


def evaluate_ppo(checkpoint_path: Path, env_config: dict, n_episodes: int = 3) -> dict:
    """Load PPO checkpoint and run evaluation episodes."""
    from ray.rllib.algorithms.ppo import PPO as PPOAlgo
    from ray.tune.registry import register_env

    register_env("eagle-scheduler", lambda cfg: EagleHPCEnv(cfg))

    print(f"  Loading checkpoint: {checkpoint_path.name}")
    algo = PPOAlgo.from_checkpoint(str(checkpoint_path))

    all_metrics = []
    for ep in range(n_episodes):
        env = EagleHPCEnvWithMetrics(env_config)
        obs, _ = env.reset()
        done = False
        steps = 0
        while not done:
            action = algo.compute_single_action(obs, explore=False)
            obs, _, done, _, info = env.step(action)
            steps += 1
        m = env.get_metrics()
        all_metrics.append(m)
        print(f"    Episode {ep+1}/{n_episodes}: "
              f"{m['jobs_completed']} jobs | "
              f"wait={m['avg_wait_time_h']:.2f}h | "
              f"core_waste={m['avg_core_waste_pct']:.1f}%")

    # Average scalar metrics
    scalar_keys = [
        "jobs_completed", "jobs_started",
        "avg_wait_time_h", "avg_turnaround_h", "avg_slowdown",
        "avg_core_waste_pct", "avg_mem_waste_pct", "avg_gpu_waste_pct",
    ]
    averaged = {k: float(np.mean([m[k] for m in all_metrics if k in m]))
                for k in scalar_keys}
    averaged["completed_jobs_details"]  = all_metrics[-1].get("completed_jobs_details", [])
    averaged["utilisation_snapshots"]   = all_metrics[-1].get("utilisation_snapshots", [])
    return averaged


def main():
    print("\n" + "=" * 70)
    print("EAGLE EVALUATION SCRIPT")
    print("=" * 70 + "\n")

    info         = load_split_info()
    test_path    = info["test_parquet"]
    episode_jobs = info.get("episode_jobs", 5000)

    print(f"Test dataset:  {test_path}")
    print(f"Test jobs:     {info['n_test']:,}")
    print(f"Period:        {info['test_start']} → {info['test_end']}")
    print(f"Episode jobs:  {episode_jobs:,}\n")

    # Find checkpoint
    try:
        checkpoint = find_best_checkpoint(CHECKPOINT_DIR)
        print(f"Checkpoint:    {checkpoint}\n")
    except FileNotFoundError as e:
        print(f"ERROR: {e}")
        print("Run 10_eagle_train.py first.")
        sys.exit(1)

    # Init Ray and load dataset once
    ray.init(ignore_reinit_error=True)
    print("Loading test dataset into Ray object store...")
    data_ref, n_test = load_dataset_to_ray(test_path)

    env_config = {
        "data_ref":         data_ref,
        "window_size":      32,
        "max_jobs_episode": episode_jobs,
        "backfill_enabled": True,
    }

    results = {}

    # ── PPO ───────────────────────────────────────────────────────────────────
    print("\n[1] PPO Agent...")
    results["PPO (Eagle)"] = evaluate_ppo(checkpoint, env_config, n_episodes=3)
    print(f"  ✓ {results['PPO (Eagle)']['jobs_completed']:.0f} jobs completed\n")

    # ── Baselines ─────────────────────────────────────────────────────────────
    baselines = {
        "FCFS+BestFit":  evaluate_fcfs_bestfit,
        "FCFS+FirstFit": evaluate_fcfs_firstfit,
        "SJF+BestFit":   evaluate_sjf_bestfit,
        "BackfillOnly":  evaluate_backfill_only,
        "Random":        evaluate_random,
    }

    for i, (name, fn) in enumerate(baselines.items(), 2):
        print(f"[{i}] {name}...")
        env = EagleHPCEnvWithMetrics(env_config)
        results[name] = fn(env)
        print(f"  ✓ {results[name]['jobs_completed']} jobs | "
              f"wait={results[name]['avg_wait_time_h']:.2f}h | "
              f"core_waste={results[name]['avg_core_waste_pct']:.1f}%\n")

    ray.shutdown()

    # ── Results table ─────────────────────────────────────────────────────────
    print("=" * 70)
    print("RESULTS COMPARISON")
    print("=" * 70)
    print(f"\n{'Method':<20} {'Wait(h)':>8} {'Slowdown':>9} {'CoreW%':>8} "
          f"{'MemW%':>7} {'GPUW%':>7} {'Jobs':>7}")
    print("-" * 70)
    for method, m in results.items():
        print(f"{method:<20} "
              f"{m.get('avg_wait_time_h',0):>8.2f} "
              f"{m.get('avg_slowdown',0):>9.2f} "
              f"{m.get('avg_core_waste_pct',0):>8.1f} "
              f"{m.get('avg_mem_waste_pct',0):>7.1f} "
              f"{m.get('avg_gpu_waste_pct',0):>7.1f} "
              f"{m.get('jobs_completed',0):>7}")

    # ── Improvements vs primary baseline ──────────────────────────────────────
    print("\n" + "=" * 70)
    print("PPO IMPROVEMENTS vs FCFS+BestFit")
    print("=" * 70)
    ppo  = results.get("PPO (Eagle)", {})
    base = results.get("FCFS+BestFit", {})
    for metric, label in [
        ("avg_wait_time_h",    "Wait time"),
        ("avg_slowdown",       "Slowdown"),
        ("avg_core_waste_pct", "Core waste"),
        ("avg_mem_waste_pct",  "Mem waste"),
    ]:
        if base.get(metric, 0) > 0:
            imp = (base[metric] - ppo.get(metric, 0)) / base[metric] * 100
            print(f"  {label:<16}: {imp:+.1f}%  "
                  f"({base[metric]:.2f} → {ppo.get(metric,0):.2f})")

    # ── Save ──────────────────────────────────────────────────────────────────
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    metrics_path = RESULTS_DIR / f"eval_{timestamp}.json"
    clean = {m: {k: v for k, v in d.items()
                 if k not in ("completed_jobs_details", "utilisation_snapshots")}
             for m, d in results.items()}
    with open(metrics_path, "w") as f:
        json.dump(clean, f, indent=2)
    print(f"\n  Metrics saved: {metrics_path}")

    plots_dir = RESULTS_DIR / f"plots_{timestamp}"
    plot_comparison(results, plots_dir)

    print("\n" + "=" * 70)
    print("EVALUATION COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()