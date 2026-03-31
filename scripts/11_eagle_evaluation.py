"""
11_eagle_evaluation.py
======================
Evaluate trained PPO agent vs baselines on the Eagle test set.

Runs all methods on N fixed windows of the test set.
Ray and the policy are loaded ONCE and reused across all windows.

Usage:
    python scripts/11_eagle_evaluation.py
    python scripts/11_eagle_evaluation.py --episode-jobs 5000 --n-windows 3
    python scripts/11_eagle_evaluation.py --eval-starts "0,100000,500000"
    python scripts/11_eagle_evaluation.py --baselines-only
"""

import sys
import json
import argparse
from pathlib import Path
from datetime import datetime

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

PROJECT_ROOT   = Path(__file__).parent.parent
SPLIT_INFO     = PROJECT_ROOT / "data" / "processed" / "split_infoEagle.json"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_DIR    = PROJECT_ROOT / "results" / "eagle" / "evaluation"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--episode-jobs", type=int, default=10_000)
    p.add_argument("--n-windows",    type=int, default=3)
    p.add_argument("--eval-starts",  type=str, default=None,
                   help="Comma-separated start indices, e.g. '0,100000,500000'")
    p.add_argument("--checkpoint",   type=str, default=None)
    p.add_argument("--baselines-only", action="store_true")
    p.add_argument("--warmup", type=float, default=0.0,
                   help="Pre-fill cluster to this utilization before each window "
                        "(0.0 = disabled, 0.7 = 70%% occupied). "
                        "Uses synthetic jobs with real workload footprints.")
    return p.parse_args()


def load_split_info():
    with open(SPLIT_INFO) as f:
        return json.load(f)


def find_best_checkpoint(checkpoint_dir: Path) -> Path:
    ppo_dirs = sorted(
        [p for p in checkpoint_dir.glob("*/PPO_*") if p.is_dir()],
        key=lambda p: p.stat().st_mtime,
    )
    ppo_dirs += sorted(
        [p for p in checkpoint_dir.glob("PPO_*") if p.is_dir()],
        key=lambda p: p.stat().st_mtime,
    )
    if not ppo_dirs:
        raise FileNotFoundError(f"No PPO experiment found under {checkpoint_dir}")
    latest_exp  = ppo_dirs[-1]
    checkpoints = list(latest_exp.glob("checkpoint_*"))
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoints in {latest_exp}")
    best = max(checkpoints, key=lambda p: int(p.name.split("_")[-1]))
    print(f"  Experiment : {latest_exp.name}")
    print(f"  Checkpoint : {best.name}")
    return best


def load_dataset(parquet_path: str):
    NEEDED_COLS = [
        "submit_time", "wallclock_req", "nodes_req", "processors_req",
        "gpus_req", "mem_req", "qos", "run_time",
        "user", "account", "partition",
    ]
    df = pd.read_parquet(parquet_path, columns=NEEDED_COLS)
    df = df.sort_values("submit_time").reset_index(drop=True)
    qos_order = {"standby": 0, "normal": 1, "high": 2}
    df["qos_enc"] = df["qos"].map(qos_order).fillna(1).astype("float32")
    n = len(df)
    df["user_freq"]     = (df["user"].map(df["user"].value_counts()) / n).astype("float32")
    df["account_freq"]  = (df["account"].map(df["account"].value_counts()) / n).astype("float32")
    partition_cats      = pd.Categorical(df["partition"])
    df["partition_enc"] = partition_cats.codes.astype("float32")
    n_partitions        = float(max(partition_cats.codes.max(), 1))
    t0 = df["submit_time"].min()
    df["submit_sec"] = (df["submit_time"] - t0).dt.total_seconds().astype("float32")
    df = df.drop(columns=["user", "account", "partition", "qos", "submit_time"])
    for col in ["wallclock_req", "nodes_req", "processors_req", "gpus_req", "mem_req", "run_time"]:
        df[col] = df[col].astype("float32")
    col_index  = {c: i for i, c in enumerate(df.columns)}
    data_array = df.to_numpy(dtype="float32")
    data_ref   = ray.put({"data": data_array, "col_index": col_index,
                          "n_partitions": n_partitions})
    print(f"  Dataset in object store: {data_array.nbytes/1e6:.0f} MB ({len(data_array):,} jobs)")
    return data_ref, len(data_array)


def load_policy_once(checkpoint_path: Path):
    """Load policy ONCE — reused across all windows."""
    import pickle, torch, torch.nn as nn

    policy_pkl = checkpoint_path / "policies" / "default_policy" / "policy_state.pkl"
    print(f"  Loading: {policy_pkl.relative_to(checkpoint_path.parent.parent.parent)}")
    with open(policy_pkl, "rb") as f:
        state = pickle.load(f)
    weights = state["weights"]

    hidden_keys = sorted(
        [k for k in weights if k.startswith("_hidden_layers") and k.endswith(".weight")],
        key=lambda k: int(k.split(".")[1])
    )
    obs_dim     = weights[hidden_keys[0]].shape[1]
    hidden_dims = [weights[k].shape[0] for k in hidden_keys]
    n_actions   = weights["_logits._model.0.weight"].shape[0]
    print(f"  Architecture: obs={obs_dim} → {hidden_dims} → {n_actions} actions")

    class FCNet(nn.Module):
        def __init__(self):
            super().__init__()
            layers, in_dim = [], obs_dim
            for h in hidden_dims:
                layers += [nn.Linear(in_dim, h), nn.Tanh()]
                in_dim = h
            self.hidden = nn.Sequential(*layers)
            self.logits = nn.Linear(in_dim, n_actions)
        def forward(self, x):
            return self.logits(self.hidden(x))

    net = FCNet()
    new_sd = {}
    for i, k in enumerate(hidden_keys):
        new_sd[f"hidden.{i*2}.weight"] = torch.FloatTensor(weights[k])
        new_sd[f"hidden.{i*2}.bias"]   = torch.FloatTensor(weights[k.replace(".weight", ".bias")])
    new_sd["logits.weight"] = torch.FloatTensor(weights["_logits._model.0.weight"])
    new_sd["logits.bias"]   = torch.FloatTensor(weights["_logits._model.0.bias"])
    net.load_state_dict(new_sd)
    net.eval()
    print(f"  Weights loaded — obs_dim={obs_dim}")

    def action_fn(obs_dict):
        import torch as _t
        obs, mask = obs_dict["obs"], obs_dict.get("action_mask", None)
        with _t.no_grad():
            logits = net(_t.FloatTensor(obs).unsqueeze(0))[0]
            if mask is not None:
                logits = logits + (1.0 - _t.FloatTensor(mask)) * (-1e9)
            return int(logits.argmax().item())

    return action_fn, obs_dim


def run_ppo_on_window(action_fn, env) -> dict:
    """Run PPO on a given environment (may include padding wrapper)."""
    obs, _ = env.reset()
    done   = False
    steps  = 0
    while not done:
        obs, _, done, _, _ = env.step(action_fn(obs))
        steps += 1
    m = env.get_metrics()
    m["steps"] = steps
    return m


def print_results(results: dict):
    print("\n" + "=" * 76)
    print("RESULTS")
    print("=" * 76)
    print(f"{'Method':<20} {'Wait(h)':>8} {'Slowdown':>9} {'CoreW%':>8} "
          f"{'MemW%':>7} {'GPUW%':>7} {'Jobs':>7}")
    print("-" * 76)
    for method, m in results.items():
        print(f"{method:<20} "
              f"{m.get('avg_wait_time_h',0):>8.2f} "
              f"{m.get('avg_slowdown',0):>9.2f} "
              f"{m.get('avg_core_waste_pct',0):>8.1f} "
              f"{m.get('avg_mem_waste_pct',0):>7.1f} "
              f"{m.get('avg_gpu_waste_pct',0):>7.1f} "
              f"{int(m.get('jobs_completed',0)):>7}")

    if "PPO" in results:
        print("\n" + "=" * 76)
        print("PPO vs FCFS+BestFit")
        print("=" * 76)
        ppo  = results["PPO"]
        base = results.get("FCFS+BestFit", {})
        for metric, label in [
            ("avg_wait_time_h",    "Wait time    "),
            ("avg_slowdown",       "Slowdown     "),
            ("avg_core_waste_pct", "Core waste   "),
            ("avg_mem_waste_pct",  "Memory waste "),
            ("avg_gpu_waste_pct",  "GPU waste    "),
        ]:
            bv, pv = base.get(metric, 0), ppo.get(metric, 0)
            if bv > 0:
                imp  = (bv - pv) / bv * 100
                sign = "↓ better" if imp > 0 else "↑ worse"
                print(f"  {label}: {imp:+.1f}%  ({bv:.3f} → {pv:.3f})  {sign}")


def average_across_windows(all_results: list) -> dict:
    scalar_keys = [
        "jobs_completed", "jobs_started",
        "avg_wait_time_h", "avg_turnaround_h", "avg_slowdown",
        "avg_core_waste_pct", "avg_mem_waste_pct", "avg_gpu_waste_pct",
        "util_standard", "util_large", "util_huge", "util_gpu",
    ]
    methods = all_results[0].keys()
    averaged = {}
    for method in methods:
        vals = [r[method] for r in all_results if method in r]
        averaged[method] = {k: float(np.mean([v[k] for v in vals if k in v]))
                            for k in scalar_keys}
        averaged[method]["utilisation_snapshots"] = vals[-1].get("utilisation_snapshots", [])
    return averaged


def main():
    args = parse_args()

    print("\n" + "=" * 76)
    print("EAGLE EVALUATION")
    print("=" * 76 + "\n")

    info      = load_split_info()
    test_path = info["test_parquet"]
    n_test    = info["n_test"]

    # Compute window start indices
    if args.eval_starts:
        starts = [int(x.strip()) for x in args.eval_starts.split(",")][:args.n_windows]
    else:
        step   = max(1, (n_test - args.episode_jobs) // max(args.n_windows, 1))
        starts = [i * step for i in range(args.n_windows)]

    print(f"Test set   : {test_path}")
    print(f"Test jobs  : {n_test:,}")
    print(f"Period     : {info['test_start']} → {info['test_end']}")
    print(f"Window size: {args.episode_jobs:,} jobs")
    print(f"N windows  : {len(starts)}")
    print(f"\nEval windows:")
    for i, s in enumerate(starts):
        print(f"  Window {i+1}: jobs [{s:,} → {s + args.episode_jobs:,}]")

    # ── Init Ray ONCE ─────────────────────────────────────────────────────────
    ray.init(ignore_reinit_error=True, num_cpus=1, include_dashboard=False)
    print("\nLoading test dataset...")
    data_ref, _ = load_dataset(test_path)

    # ── Load policy ONCE ──────────────────────────────────────────────────────
    action_fn   = None
    ckpt_obs_dim = None
    if not args.baselines_only:
        try:
            cp_path    = Path(args.checkpoint) if args.checkpoint else CHECKPOINT_DIR
            checkpoint = find_best_checkpoint(cp_path)
            print("\nLoading PPO policy (once, reused across all windows)...")
            action_fn, ckpt_obs_dim = load_policy_once(checkpoint)
        except Exception as e:
            print(f"WARNING: Could not load PPO — {e}\nRunning baselines only.\n")

    # ── Verify obs_dim and apply padding if needed ─────────────────────────────
    force_pad = False
    if action_fn is not None:
        print("  Verifying obs_dim compatibility...")

        test_config = {
            "data_ref": data_ref,
            "max_jobs_episode": 10,
            "backfill_enabled": True,
            "eval_start_idx": 0,
            "window_size": 32,
        }

        test_env = EagleHPCEnvWithMetrics(test_config)
        actual_dim = len(test_env.reset()[0]["obs"])

        print(f"  Checkpoint obs_dim = {ckpt_obs_dim}")
        print(f"  Environment obs_dim = {actual_dim}")

        if ckpt_obs_dim == actual_dim:
            print("  ✓ obs_dim matched perfectly!\n")
        else:
            print(f"  ⚠ Mismatch detected ({ckpt_obs_dim} vs {actual_dim})")
            print("     → Applying automatic padding for compatibility with checkpoint\n")
            force_pad = True

    # ── Run all windows ───────────────────────────────────────────────────────
    baselines = {
        "FCFS+BestFit":  evaluate_fcfs_bestfit,
        "FCFS+FirstFit": evaluate_fcfs_firstfit,
        "SJF+BestFit":   evaluate_sjf_bestfit,
        "WorstFit":      evaluate_backfill_only,
        "Random":        evaluate_random,
    }

    all_window_results = []

    for w_idx, start in enumerate(starts):
        print(f"\n{'─' * 76}")
        print(f"WINDOW {w_idx+1}/{len(starts)}  —  jobs [{start:,} → {start+args.episode_jobs:,}]")
        print(f"{'─' * 76}")

        env_config = {
            "data_ref":           data_ref,
            "window_size":        32,
            "max_jobs_episode":   args.episode_jobs,
            "backfill_enabled":   True,
            "eval_start_idx":     start,
            "warmup_utilization": args.warmup,
            "warmup_seed":        42,
        }
        window_results = {}

        # PPO (with optional padding wrapper)
        if action_fn is not None:
            print("  [1] PPO...")

            base_env = EagleHPCEnvWithMetrics(dict(env_config))

            # Apply padding wrapper only if mismatch exists
            if force_pad and ckpt_obs_dim == 461 and actual_dim == 457:
                class ObsPadWrapper:
                    """Wrapper that adds 4 zero features to match checkpoint obs_dim=461"""
                    def __init__(self, env):
                        self.env = env
                    def reset(self, **kwargs):
                        obs_dict, info = self.env.reset(**kwargs)
                        obs_dict["obs"] = np.pad(obs_dict["obs"], (0, 4), mode='constant')
                        return obs_dict, info
                    def step(self, action):
                        obs_dict, reward, terminated, truncated, info = self.env.step(action)
                        obs_dict["obs"] = np.pad(obs_dict["obs"], (0, 4), mode='constant')
                        return obs_dict, reward, terminated, truncated, info
                    def get_metrics(self):
                        return self.env.get_metrics()

                env = ObsPadWrapper(base_env)
            else:
                env = base_env

            m = run_ppo_on_window(action_fn, env)
            window_results["PPO"] = m
            print(f"    ✓ {m['jobs_completed']} jobs · "
                  f"wait={m['avg_wait_time_h']:.2f}h · "
                  f"core_waste={m['avg_core_waste_pct']:.1f}%  ({m['steps']} steps)")

        # Baselines
        start_n = 2 if action_fn else 1
        for i, (name, fn) in enumerate(baselines.items(), start_n):
            print(f"  [{i}] {name}...")
            env = EagleHPCEnvWithMetrics(dict(env_config))
            m   = fn(env)
            window_results[name] = m
            print(f"    ✓ {m['jobs_completed']} jobs · "
                  f"wait={m['avg_wait_time_h']:.2f}h · "
                  f"core_waste={m['avg_core_waste_pct']:.1f}%")

        all_window_results.append(window_results)

    ray.shutdown()

    # ── Average and report ────────────────────────────────────────────────────
    print(f"\n{'─' * 76}")
    print(f"AVERAGED RESULTS ({len(starts)} windows × {args.episode_jobs:,} jobs)")
    print(f"{'─' * 76}")
    averaged = average_across_windows(all_window_results)
    print_results(averaged)

    # Per-window table
    print(f"\n{'─' * 76}")
    print("PER-WINDOW BREAKDOWN  (wait_h / slowdown / core_waste%)")
    print(f"{'─' * 76}")
    methods_to_show = list(all_window_results[0].keys())
    header = f"{'Method':<20}" + "".join(f"  Win{i+1:>2}" for i in range(len(starts)))
    print(header)
    for method in methods_to_show:
        row = f"{method:<20}"
        for wr in all_window_results:
            if method in wr:
                m = wr[method]
                row += f"  {m['avg_wait_time_h']:>4.1f}h"
        print(row)

    # ── Save ──────────────────────────────────────────────────────────────────
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    scalar_keys = [
        "jobs_completed", "jobs_started",
        "avg_wait_time_h", "avg_turnaround_h", "avg_slowdown",
        "avg_core_waste_pct", "avg_mem_waste_pct", "avg_gpu_waste_pct",
        "util_standard", "util_large", "util_huge", "util_gpu",
    ]

    per_window_path = RESULTS_DIR / f"eval_per_window_{timestamp}.json"
    with open(per_window_path, "w") as f:
        json.dump([{
            "window": i+1, "start_idx": s, "end_idx": s + args.episode_jobs,
            "results": {
                method: {k: v for k, v in m.items() if k in scalar_keys}
                for method, m in wr.items()
            }
        } for i, (s, wr) in enumerate(zip(starts, all_window_results))], f, indent=2)

    avg_path = RESULTS_DIR / f"eval_averaged_{timestamp}.json"
    with open(avg_path, "w") as f:
        json.dump({method: {k: v for k, v in m.items() if k in scalar_keys}
                   for method, m in averaged.items()}, f, indent=2)

    print(f"\n  Per-window : {per_window_path}")
    print(f"  Averaged   : {avg_path}")

    # ── Plots ─────────────────────────────────────────────────────────────────
    try:
        from src.evaluation.visualizations import plot_comparison, plot_utilization_timeseries
        EVAL_DIR  = RESULTS_DIR
        plots_dir = EVAL_DIR / f"plots_{timestamp}"
        plots_dir.mkdir(parents=True, exist_ok=True)

        plot_comparison(averaged, plots_dir)
        print(f"\n  Plots → {plots_dir}")

        print("  Utilisation timeseries:")
        for w_idx, (start, wr) in enumerate(zip(starts, all_window_results)):
            win_label  = f"win{w_idx+1}_jobs{start//1000}k"
            win_dir    = plots_dir / win_label
            win_dir.mkdir(parents=True, exist_ok=True)
            for method, m in wr.items():
                snaps = m.get("utilisation_snapshots", [])
                if snaps:
                    plot_utilization_timeseries(snaps, method, win_dir)
                    safe = method.replace("+", "_").replace(" ", "_")
                    print(f"    {win_label}/utilization_ts_{safe}.png")

    except Exception as e:
        print(f"  Plots skipped: {e}")

    print("\n" + "=" * 76)
    print("EVALUATION COMPLETE")
    print("=" * 76)


if __name__ == "__main__":
    main()