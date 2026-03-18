"""
11_eagle_evaluation.py
========================================
Evaluate trained PPO agent vs baselines on the Eagle test set.

Key design decisions:
  - All methods evaluate on the SAME fixed window of jobs
    (eval_start_idx=0) — comparisons are only meaningful this way.
  - episode_jobs for evaluation is larger than training (50k default)
    to cover a representative slice of the test workload.
  - Baselines use the eagle_baselines.py (no ACTION_DEFER).
  - EagleHPCEnvWithMetrics (bisect lists, _pfn/_pfc).

Usage:
    # Quick check
    python scripts/11_eagle_evaluation.py --episode-jobs 5000

    # Full evaluation
    python scripts/11_eagle_evaluation.py --episode-jobs 50000
"""

import sys
import json
import argparse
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

# ── Paths ─────────────────────────────────────────────────────────────────────
PROJECT_ROOT   = Path(__file__).parent.parent
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
SPLIT_INFO     = DATA_PROCESSED / "split_infoEagle.json"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_DIR    = PROJECT_ROOT / "results" / "eagle"


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate Eagle PPO vs baselines")
    p.add_argument("--episode-jobs", type=int, default=10_000,
                   help="Jobs per evaluation episode (default: 10000).")
    p.add_argument("--n-episodes", type=int, default=3,
                   help="PPO evaluation episodes to average (default: 3)")
    p.add_argument("--checkpoint", type=str, default=None,
                   help="Path to specific checkpoint dir (default: auto-detect latest)")
    p.add_argument("--baselines-only", action="store_true",
                   help="Skip PPO, run baselines only")
    return p.parse_args()


def load_split_info() -> dict:
    if not SPLIT_INFO.exists():
        print("ERROR: Split info not found.")
        sys.exit(1)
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

    qos_order      = {"standby": 0, "normal": 1, "high": 2}
    df["qos_enc"]  = df["qos"].map(qos_order).fillna(1).astype("float32")
    n              = len(df)
    df["user_freq"]     = (df["user"].map(df["user"].value_counts()) / n).astype("float32")
    df["account_freq"]  = (df["account"].map(df["account"].value_counts()) / n).astype("float32")
    partition_cats      = pd.Categorical(df["partition"])
    df["partition_enc"] = partition_cats.codes.astype("float32")
    n_partitions        = float(max(partition_cats.codes.max(), 1))
    t0 = df["submit_time"].min()
    df["submit_sec"] = (df["submit_time"] - t0).dt.total_seconds().astype("float32")
    df = df.drop(columns=["user", "account", "partition", "qos", "submit_time"])
    for col in ["wallclock_req", "nodes_req", "processors_req",
                "gpus_req", "mem_req", "run_time"]:
        df[col] = df[col].astype("float32")

    col_index  = {c: i for i, c in enumerate(df.columns)}
    data_array = df.to_numpy(dtype="float32")
    data_ref   = ray.put({"data": data_array, "col_index": col_index,
                          "n_partitions": n_partitions})
    print(f"  Test set in object store: {data_array.nbytes/1e6:.0f} MB "
          f"({len(data_array):,} jobs)")
    return data_ref, len(data_array)


def load_policy_torch(checkpoint_path: Path):
    """
    Carrega a política PPO directamente do policy_state.pkl sem workers Ray.

    Estrutura do pkl (confirmada no checkpoint Eagle):
      state['weights'] = {
        '_hidden_layers.0._model.0.weight': ndarray,
        '_hidden_layers.0._model.0.bias':   ndarray,
        '_hidden_layers.1._model.0.weight': ndarray,
        '_hidden_layers.1._model.0.bias':   ndarray,
        '_logits._model.0.weight':          ndarray,   ← policy head
        '_logits._model.0.bias':            ndarray,
        '_value_branch_separate.0._model.0.weight': ndarray,
        '_value_branch_separate.0._model.0.bias':   ndarray,
      }

    Reconstrói FCNet com as camadas partilhadas + policy head.
    Aplica action_mask nos logits antes do argmax.
    """
    import pickle
    import torch
    import torch.nn as nn

    policy_pkl = checkpoint_path / "policies" / "default_policy" / "policy_state.pkl"
    if not policy_pkl.exists():
        raise FileNotFoundError(f"policy_state.pkl not found at {policy_pkl}")

    print(f"  Loading: {policy_pkl.relative_to(checkpoint_path.parent.parent.parent)}")

    with open(policy_pkl, "rb") as f:
        state = pickle.load(f)

    weights = state["weights"]

    # ── Detecta arquitectura a partir dos weights ─────────────────────────────
    # Chaves exactas no checkpoint Eagle RLlib:
    #   _hidden_layers.0._model.0.weight  (hidden_dim, obs_dim)
    #   _hidden_layers.1._model.0.weight  (hidden_dim, hidden_dim)
    #   _logits._model.0.weight           (n_actions, hidden_dim)
    # Ignorar _value_branch*
    hidden_keys = sorted(
        [k for k in weights
         if k.startswith("_hidden_layers") and k.endswith(".weight")],
        key=lambda k: int(k.split(".")[1])   # ordena por índice N
    )
    if not hidden_keys:
        raise ValueError(f"No hidden layer keys found. Keys: {list(weights.keys())}")

    obs_dim     = weights[hidden_keys[0]].shape[1]
    hidden_dims = [weights[k].shape[0] for k in hidden_keys]
    n_actions   = weights["_logits._model.0.weight"].shape[0]

    print(f"  Architecture: obs={obs_dim} → {hidden_dims} → {n_actions} actions")

    # ── Reconstrói o modelo ───────────────────────────────────────────────────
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

    # ── Carrega weights ───────────────────────────────────────────────────────
    new_sd = {}
    for i, k in enumerate(hidden_keys):
        bias_k = k.replace(".weight", ".bias")
        new_sd[f"hidden.{i*2}.weight"] = torch.FloatTensor(weights[k])
        new_sd[f"hidden.{i*2}.bias"]   = torch.FloatTensor(weights[bias_k])

    new_sd["logits.weight"] = torch.FloatTensor(weights["_logits._model.0.weight"])
    new_sd["logits.bias"]   = torch.FloatTensor(weights["_logits._model.0.bias"])

    net.load_state_dict(new_sd)
    net.eval()
    print(f"  Weights loaded ({len(new_sd)} tensors, obs_dim={obs_dim})")

    # ── Action function ───────────────────────────────────────────────────────
    def action_fn(obs_dict: dict) -> int:
        obs  = obs_dict["obs"]
        mask = obs_dict.get("action_mask", None)
        with torch.no_grad():
            obs_t  = torch.FloatTensor(obs).unsqueeze(0)
            logits = net(obs_t)[0]
            if mask is not None:
                mask_t = torch.FloatTensor(mask)
                # Mask invalid actions with large negative value
                logits = logits + (1.0 - mask_t) * (-1e9)
            return int(logits.argmax().item())

    return action_fn, obs_dim


def evaluate_ppo(checkpoint_path: Path, env_config: dict, n_episodes: int) -> dict | None:
    """
    Avalia o agente PPO sem overhead do Ray.
    Usa Policy.from_checkpoint (RLlib) ou PyTorch directo como fallback.
    Elimina o overhead de ~170s do Trainable.setup.
    """
    print(f"  Loading policy (no Ray workers)...")
    try:
        action_fn, ckpt_obs_dim = load_policy_torch(checkpoint_path)
    except Exception as e:
        print(f"  ✗ Failed to load policy: {e}")
        return None

    # Verify obs_dim matches the current environment before running episodes
    env_test       = EagleHPCEnvWithMetrics(env_config)
    obs_test, _    = env_test.reset()
    actual_obs_dim = len(obs_test["obs"])
    if ckpt_obs_dim != actual_obs_dim:
        print(f"  ✗ obs_dim mismatch: checkpoint={ckpt_obs_dim}, env={actual_obs_dim}")
        print(f"    This checkpoint was trained with a different env version.")
        print(f"    Retrain with 10_eagle_train.py to get a compatible checkpoint.")
        return None
    print(f"  obs_dim verified: {actual_obs_dim} ✓")

    all_metrics = []
    for ep in range(n_episodes):
        env    = EagleHPCEnvWithMetrics(env_config)
        obs, _ = env.reset()
        done   = False
        steps  = 0
        while not done:
            action = action_fn(obs)
            obs, _, done, _, _ = env.step(action)
            steps += 1
        m = env.get_metrics()
        all_metrics.append(m)
        print(f"    ep {ep+1}/{n_episodes}: "
              f"{m['jobs_completed']} jobs · "
              f"wait={m['avg_wait_time_h']:.2f}h · "
              f"core_waste={m['avg_core_waste_pct']:.1f}%  "
              f"({steps} steps)")

    scalar_keys = [
        "jobs_completed", "jobs_started",
        "avg_wait_time_h", "avg_turnaround_h", "avg_slowdown",
        "avg_core_waste_pct", "avg_mem_waste_pct", "avg_gpu_waste_pct",
        "util_standard", "util_large", "util_huge", "util_gpu",
    ]
    averaged = {k: float(np.mean([m[k] for m in all_metrics if k in m]))
                for k in scalar_keys}
    averaged["completed_jobs_details"] = all_metrics[-1].get("completed_jobs_details", [])
    averaged["utilisation_snapshots"]  = all_metrics[-1].get("utilisation_snapshots", [])
    return averaged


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
              f"{m.get('jobs_completed',0):>7}")

    if "PPO" in results:
        print("\n" + "=" * 76)
        print("PPO IMPROVEMENTS vs FCFS+BestFit")
        print("=" * 76)
        ppo  = results["PPO"]
        base = results.get("FCFS+BestFit", {})
        for metric, label in [
            ("avg_wait_time_h",    "Wait time    "),
            ("avg_slowdown",       "Slowdown     "),
            ("avg_core_waste_pct", "Core waste   "),
            ("avg_mem_waste_pct",  "Memory waste "),
        ]:
            bv = base.get(metric, 0)
            pv = ppo.get(metric, 0)
            if bv > 0:
                imp = (bv - pv) / bv * 100
                sign = "↓" if imp > 0 else "↑"
                print(f"  {label}: {imp:+.1f}%  ({bv:.3f} → {pv:.3f})  {sign}")


def main():
    args = parse_args()

    print("\n" + "=" * 76)
    print("EAGLE EVALUATION")
    print("=" * 76 + "\n")

    info      = load_split_info()
    test_path = info["test_parquet"]

    print(f"Test set   : {test_path}")
    print(f"Test jobs  : {info['n_test']:,}")
    print(f"Period     : {info['test_start']} → {info['test_end']}")
    print(f"Eval jobs  : {args.episode_jobs:,}  "
          f"({'quick' if args.episode_jobs <= 5000 else 'full'} mode)\n")

    # Find checkpoint
    checkpoint = None
    if not args.baselines_only:
        try:
            cp_path    = Path(args.checkpoint) if args.checkpoint else CHECKPOINT_DIR
            checkpoint = find_best_checkpoint(cp_path)
        except FileNotFoundError as e:
            print(f"WARNING: {e} — running baselines only.\n")

    # Ray only needed for dataset object store — no workers required
    ray.init(ignore_reinit_error=True, num_cpus=1, include_dashboard=False)
    print("Loading test dataset...")
    data_ref, n_test = load_dataset(test_path)

    # All methods use the same fixed window
    env_config = {
        "data_ref":         data_ref,
        "window_size":      32,
        "max_jobs_episode": args.episode_jobs,
        "backfill_enabled": True,
        "eval_start_idx":   10_000,  # skip burst start — more representative
    }

    cap = min(args.episode_jobs, n_test)
    print(f"Eval window: jobs [0 → {cap:,}] (fixed)\n")

    results = {}

    # ── PPO ───────────────────────────────────────────────────────────────────
    if checkpoint is not None:
        print("[1] PPO agent...")
        r = evaluate_ppo(checkpoint, env_config, args.n_episodes)
        if r is not None:
            results["PPO"] = r
            print(f"  ✓ {r['jobs_completed']:.0f} jobs completed\n")
    else:
        print("[1] PPO: skipped\n")

    # ── Baselines ─────────────────────────────────────────────────────────────
    baselines = {
        "FCFS+BestFit":  evaluate_fcfs_bestfit,
        "FCFS+FirstFit": evaluate_fcfs_firstfit,
        "SJF+BestFit":   evaluate_sjf_bestfit,
        "WorstFit":      evaluate_backfill_only,
        "Random":        evaluate_random,
    }

    start_n = 2 if checkpoint else 1
    for i, (name, fn) in enumerate(baselines.items(), start_n):
        print(f"[{i}] {name}...")
        env = EagleHPCEnvWithMetrics(env_config)
        results[name] = fn(env)
        m = results[name]
        print(f"  ✓ {m['jobs_completed']} jobs · "
              f"wait={m['avg_wait_time_h']:.2f}h · "
              f"core_waste={m['avg_core_waste_pct']:.1f}%\n")

    ray.shutdown()

    print_results(results)

    # ── Save ──────────────────────────────────────────────────────────────────
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp    = datetime.now().strftime("%Y%m%d_%H%M%S")
    metrics_path = RESULTS_DIR / f"eval_{timestamp}.json"
    clean = {
        m: {k: v for k, v in d.items()
            if k not in ("completed_jobs_details", "utilisation_snapshots")}
        for m, d in results.items()
    }
    with open(metrics_path, "w") as f:
        json.dump(clean, f, indent=2)

    print(f"  Metrics : {metrics_path}")

    # ── Plots ─────────────────────────────────────────────────────────────────
    from src.evaluation.visualizations import (
        plot_comparison, plot_utilisation_timeseries
    )
    plots_dir = RESULTS_DIR / f"plots_{timestamp}"
    print("\nGenerating plots...")
    plot_comparison(results, plots_dir)

    for method, m in results.items():
        snaps = m.get("utilisation_snapshots", [])
        if snaps:
            plot_utilisation_timeseries(snaps, method, plots_dir)
            print(f"  Util ts  : {method}")

    print(f"  All plots → {plots_dir}")
    print("\n" + "=" * 76)
    print("EVALUATION COMPLETE")
    print("=" * 76)


if __name__ == "__main__":
    main()