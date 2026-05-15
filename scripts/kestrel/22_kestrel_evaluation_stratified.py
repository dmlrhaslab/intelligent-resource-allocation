"""
22_kestrel_evaluation_stratified.py
=====================================
Stratified evaluation of the PPO agent vs baselines on the Kestrel test set.

Divides the test set into N temporal periods and samples K windows per period,
ensuring uniform coverage of low, medium, and high load conditions.
No render output — faster execution for large-scale evaluation.

Key differences vs 21_kestrel_evaluation.py:
  - Stratified windows by temporal period (no manual selection bias)
  - No render files (saves ~30% time per window)
  - Reporting with mean ± std, min, max per method
  - Per-period breakdown for temporal analysis
  - Window labels include period and position (e.g. P1W2)

Usage:
    python scripts/kestrel/22_kestrel_evaluation_stratified.py
    python scripts/kestrel/22_kestrel_evaluation_stratified.py --episode-jobs 5000 --n-periods 3 --windows-per-period 3
    python scripts/kestrel/22_kestrel_evaluation_stratified.py --baselines-only
    python scripts/kestrel/22_kestrel_evaluation_stratified.py --checkpoint checkpoints/my_exp

Baselines:
    FCFS+FirstFit  - SLURM default (primary baseline)
    MemoryFitBest  - memory-aware heuristic (informed upper bound)
    WorstFit       - worst-fit (lower bound)
    Random         - random valid action (absolute lower bound)
"""

import sys
import json
import argparse
import time
from pathlib import Path
from datetime import datetime

import ray
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.envs.kestrel_env import KestrelHPCEnv

PROJECT_ROOT   = Path(__file__).parent.parent.parent
SPLIT_INFO     = PROJECT_ROOT / "data" / "Kestrel" / "processed" / "split_infoKestrel.json"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_DIR    = PROJECT_ROOT / "results" / "kestrel" / "evaluation"


# ── Argument parsing ──────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Stratified evaluation of PPO scheduler on Kestrel test set"
    )
    p.add_argument("--episode-jobs",       type=int,   default=10_000,
                   help="Jobs per evaluation window (default: 10000)")
    p.add_argument("--n-periods",          type=int,   default=3,
                   help="Number of temporal periods to stratify over (default: 3)")
    p.add_argument("--windows-per-period", type=int,   default=3,
                   help="Evaluation windows sampled per period (default: 3 → 9 total)")
    p.add_argument("--checkpoint",         type=str,   default=None,
                   help="Path to checkpoint dir or experiment. Auto-detects latest if omitted.")
    p.add_argument("--baselines-only",     action="store_true",
                   help="Skip PPO and run baselines only")
    return p.parse_args()


# ── Utilities ─────────────────────────────────────────────────────────────────

def load_split_info() -> dict:
    with open(SPLIT_INFO) as f:
        return json.load(f)

# PPO_kestrel-scheduler_c8cb7_00000
def find_best_checkpoint(checkpoint_dir: Path) -> Path:
    ppo_dirs = sorted(
        [p for p in checkpoint_dir.glob("*/PPO_*") if p.is_dir()],
        key=lambda p: p.stat().st_mtime,
    )
    ppo_dirs += sorted(
        [p for p in checkpoint_dir.glob("*/PPO_*") if p.is_dir()],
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
    """Load and preprocess the test dataset into the Ray object store."""
    NEEDED_COLS = [
        "submit_time", "wallclock_req", "nodes_req", "processors_req",
        "gpus_req", "mem_req", "qos_enc", "run_time",
    ]
    df = pd.read_parquet(parquet_path, columns=NEEDED_COLS)
    df = df.sort_values("submit_time").reset_index(drop=True)

    # qos_enc already encoded in preprocessing — no re-encoding needed here
    t0 = df["submit_time"].min()
    df["submit_sec"] = (df["submit_time"] - t0).dt.total_seconds().astype("float32")
    df = df.drop(columns=["submit_time"])

    for col in ["wallclock_req", "nodes_req", "processors_req",
                "gpus_req", "mem_req", "run_time", "qos_enc"]:
        df[col] = df[col].astype("float32")

    col_index  = {c: i for i, c in enumerate(df.columns)}
    data_array = df.to_numpy(dtype="float32")

    data_ref = ray.put({"data": data_array, "col_index": col_index})
    print(f"  Dataset in object store: {data_array.nbytes/1e6:.0f} MB "
          f"({len(data_array):,} jobs)")
    return data_ref, len(data_array)


def load_policy_once(checkpoint_path: Path):
    """Load policy weights ONCE — reused across all evaluation windows."""
    import pickle
    import torch
    import torch.nn as nn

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
        new_sd[f"hidden.{i*2}.bias"]   = torch.FloatTensor(
            weights[k.replace(".weight", ".bias")]
        )
    new_sd["logits.weight"] = torch.FloatTensor(weights["_logits._model.0.weight"])
    new_sd["logits.bias"]   = torch.FloatTensor(weights["_logits._model.0.bias"])
    net.load_state_dict(new_sd)
    net.eval()
    print(f"  Weights loaded — obs_dim={obs_dim}")

    def action_fn(obs_dict):
        import torch as _t
        obs  = obs_dict["obs"]
        mask = obs_dict.get("action_mask", None)
        if mask is not None:
            obs = np.concatenate([obs, mask])
        with _t.no_grad():
            logits = net(_t.FloatTensor(obs).unsqueeze(0))[0]
            if mask is not None:
                logits = logits + (1.0 - _t.FloatTensor(mask)) * (-1e9)
        return int(logits.argmax().item())

    return action_fn, obs_dim


# ── Stratified window generation ──────────────────────────────────────────────

def compute_stratified_starts(n_test: int, episode_jobs: int,
                               n_periods: int, windows_per_period: int):
    """
    Divide the test set into n_periods equal temporal periods and sample
    windows_per_period windows uniformly from each period.

    Returns:
        starts : list of int — start indices for each evaluation window
        labels : list of str — human-readable label (e.g. "P1W2")
        periods : list of int — period index (1-based) for each window
    """
    period_size = n_test // n_periods
    starts, labels, period_ids = [], [], []

    for p in range(n_periods):
        p_start = p * period_size
        p_end   = min((p + 1) * period_size, n_test) - episode_jobs
        if p_end <= p_start:
            continue

        # Sample windows_per_period points uniformly within the period
        step = max(1, (p_end - p_start) // (windows_per_period + 1))
        for w in range(1, windows_per_period + 1):
            s = p_start + w * step
            if s + episode_jobs <= n_test:
                starts.append(s)
                labels.append(f"P{p+1}W{w}")
                period_ids.append(p + 1)

    return starts, labels, period_ids


# ── PPO runner (no render) ────────────────────────────────────────────────────

def run_ppo_on_window(action_fn, env) -> dict:
    """
    Run the PPO policy for one evaluation window.
    No render output — optimised for speed in large-scale evaluation.
    """
    obs, _ = env.reset()
    done   = False
    steps  = 0

    while not done:
        action = action_fn(obs)
        obs, _, done, _, _ = env.step(action)
        steps += 1

    m = env.get_metrics()
    m["steps"] = steps
    return m


# ── Baselines ─────────────────────────────────────────────────────────────────

def evaluate_fcfs_firstfit(env) -> dict:
    """
    FCFS + FirstFit: always pick the first eligible pool in order
    (standard → bigmem → gpu_384 → gpu_768 → gpu_1536).
    Mirrors SLURM default behaviour — primary baseline.
    """
    from src.envs.kestrel_env import N_ACTIONS
    obs, _ = env.reset()
    done   = False
    while not done:
        mask   = obs["action_mask"]
        action = next((i for i in range(N_ACTIONS) if mask[i] > 0), 0)
        obs, _, done, _, _ = env.step(action)
    m = env.get_metrics()
    m["invalid_action_count"] = 0
    m["invalid_action_rate"]  = 0.0
    return m


def evaluate_memory_fit_best(env) -> dict:
    """
    MemoryFitBest: pick the smallest eligible pool that fits memory requirements.
    Minimises memory waste — informed upper bound heuristic.
    """
    from src.envs.kestrel_env import POOL_NAMES, POOL_SPECS, N_ACTIONS
    obs, _ = env.reset()
    done   = False
    while not done:
        mask = obs["action_mask"]
        job  = env._job_to_schedule
        if job is not None:
            mem_gb      = job["mem_req_mb"] / 1024.0
            best_action = None
            best_waste  = float("inf")
            for i, pool in enumerate(POOL_NAMES):
                if mask[i] == 0:
                    continue
                pool_mem  = POOL_SPECS[pool]["mem_gb"] * max(job["nodes_req"], 1)
                mem_waste = pool_mem - mem_gb
                if mem_waste < best_waste:
                    best_waste  = mem_waste
                    best_action = i
            action = best_action if best_action is not None else 0
        else:
            action = next((i for i in range(N_ACTIONS) if mask[i] > 0), 0)
        obs, _, done, _, _ = env.step(action)
    m = env.get_metrics()
    m["invalid_action_count"] = 0
    m["invalid_action_rate"]  = 0.0
    return m


def evaluate_worst_fit(env) -> dict:
    """
    WorstFit: always pick the largest eligible pool.
    Lower bound — maximises resource waste.
    """
    from src.envs.kestrel_env import N_ACTIONS
    obs, _ = env.reset()
    done   = False
    while not done:
        mask   = obs["action_mask"]
        action = next((i for i in reversed(range(N_ACTIONS)) if mask[i] > 0), 0)
        obs, _, done, _, _ = env.step(action)
    m = env.get_metrics()
    m["invalid_action_count"] = 0
    m["invalid_action_rate"]  = 0.0
    return m


def evaluate_random(env) -> dict:
    """
    Random: uniformly random valid action. Absolute lower bound.
    Fixed seed (42) for reproducibility across runs.
    """
    from src.envs.kestrel_env import N_ACTIONS
    rng    = np.random.default_rng(42)
    obs, _ = env.reset()
    done   = False
    steps  = 0
    while not done:
        mask   = obs["action_mask"]
        valid  = [i for i in range(N_ACTIONS) if mask[i] > 0]
        action = int(rng.choice(valid)) if valid else 0
        obs, _, done, _, _ = env.step(action)
        steps += 1
    m = env.get_metrics()
    m["invalid_action_count"] = 0
    m["invalid_action_rate"]  = 0.0
    return m


# ── Metrics ───────────────────────────────────────────────────────────────────

def enrich_metrics(m: dict, env: KestrelHPCEnv) -> dict:
    """Add Kestrel-specific pool utilization metrics to the metrics dict."""
    from src.envs.kestrel_env import POOL_SPECS
    for pool, spec in POOL_SPECS.items():
        used = spec["nodes"] - env.pool_free_nodes.get(pool, spec["nodes"])
        m[f"util_{pool}"] = used / spec["nodes"]
    m.setdefault("wait_time_std_h",          0.0)
    m.setdefault("p95_wait_time_h",          0.0)
    m.setdefault("jain_fairness_index",      1.0)
    m.setdefault("throughput_jobs_per_hour", 0.0)
    m.setdefault("invalid_action_count",     0)
    m.setdefault("invalid_action_rate",      0.0)
    m.setdefault("utilization_snapshots",    [])
    return m


SCALAR_KEYS = [
    "jobs_completed", "jobs_started",
    "avg_wait_time_h", "avg_turnaround_h", "avg_slowdown",
    "avg_core_waste_pct", "avg_mem_waste_pct", "avg_gpu_waste_pct",
    "util_standard", "util_bigmem", "util_gpu_384", "util_gpu_768", "util_gpu_1536",
    "invalid_action_count", "invalid_action_rate",
    "throughput_jobs_per_hour", "wait_time_std_h",
    "p95_wait_time_h", "jain_fairness_index",
]


def aggregate_windows(all_results: list) -> dict:
    """Compute mean across all windows for each method."""
    methods  = all_results[0].keys()
    averaged = {}
    for method in methods:
        vals = [r[method] for r in all_results if method in r]
        averaged[method] = {
            k: float(np.mean([v[k] for v in vals if k in v]))
            for k in SCALAR_KEYS if any(k in v for v in vals)
        }
        averaged[method]["utilization_snapshots"] = []
    return averaged


def aggregate_by_period(all_results: list, period_ids: list,
                         n_periods: int) -> dict:
    """Compute per-period mean for each method."""
    methods = all_results[0].keys()
    by_period = {}
    for p in range(1, n_periods + 1):
        p_results = [r for r, pid in zip(all_results, period_ids) if pid == p]
        if not p_results:
            continue
        by_period[p] = {}
        for method in methods:
            vals = [r[method] for r in p_results if method in r]
            by_period[p][method] = {
                k: float(np.mean([v[k] for v in vals if k in v]))
                for k in SCALAR_KEYS if any(k in v for v in vals)
            }
    return by_period


# ── Reporting ─────────────────────────────────────────────────────────────────

def print_results_table(results: dict, title: str = "RESULTS"):
    print("\n" + "=" * 110)
    print(title)
    print("=" * 110)
    print(f"{'Method':<20} {'Wait(h)':>8} {'Slowdown':>9} "
          f"{'CoreW%':>8} {'MemW%':>7} {'GPUW%':>7} "
          f"{'Std%':>6} {'Big%':>6} {'G384%':>6} {'G768%':>7} {'G1536%':>8} {'Jobs':>7}")
    print("-" * 110)
    for method, m in results.items():
        print(f"{method:<20} "
              f"{m.get('avg_wait_time_h',    0):>8.2f} "
              f"{m.get('avg_slowdown',       0):>9.2f} "
              f"{m.get('avg_core_waste_pct', 0):>8.1f} "
              f"{m.get('avg_mem_waste_pct',  0):>7.1f} "
              f"{m.get('avg_gpu_waste_pct',  0):>7.1f} "
              f"{m.get('util_standard',      0)*100:>6.1f} "
              f"{m.get('util_bigmem',        0)*100:>6.1f} "
              f"{m.get('util_gpu_384',       0)*100:>6.1f} "
              f"{m.get('util_gpu_768',       0)*100:>7.1f} "
              f"{m.get('util_gpu_1536',      0)*100:>8.1f} "
              f"{int(m.get('jobs_completed', 0)):>7}")


def print_distribution(all_results: list, methods: list, metric: str = "avg_wait_time_h",
                        label: str = "Wait time (h)"):
    """Print mean ± std | min → max for a given metric across all windows."""
    print(f"\n{'─' * 76}")
    print(f"DISTRIBUTION ACROSS ALL WINDOWS  [{label}]  (mean ± std  |  min → max)")
    print(f"{'─' * 76}")
    for method in methods:
        vals = [wr[method][metric] for wr in all_results
                if method in wr and metric in wr[method]]
        if not vals:
            continue
        print(f"  {method:<20}  {np.mean(vals):6.2f} ± {np.std(vals):5.2f}  "
              f"|  {min(vals):6.2f} → {max(vals):6.2f}")


def print_ppo_vs_fcfs(averaged: dict):
    """Print PPO improvement/degradation vs FCFS+FirstFit."""
    if "PPO" not in averaged:
        return
    print("\n" + "=" * 110)
    print("PPO vs FCFS+FirstFit  (averaged across all windows)")
    print("=" * 110)
    ppo  = averaged["PPO"]
    base = averaged.get("FCFS+FirstFit", {})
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


# ── Obs-dim padding wrapper ───────────────────────────────────────────────────

class ObsPadWrapper:
    """Pads observation to match checkpoint obs_dim when there is a mismatch."""
    def __init__(self, env, pad_to: int):
        self.env    = env
        self.pad_to = pad_to

    def _pad(self, obs_dict: dict) -> dict:
        obs     = np.concatenate([obs_dict["obs"], obs_dict["action_mask"]])
        deficit = self.pad_to - len(obs)
        if deficit > 0:
            obs_dict        = dict(obs_dict)
            obs_dict["obs"] = np.pad(obs, (0, deficit), mode="constant")
        return obs_dict

    def reset(self, **kwargs):
        obs_dict, info = self.env.reset(**kwargs)
        return self._pad(obs_dict), info

    def step(self, action):
        obs_dict, reward, terminated, truncated, info = self.env.step(action)
        return self._pad(obs_dict), reward, terminated, truncated, info

    def get_metrics(self):
        return self.env.get_metrics()

    @property
    def pool_free_nodes(self):
        return self.env.pool_free_nodes


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    print("\n" + "=" * 76)
    print("KESTREL STRATIFIED EVALUATION")
    print("=" * 76 + "\n")

    info      = load_split_info()
    test_path = info["test_parquet"]
    n_test    = info["n_test"]

    # Compute stratified window starts
    starts, win_labels, period_ids = compute_stratified_starts(
        n_test, args.episode_jobs, args.n_periods, args.windows_per_period
    )
    n_windows = len(starts)

    print(f"Test set            : {test_path}")
    print(f"Test jobs           : {n_test:,}")
    print(f"Period              : {info['test_start']} → {info['test_end']}")
    print(f"Episode jobs        : {args.episode_jobs:,}")
    print(f"Periods             : {args.n_periods}")
    print(f"Windows per period  : {args.windows_per_period}")
    print(f"Total windows       : {n_windows}")
    print(f"\nEvaluation windows:")
    for i, (s, lbl, pid) in enumerate(zip(starts, win_labels, period_ids)):
        print(f"  [{lbl}] Period {pid}  jobs [{s:,} → {s + args.episode_jobs:,}]")

    t_start_total = time.time()

    # ── Init Ray ONCE ─────────────────────────────────────────────────────────
    ray.init(ignore_reinit_error=True, num_cpus=1, include_dashboard=False)
    print("\nLoading test dataset...")
    data_ref, _ = load_dataset(test_path)

    # ── Load policy ONCE ──────────────────────────────────────────────────────
    action_fn    = None
    ckpt_obs_dim = None
    if not args.baselines_only:
        try:
            cp_path    = Path(args.checkpoint) if args.checkpoint else CHECKPOINT_DIR
            checkpoint = find_best_checkpoint(cp_path)
            print("\nLoading PPO policy (once, reused across all windows)...")
            action_fn, ckpt_obs_dim = load_policy_once(checkpoint)
        except Exception as e:
            print(f"WARNING: Could not load PPO — {e}\nRunning baselines only.\n")

    # ── Verify obs_dim compatibility ──────────────────────────────────────────
    needs_pad = False
    if action_fn is not None:
        print("  Verifying obs_dim compatibility...")
        probe_env   = KestrelHPCEnv({
            "data_ref":         data_ref,
            "max_jobs_episode": 10,
            "backfill_enabled": True,
            "eval_start_idx":   0,
            "window_size":      32,
        })
        obs_dict, _ = probe_env.reset()
        actual_dim  = len(obs_dict["obs"]) + len(obs_dict["action_mask"])
        probe_env   = None

        print(f"  Checkpoint obs_dim  = {ckpt_obs_dim}")
        print(f"  Environment obs_dim = {actual_dim}")

        if ckpt_obs_dim == actual_dim:
            print("  ✓ obs_dim matched perfectly!\n")
        else:
            diff = ckpt_obs_dim - actual_dim
            print(f"  ⚠ Mismatch (diff={diff:+d})")
            if diff > 0:
                print(f"    → Padding env obs with {diff} zeros\n")
                needs_pad = True
            else:
                print(f"    → WARNING: checkpoint obs_dim < env obs_dim. "
                      f"Evaluation may be unreliable.\n")

    # ── Baselines registry ────────────────────────────────────────────────────
    baselines = {
        "FCFS+FirstFit": evaluate_fcfs_firstfit,
        "MemoryFitBest": evaluate_memory_fit_best,
        "WorstFit":      evaluate_worst_fit,
        "Random":        evaluate_random,
    }

    # ── Run all windows ───────────────────────────────────────────────────────
    all_window_results = []
    methods_seen       = []

    for w_idx, (start, label, period) in enumerate(zip(starts, win_labels, period_ids)):
        t_win = time.time()
        print(f"\n{'─' * 76}")
        print(f"WINDOW {w_idx+1}/{n_windows} [{label}]  Period {period}  "
              f"jobs [{start:,} → {start + args.episode_jobs:,}]")
        print(f"{'─' * 76}")

        env_config = {
            "data_ref":         data_ref,
            "window_size":      32,
            "max_jobs_episode": args.episode_jobs,
            "backfill_enabled": True,
            "eval_start_idx":   start,
        }
        window_results = {}

        # PPO — no render for speed
        if action_fn is not None:
            t0  = time.time()
            env = KestrelHPCEnv(dict(env_config))
            env = ObsPadWrapper(env, ckpt_obs_dim) if needs_pad else env
            m   = run_ppo_on_window(action_fn, env)
            m   = enrich_metrics(m, env.env if needs_pad else env)
            window_results["PPO"] = m
            if "PPO" not in methods_seen:
                methods_seen.append("PPO")
            print(f"  [1] PPO           ✓  "
                  f"wait={m['avg_wait_time_h']:.2f}h  "
                  f"slowdown={m['avg_slowdown']:.2f}  "
                  f"jobs={m['jobs_completed']}  "
                  f"({time.time()-t0:.0f}s)")

        # Baselines
        start_n = 2 if action_fn else 1
        for i, (name, fn) in enumerate(baselines.items(), start_n):
            t0  = time.time()
            env = KestrelHPCEnv(dict(env_config))
            m   = fn(env)
            m   = enrich_metrics(m, env)
            window_results[name] = m
            if name not in methods_seen:
                methods_seen.append(name)
            print(f"  [{i}] {name:<15} ✓  "
                  f"wait={m['avg_wait_time_h']:.2f}h  "
                  f"slowdown={m['avg_slowdown']:.2f}  "
                  f"jobs={m['jobs_completed']}  "
                  f"({time.time()-t0:.0f}s)")

        all_window_results.append(window_results)
        elapsed_total = time.time() - t_start_total
        remaining     = elapsed_total / (w_idx + 1) * (n_windows - w_idx - 1)
        print(f"  Window done in {time.time()-t_win:.0f}s  |  "
              f"Elapsed: {elapsed_total/60:.1f}min  |  "
              f"ETA: {remaining/60:.1f}min")

    ray.shutdown()

    # ── Aggregate and report ──────────────────────────────────────────────────
    averaged  = aggregate_windows(all_window_results)
    by_period = aggregate_by_period(all_window_results, period_ids, args.n_periods)

    print_results_table(averaged, title=f"AVERAGED RESULTS ({n_windows} windows × "
                                         f"{args.episode_jobs:,} jobs)")

    print_ppo_vs_fcfs(averaged)

    # Distribution across all windows
    print_distribution(all_window_results, methods_seen,
                       metric="avg_wait_time_h", label="Wait time (h)")
    print_distribution(all_window_results, methods_seen,
                       metric="avg_slowdown",    label="Slowdown")

    # Per-period breakdown
    print(f"\n{'─' * 76}")
    print("PER-PERIOD BREAKDOWN  [avg_wait_time_h]")
    print(f"{'─' * 76}")
    for p in sorted(by_period.keys()):
        print(f"  Period {p}:")
        for method in methods_seen:
            if method in by_period[p]:
                wt = by_period[p][method].get("avg_wait_time_h", 0)
                sl = by_period[p][method].get("avg_slowdown", 0)
                print(f"    {method:<20}  wait={wt:.2f}h  slowdown={sl:.2f}")

    # Per-window table
    print(f"\n{'─' * 76}")
    print("PER-WINDOW DETAIL  [wait_h]")
    print(f"{'─' * 76}")
    header = f"{'Method':<20}" + "".join(f"  {lbl:>6}" for lbl in win_labels)
    print(header)
    for method in methods_seen:
        row = f"{method:<20}"
        for wr in all_window_results:
            if method in wr:
                row += f"  {wr[method]['avg_wait_time_h']:>5.1f}h"
        print(row)

    # ── Save results ──────────────────────────────────────────────────────────
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Per-window JSON
    per_window_path = RESULTS_DIR / f"eval22_per_window_{timestamp}.json"
    with open(per_window_path, "w") as f:
        json.dump([{
            "window":    i + 1,
            "label":     win_labels[i],
            "period":    period_ids[i],
            "start_idx": s,
            "end_idx":   s + args.episode_jobs,
            "results": {
                method: {k: v for k, v in m.items() if k in SCALAR_KEYS}
                for method, m in wr.items()
            }
        } for i, (s, wr) in enumerate(zip(starts, all_window_results))], f, indent=2)

    # Averaged JSON
    avg_path = RESULTS_DIR / f"eval22_averaged_{timestamp}.json"
    with open(avg_path, "w") as f:
        json.dump({
            method: {k: v for k, v in m.items() if k in SCALAR_KEYS}
            for method, m in averaged.items()
        }, f, indent=2)

    # Per-period JSON
    period_path = RESULTS_DIR / f"eval22_by_period_{timestamp}.json"
    with open(period_path, "w") as f:
        json.dump({
            str(p): {
                method: {k: v for k, v in m.items() if k in SCALAR_KEYS}
                for method, m in period_data.items()
            }
            for p, period_data in by_period.items()
        }, f, indent=2)

    print(f"\n  Per-window  : {per_window_path}")
    print(f"  Averaged    : {avg_path}")
    print(f"  By period   : {period_path}")

    # ── Plots ─────────────────────────────────────────────────────────────────
    try:
        from src.evaluation.kestrel_visualizations import plot_comparison
        plots_dir = RESULTS_DIR / f"plots22_{timestamp}"
        plots_dir.mkdir(parents=True, exist_ok=True)
        plot_comparison(averaged, plots_dir)
        print(f"  Plots       : {plots_dir}")
    except Exception as e:
        print(f"  Plots skipped: {e}")

    total_time = time.time() - t_start_total
    print(f"\n  Total time  : {total_time/60:.1f} min")
    print("\n" + "=" * 76)
    print("STRATIFIED EVALUATION COMPLETE")
    print("=" * 76)


if __name__ == "__main__":
    main()