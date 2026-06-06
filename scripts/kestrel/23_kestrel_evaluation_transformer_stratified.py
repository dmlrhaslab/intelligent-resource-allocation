"""
23_kestrel_evaluation_transformer_stratified.py
================================================
Stratified evaluation of the PPO SetTransformer agent vs baselines
on the Kestrel test set.

Identical to 22_kestrel_evaluation_stratified.py but loads a
SetTransformerScheduler checkpoint instead of a standard FCNet policy.

Usage:
    python scripts/kestrel/23_kestrel_evaluation_transformer_stratified.py
    python scripts/kestrel/23_kestrel_evaluation_transformer_stratified.py --episode-jobs 5000 --n-periods 3 --windows-per-period 3
    python scripts/kestrel/23_kestrel_evaluation_transformer_stratified.py --baselines-only
    python scripts/kestrel/23_kestrel_evaluation_transformer_stratified.py --checkpoint checkpoints/my_exp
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
import torch
import pickle

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.envs.kestrel_env import KestrelHPCEnv, N_ACTIONS
from src.models.set_transformer_kestrel2 import SetTransformerScheduler
from gymnasium import spaces

PROJECT_ROOT   = Path(__file__).parent.parent.parent
SPLIT_INFO     = PROJECT_ROOT / "data" / "Kestrel" / "processed" / "split_infoKestrel.json"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_DIR    = PROJECT_ROOT / "results" / "kestrel" / "evaluation"


# ── Argument parsing ──────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Stratified evaluation of PPO SetTransformer on Kestrel test set"
    )
    p.add_argument("--episode-jobs",       type=int, default=20_000,
                   help="Jobs per evaluation window (default: 20000)")
    p.add_argument("--n-periods",          type=int, default=3,
                   help="Number of temporal periods (default: 3)")
    p.add_argument("--windows-per-period", type=int, default=3,
                   help="Windows sampled per period (default: 3 → 9 total)")
    p.add_argument("--checkpoint",         type=str, default=None,
                   help="Path to checkpoint dir. Auto-detects latest if omitted.")
    p.add_argument("--baselines-only",     action="store_true",
                   help="Skip PPO and run baselines only")
    return p.parse_args()


# ── Utilities ─────────────────────────────────────────────────────────────────

def load_split_info() -> dict:
    with open(SPLIT_INFO) as f:
        return json.load(f)


def find_best_checkpoint(checkpoint_dir: Path) -> Path:
    ppo_dirs = sorted(
        [p for p in checkpoint_dir.glob("*/PPO_kestrel-scheduler_*") if p.is_dir()],
        key=lambda p: p.stat().st_mtime,
    )
    ppo_dirs += sorted(
        [p for p in checkpoint_dir.glob("PPO_kestrel-scheduler_*") if p.is_dir()],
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

    # qos_enc already encoded in preprocessing - no re-encoding needed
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


# ── SetTransformer policy loader ──────────────────────────────────────────────

def load_set_transformer_policy(checkpoint_path: Path):
    """
    Load a SetTransformerScheduler checkpoint.

    Handles the RLlib weight key mapping (prefix stripping) and returns
    an action_fn that wraps observations into the Dict format expected
    by SetTransformerScheduler.forward().

    The obs_space is built dynamically from the Kestrel env so the model
    reads total_obs_dim correctly - no hardcoded 380/391 needed.
    """
    
    policy_pkl = checkpoint_path / "policies" / "default_policy" / "policy_state.pkl"
    print(f"  Loading policy from: {policy_pkl.relative_to(checkpoint_path.parent.parent.parent)}")

    with open(policy_pkl, "rb") as f:
        state = pickle.load(f)

    weights = state.get("weights") or state.get("model") or state

    mlp_key = next((k for k in weights if "mlp.0.weight" in k), None)
    if mlp_key is None:
        raise ValueError("Could not find mlp.0.weight in checkpoint")

    logits_key = next((k for k in weights if "logits_layer.weight" in k), None)
    if logits_key is None:
        raise ValueError("Could not find logits_layer.weight in checkpoint")

    mlp_input_dim = weights[mlp_key].shape[1]
    n_actions     = weights[logits_key].shape[0]

    # Inferir obs_dim: mlp_input = embed*6 + rest_dim
    # rest_dim = obs_dim - waiting_dim - running_dim = obs_dim - 224 - 128
    embed_dim   = 64
    rest_dim    = mlp_input_dim - embed_dim * 6  
    obs_dim     = 224 + 128 + rest_dim            # waiting + running + rest

    print(f"  Inferred: mlp_input={mlp_input_dim}, rest_dim={rest_dim}, obs_dim={obs_dim}, n_actions={n_actions}")

    #Use this obs if you want to use set_transformer_kestrel1 with RUN_FEATS=7
    #kestrel_obs_dim = 378
    #If RUN_FEATS=8, 394


    obs_space = spaces.Dict({
        "obs":         spaces.Box(0.0, 1.0, shape=(obs_dim,), dtype=np.float32),
        "action_mask": spaces.Box(0.0, 1.0, shape=(n_actions,), dtype=np.float32),
    })

    model = SetTransformerScheduler(
        obs_space    = obs_space,
        action_space = spaces.Discrete(n_actions),
        num_outputs  = n_actions,
        model_config = {},
        name         = "set_transformer_kestrel",
    )

    model_keys = set(model.state_dict().keys())
    filtered_w = {}
    for k, v in weights.items():
        clean_k = k
        for prefix in ["_model.", "model.", "module.", "default_policy."]:
            if clean_k.startswith(prefix):
                clean_k = clean_k[len(prefix):]
        if clean_k not in model_keys and "." in clean_k:
            suffix = clean_k.split(".", 1)[1]
            if suffix in model_keys:
                clean_k = suffix
        if clean_k in model_keys:
            filtered_w[clean_k] = torch.FloatTensor(v)

    missing = model_keys - set(filtered_w.keys())
    print(f"  Matched keys: {len(filtered_w)}/{len(model_keys)}")
    if missing:
        print(f"  ⚠ Missing keys (random init): {missing}")

    model.load_state_dict(filtered_w, strict=False)
    model.eval()
    print(f"  ✓ SetTransformerScheduler loaded (obs_dim={obs_dim}, n_actions={n_actions})\n")

    def action_fn(obs_dict: dict) -> int:
        with torch.no_grad():
            input_dict = {
                "obs": {
                    "obs":         torch.FloatTensor(obs_dict["obs"]).unsqueeze(0),
                    "action_mask": torch.FloatTensor(obs_dict["action_mask"]).unsqueeze(0),
                }
            }
            logits, _ = model.forward(input_dict, None, None)
            return int(logits.argmax(dim=-1).item())

    return action_fn



# ── Stratified window generation ──────────────────────────────────────────────

def compute_stratified_starts(n_test: int, episode_jobs: int,
                               n_periods: int, windows_per_period: int):
    """
    Divide the test set into n_periods equal temporal periods and sample
    windows_per_period windows uniformly from each period.
    """
    period_size = n_test // n_periods
    starts, labels, period_ids = [], [], []

    for p in range(n_periods):
        p_start = p * period_size
        p_end   = min((p + 1) * period_size, n_test) - episode_jobs
        if p_end <= p_start:
            continue

        step = max(1, (p_end - p_start) // (windows_per_period + 1))
        for w in range(1, windows_per_period + 1):
            s = p_start + w * step
            if s + episode_jobs <= n_test:
                starts.append(s)
                labels.append(f"P{p+1}W{w}")
                period_ids.append(p + 1)

    return starts, labels, period_ids


# ── Runner (no render for speed) ─────────────────────────────────────────────

def run_ppo_on_window(action_fn, env, render_path=None) -> dict:
    """Run the SetTransformer policy for one window."""
    import contextlib
    obs, _ = env.reset()
    done   = False
    steps  = 0
    render_file = open(render_path, "w", encoding="utf-8") if render_path else None
    try:
        while not done:
            action = action_fn(obs)
            obs, _, done, _, _ = env.step(action)
            steps += 1
            if render_file and (steps % 50 == 0 or done):
                with contextlib.redirect_stdout(render_file):
                    env.render(last_action=action)
    finally:
        if render_file:
            render_file.close()
    m = env.get_metrics()
    m["steps"] = steps
    return m


# ── Baselines ─────────────────────────────────────────────────────────────────

def evaluate_fcfs_firstfit(env) -> dict:
    """FCFS + FirstFit: first eligible pool in order. Primary baseline."""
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
    """MemoryFitBest: smallest eligible pool by memory waste. Informed upper bound."""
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
    """WorstFit: largest eligible pool. Lower bound - maximises waste."""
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
    """Random valid action. Absolute lower bound. Fixed seed for reproducibility."""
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

def enrich_metrics(m: dict, env) -> dict:
    """Add per-pool utilization metrics."""
    from src.envs.kestrel_env import POOL_SPECS
    pool_free = (env.env.pool_free_nodes if hasattr(env, "env")
                 else env.pool_free_nodes)
    for pool, spec in POOL_SPECS.items():
        used = spec["nodes"] - pool_free.get(pool, spec["nodes"])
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


def aggregate_by_period(all_results: list, period_ids: list, n_periods: int) -> dict:
    methods   = all_results[0].keys()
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
    print(f"{'Method':<25} {'Wait(h)':>8} {'Slowdown':>9} "
          f"{'CoreW%':>8} {'MemW%':>7} {'GPUW%':>7} "
          f"{'Std%':>6} {'Big%':>6} {'G384%':>6} {'G768%':>7} {'G1536%':>8} {'Jobs':>7}")
    print("-" * 110)
    for method, m in results.items():
        print(f"{method:<25} "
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


def print_distribution(all_results, methods, metric="avg_wait_time_h", label="Wait time (h)"):
    print(f"\n{'─' * 76}")
    print(f"DISTRIBUTION ACROSS ALL WINDOWS  [{label}]  (mean ± std  |  min → max)")
    print(f"{'─' * 76}")
    for method in methods:
        vals = [wr[method][metric] for wr in all_results
                if method in wr and metric in wr[method]]
        if not vals:
            continue
        print(f"  {method:<25}  {np.mean(vals):6.2f} ± {np.std(vals):5.2f}  "
              f"|  {min(vals):6.2f} → {max(vals):6.2f}")


def print_ppo_vs_fcfs(averaged: dict, ppo_label: str = "PPO (SetTransformer)"):
    if ppo_label not in averaged:
        return
    print("\n" + "=" * 110)
    print(f"{ppo_label} vs FCFS+FirstFit  (averaged across all windows)")
    print("=" * 110)
    ppo  = averaged[ppo_label]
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


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    print("\n" + "=" * 76)
    print("KESTREL STRATIFIED EVALUATION - SetTransformer")
    print("=" * 76 + "\n")

    info      = load_split_info()
    test_path = info["test_parquet"]
    n_test    = info["n_test"]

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
    for s, lbl, pid in zip(starts, win_labels, period_ids):
        print(f"  [{lbl}] Period {pid}  jobs [{s:,} → {s + args.episode_jobs:,}]")

    t_start_total = time.time()

    # ── Init Ray ONCE ─────────────────────────────────────────────────────────
    ray.init(ignore_reinit_error=True, num_cpus=1, include_dashboard=False)
    print("\nLoading test dataset...")
    data_ref, _ = load_dataset(test_path)

    # ── Load SetTransformer policy ONCE ───────────────────────────────────────
    action_fn  = None
    ppo_label  = "PPO (SetTransformer)"
    if not args.baselines_only:
        try:
            cp_path    = Path(args.checkpoint) if args.checkpoint else CHECKPOINT_DIR
            checkpoint = find_best_checkpoint(cp_path)
            print("\nLoading SetTransformer policy (once, reused across all windows)...")
            action_fn = load_set_transformer_policy(checkpoint)
        except Exception as e:
            print(f"WARNING: Could not load SetTransformer - {e}\n"
                  f"Running baselines only.\n")

    # ── Baselines ─────────────────────────────────────────────────────────────
    baselines = {
        "FCFS+FirstFit": evaluate_fcfs_firstfit,
        "MemoryFitBest": evaluate_memory_fit_best,
        "WorstFit":      evaluate_worst_fit,
        "Random":        evaluate_random,
    }

    # ── Run all windows ───────────────────────────────────────────────────────
    all_window_results = []
    methods_seen       = []
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dir_plot = RESULTS_DIR / f"plots23_{timestamp}"
    dir_plot.mkdir(parents=True, exist_ok=True)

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

        # PPO SetTransformer 
        if action_fn is not None:
            t0  = time.time()
            env = KestrelHPCEnv(dict(env_config))
            render_path = dir_plot / f"render_ppo_{label}.txt"
            m   = run_ppo_on_window(action_fn, env, render_path)
            m   = enrich_metrics(m, env)
            window_results[ppo_label] = m
            if ppo_label not in methods_seen:
                methods_seen.append(ppo_label)
            print(f"  [1] {ppo_label:<20} ✓  "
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
            print(f"  [{i}] {name:<20} ✓  "
                  f"wait={m['avg_wait_time_h']:.2f}h  "
                  f"slowdown={m['avg_slowdown']:.2f}  "
                  f"jobs={m['jobs_completed']}  "
                  f"({time.time()-t0:.0f}s)")

        all_window_results.append(window_results)
        elapsed   = time.time() - t_start_total
        remaining = elapsed / (w_idx + 1) * (n_windows - w_idx - 1)
        print(f"  Window done in {time.time()-t_win:.0f}s  |  "
              f"Elapsed: {elapsed/60:.1f}min  |  ETA: {remaining/60:.1f}min")

    ray.shutdown()

    # ── Aggregate and report ──────────────────────────────────────────────────
    averaged  = aggregate_windows(all_window_results)
    by_period = aggregate_by_period(all_window_results, period_ids, args.n_periods)

    print_results_table(averaged, title=f"AVERAGED RESULTS ({n_windows} windows x "
                                         f"{args.episode_jobs:,} jobs) - SetTransformer")
    print_ppo_vs_fcfs(averaged, ppo_label)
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
                print(f"    {method:<25}  wait={wt:.2f}h  slowdown={sl:.2f}")

    # Per-window table
    print(f"\n{'─' * 76}")
    print("PER-WINDOW DETAIL  [wait_h]")
    print(f"{'─' * 76}")
    header = f"{'Method':<25}" + "".join(f"  {lbl:>6}" for lbl in win_labels)
    print(header)
    for method in methods_seen:
        row = f"{method:<25}"
        for wr in all_window_results:
            if method in wr:
                row += f"  {wr[method]['avg_wait_time_h']:>5.1f}h"
        print(row)

    # ── Save results ──────────────────────────────────────────────────────────
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
   

    dir_plot = RESULTS_DIR / f"plots23_{timestamp}"
    dir_plot.mkdir(parents=True, exist_ok=True)
    per_window_path = dir_plot / f"eval23_per_window_{timestamp}.json"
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

    avg_path = dir_plot / f"eval23_averaged_{timestamp}.json"
    with open(avg_path, "w") as f:
        json.dump({
            method: {k: v for k, v in m.items() if k in SCALAR_KEYS}
            for method, m in averaged.items()
        }, f, indent=2)

    period_path = dir_plot / f"eval23_by_period_{timestamp}.json"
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
        plots_dir = RESULTS_DIR / f"plots23_{timestamp}"
        plots_dir.mkdir(parents=True, exist_ok=True)
        plot_comparison(averaged, plots_dir)
        print(f"  Plots       : {plots_dir}")
    except Exception as e:
        print(f"  Plots skipped: {e}")

    total_time = time.time() - t_start_total
    print(f"\n  Total time  : {total_time/60:.1f} min")
    print("\n" + "=" * 76)
    print("STRATIFIED EVALUATION COMPLETE - SetTransformer")
    print("=" * 76)


if __name__ == "__main__":
    main()