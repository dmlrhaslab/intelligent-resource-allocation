"""
14.1_eagle_evaluation_stratified.py
====================================
Stratified evaluation of the SetTransformer PPO agent (base, always evaluated)
vs baselines on the Eagle test set. Optionally also evaluates a DQN checkpoint
side by side, in the same windows, with --dqn.

Usage:
    python scripts/14.1_eagle_evaluation_stratified.py
    python scripts/14.1_eagle_evaluation_stratified.py --n-periods 3 --windows-per-period 3
    python scripts/14.1_eagle_evaluation_stratified.py --episode-jobs 5000 --warmup 0.6
    python scripts/14.1_eagle_evaluation_stratified.py --baselines-only
    python scripts/14.1_eagle_evaluation_stratified.py --checkpoint checkpoints/my_exp
    python scripts/14.1_eagle_evaluation_stratified.py --dqn
    python scripts/14.1_eagle_evaluation_stratified.py --dqn --dqn-checkpoint checkpoints/dqn_eagle_v2
"""

import sys
import json
import argparse
import contextlib
import pickle
import time
from pathlib import Path
from datetime import datetime

import random
import torch
import ray
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from gymnasium import spaces
from src.envs.eagle_metrics import EagleHPCEnvWithMetrics
from src.evaluation.eagle_baselines import SIMPLE_EAGLE_BASELINES as baselines

from src.models.set_transformer_eaglev2 import SetTransformerScheduler as EagleSchedulerPPO
from src.models.set_transformer_eagle_dqn import SetTransformerSchedulerDQN as EagleSchedulerDQN

PROJECT_ROOT = Path(__file__).parent.parent.parent


def _reset_seeds(seed: int = 0):
    """Reset all global RNG state before each evaluation run."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
SPLIT_INFO     = PROJECT_ROOT / "data" / "Eagle" / "processed" / "split_infoEagle.json"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_DIR    = PROJECT_ROOT / "results" / "eagle" / "evaluation"


# ── Argument parsing ──────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Stratified evaluation of SetTransformer PPO (base) [+ DQN] scheduler on Eagle test set"
    )
    p.add_argument("--episode-jobs",       type=int,   default=10_000,
                   help="Jobs per evaluation window (default: 20,000)")
    p.add_argument("--n-periods",          type=int,   default=3,
                   help="Number of temporal periods to stratify over (default: 3)")
    p.add_argument("--windows-per-period", type=int,   default=3,
                   help="Evaluation windows sampled per period (default: 3 → 9 total)")
    p.add_argument("--checkpoint",         type=str,   default=None,
                   help="Path to PPO checkpoint dir or experiment. Auto-detects latest if omitted.")
    p.add_argument("--dqn",                action="store_true",
                   help="Also evaluate a DQN checkpoint alongside PPO, in the same windows")
    p.add_argument("--dqn-checkpoint",     type=str,   default=None,
                   help="Path to DQN checkpoint dir or experiment (only used with --dqn). "
                        "Auto-detects latest if omitted.")
    p.add_argument("--baselines-only",     action="store_true",
                   help="Skip PPO (and DQN) and run baselines only")
    p.add_argument("--warmup",             type=float, default=0.0,
                   help="Pre-fill cluster to this utilization before each window "
                        "(0.0 = disabled, 0.7 = 70%% occupied).")
    return p.parse_args()


# ── Utilities ─────────────────────────────────────────────────────────────────

def load_split_info() -> dict:
    with open(SPLIT_INFO) as f:
        return json.load(f)


def find_best_checkpoint(checkpoint_dir: Path, algo_glob: str, algo_label: str) -> Path:
    exp_dirs = sorted(
        [p for p in checkpoint_dir.glob(f"*/{algo_glob}") if p.is_dir()],
        key=lambda p: p.stat().st_mtime,
    )
    exp_dirs += sorted(
        [p for p in checkpoint_dir.glob(algo_glob) if p.is_dir()],
        key=lambda p: p.stat().st_mtime,
    )
    if not exp_dirs:
        raise FileNotFoundError(f"No {algo_label} experiment found under {checkpoint_dir}")
    latest_exp  = exp_dirs[-1]
    checkpoints = list(latest_exp.glob("checkpoint_*"))
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoints in {latest_exp}")
    best = max(checkpoints, key=lambda p: int(p.name.split("_")[-1]))
    print(f"  [{algo_label}] Experiment : {latest_exp.name}")
    print(f"  [{algo_label}] Checkpoint : {best.name}")
    return best


def load_dataset(parquet_path: str):
    NEEDED_COLS = [
        "submit_time", "wallclock_req", "nodes_req", "processors_req",
        "gpus_req", "mem_req", "qos", "run_time",
    ]
    df = pd.read_parquet(parquet_path, columns=NEEDED_COLS)
    df = df.sort_values("submit_time").reset_index(drop=True)

    qos_order     = {"standby": 0, "normal": 1, "high": 2}
    df["qos_enc"] = df["qos"].map(qos_order).fillna(1).astype("float32")

    t0 = df["submit_time"].min()
    df["submit_sec"] = (df["submit_time"] - t0).dt.total_seconds().astype("float32")
    df = df.drop(columns=["qos", "submit_time"])

    for col in ["wallclock_req", "nodes_req", "processors_req",
                "gpus_req", "mem_req", "run_time"]:
        df[col] = df[col].astype("float32")

    col_index  = {c: i for i, c in enumerate(df.columns)}
    data_array = df.to_numpy(dtype="float32")
    data_ref   = ray.put({"data": data_array, "col_index": col_index})
    print(f"  Dataset in object store: {data_array.nbytes/1e6:.0f} MB "
          f"({len(data_array):,} jobs)")
    return data_ref, len(data_array)


# ── Policy loading ────────────────────────────────────────────────────────────

def _match_and_load_weights(model, weights: dict):
    """Shared weight-matching logic (handles RLlib prefix variants)."""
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
        print(f"  Missing keys (random init): {missing}")

    model.load_state_dict(filtered_w, strict=False)
    model.eval()


def load_ppo_policy(checkpoint_path: Path):
    policy_pkl = checkpoint_path / "policies" / "default_policy" / "policy_state.pkl"
    print(f"  Loading: {policy_pkl.relative_to(checkpoint_path.parent.parent.parent.parent)}")

    with open(policy_pkl, "rb") as f:
        state = pickle.load(f)
    weights = state.get("weights", state)

    mlp0_in   = weights["mlp.0.weight"].shape[1]
    rest_dim  = mlp0_in - 64 * 6
    obs_dim   = 224 + 128 + rest_dim
    n_actions = weights["logits_layer.weight"].shape[0]
    print(f"  Inferred obs_dim={obs_dim}, n_actions={n_actions}")

    obs_space = spaces.Dict({
        "obs":         spaces.Box(low=0.0, high=1.0, shape=(obs_dim,), dtype=np.float32),
        "action_mask": spaces.Box(low=0.0, high=1.0, shape=(n_actions,), dtype=np.float32),
    })

    model = EagleSchedulerPPO(
        obs_space=obs_space, action_space=spaces.Discrete(n_actions),
        num_outputs=n_actions, model_config={}, name="set_transformer_eagle_ppo",
    )
    _match_and_load_weights(model, weights)
    print(f"  Weights loaded - obs_dim={obs_dim}")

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


def load_dqn_policy(checkpoint_path: Path):
    policy_pkl = checkpoint_path / "policies" / "default_policy" / "policy_state.pkl"
    print(f"  Loading: {policy_pkl.relative_to(checkpoint_path.parent.parent.parent.parent)}")

    with open(policy_pkl, "rb") as f:
        state = pickle.load(f)
    weights = state.get("weights", state)

    mlp0_in   = weights["mlp.0.weight"].shape[1]
    rest_dim  = mlp0_in - 64 * 6
    obs_dim   = 224 + 128 + rest_dim
    n_actions = weights["q_layer.weight"].shape[0]
    print(f"  Inferred obs_dim={obs_dim}, n_actions={n_actions}")

    obs_space = spaces.Dict({
        "obs":         spaces.Box(low=0.0, high=1.0, shape=(obs_dim,), dtype=np.float32),
        "action_mask": spaces.Box(low=0.0, high=1.0, shape=(n_actions,), dtype=np.float32),
    })

    # q_hiddens=[] / dueling=False must match training-time config exactly -
    # that's what makes forward() return final masked Q-values directly.
    model = EagleSchedulerDQN(
        obs_space=obs_space, action_space=spaces.Discrete(n_actions),
        num_outputs=n_actions, model_config={}, name="set_transformer_eagle_dqn",
        q_hiddens=[], dueling=False,
    )
    _match_and_load_weights(model, weights)
    print(f"  Weights loaded - obs_dim={obs_dim}")

    def action_fn(obs_dict: dict) -> int:
        with torch.no_grad():
            input_dict = {
                "obs": {
                    "obs":         torch.FloatTensor(obs_dict["obs"]).unsqueeze(0),
                    "action_mask": torch.FloatTensor(obs_dict["action_mask"]).unsqueeze(0),
                }
            }
            q_values, _ = model.forward(input_dict, None, None)  # greedy, epsilon=0
            return int(q_values.argmax(dim=-1).item())

    return action_fn


# ── Stratified window generation ─────────────────────────────────────────────
def compute_stratified_starts(n_test: int, episode_jobs: int,
                               n_periods: int, windows_per_period: int):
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


# ── Runner ────────────────────────────────────────────────────────────────────

def run_policy_on_window(action_fn, env, render_path=None) -> dict:
    obs, _ = env.reset()
    done   = False
    steps  = 0

    total_inference_time = 0.0
    inference_times = []
    invalid_count   = 0
    action_counts   = {}

    render_file = open(render_path, "w", encoding="utf-8") if render_path else None
    try:
        while not done:
            t0 = time.perf_counter()
            action = action_fn(obs)
            t1 = time.perf_counter()
            mask = obs["action_mask"]

            if mask[action] == 0:
                invalid_count += 1
                valid = np.where(mask > 0)[0]
                action = int(np.random.choice(valid)) if len(valid) > 0 else 0
            
            action_counts[action] = action_counts.get(action, 0) + 1

            step_time = t1 - t0
            total_inference_time += step_time
            inference_times.append(step_time)

            obs, _, done, _, _ = env.step(action)
            steps += 1
            if render_file and (steps % 50 == 0 or done):
                with contextlib.redirect_stdout(render_file):
                    env.render(last_action=action)
    finally:
        if render_file:
            render_file.close()

    m          = env.get_metrics()
    m["steps"] = steps
    m["action_counts"] = action_counts
    m["total_inference_time_s"] = total_inference_time
    m["avg_inference_time_ms"]  = (total_inference_time / max(steps, 1)) * 1000.0

    if inference_times:
        m["p50_inference_time_ms"] = float(np.percentile(inference_times, 50) * 1000.0)
        m["p95_inference_time_ms"] = float(np.percentile(inference_times, 95) * 1000.0)
        m["p99_inference_time_ms"] = float(np.percentile(inference_times, 99) * 1000.0)
    else:
        m["p50_inference_time_ms"] = 0.0
        m["p95_inference_time_ms"] = 0.0
        m["p99_inference_time_ms"] = 0.0

    return m


# ── Metrics ───────────────────────────────────────────────────────────────────

SCALAR_KEYS = [
    "jobs_completed", "jobs_started",
    "avg_wait_time_h", "avg_turnaround_h", "avg_slowdown",
    "avg_core_waste_pct", "avg_mem_waste_pct", "avg_gpu_waste_pct",
    "util_standard", "util_large", "util_huge", "util_gpu",
    "invalid_action_count", "invalid_action_rate",
    "throughput_jobs_per_hour", "wait_time_std_h",
    "p95_wait_time_h", "jain_fairness_index",
    "total_inference_time_s", "avg_inference_time_ms",
    "p50_inference_time_ms", "p95_inference_time_ms", "p99_inference_time_ms"
]

def _merge_action_counts(vals: list) -> dict:
    merged = {}
    for v in vals:
        for k, c in v.get("action_counts", {}).items():
            merged[int(k)] = merged.get(int(k), 0) + c
    return merged


def aggregate_windows(all_results: list) -> dict:
    methods  = all_results[0].keys()
    averaged = {}
    for method in methods:
        vals = [r[method] for r in all_results if method in r]
        averaged[method] = {
            k: float(np.mean([v[k] for v in vals if k in v]))
            for k in SCALAR_KEYS if any(k in v for v in vals)
        }
        averaged[method]["utilization_snapshots"] = vals[-1].get("utilization_snapshots", [])
        averaged[method]["action_counts"] = _merge_action_counts(vals)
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
            by_period[p][method]["action_counts"] = _merge_action_counts(vals)
    return by_period


# ── Reporting ─────────────────────────────────────

def print_results_table(results: dict, title: str = "RESULTS"):
    print("\n" + "=" * 105)
    print(title)
    print("=" * 105)
    print(f"{'Method':<20} {'Wait(h)':>8} {'P95Wait':>8} {'Slowdown':>9} "
          f"{'CoreW%':>8} {'MemW%':>7} {'Fairness':>9} "
          f"{'Std%':>6} {'Lrg%':>6} {'Hug%':>6} {'GPU%':>6}  {'avgInf':>6} {'Jobs':>7}")
    print("-" * 105)
    for method, m in results.items():
        print(f"{method:<20} "
              f"{m.get('avg_wait_time_h',    0):>8.2f} "
              f"{m.get('p95_wait_time_h',    0):>8.2f} "
              f"{m.get('avg_slowdown',       0):>9.2f} "
              f"{m.get('avg_core_waste_pct', 0):>8.1f} "
              f"{m.get('avg_mem_waste_pct',  0):>7.1f} "
              f"{m.get('jain_fairness_index',0):>9.3f} "
              f"{m.get('util_standard',      0)*100:>6.1f} "
              f"{m.get('util_large',         0)*100:>6.1f} "
              f"{m.get('util_huge',          0)*100:>6.1f} "
              f"{m.get('util_gpu',           0)*100:>6.1f} "
              f"{m.get('avg_inference_time_ms', 0):>6.1f} "
              f"{int(m.get('jobs_completed', 0)):>7}")


def print_vs_fcfs(averaged: dict, method_name: str):
    """Generalized from print_ppo_vs_fcfs - works for PPO or DQN against FCFS+FirstFit."""
    if method_name not in averaged:
        return
    print("\n" + "=" * 105)
    print(f"{method_name} vs FCFS+FirstFit  (averaged across all windows)")
    print("=" * 105)
    m    = averaged[method_name]
    base = averaged.get("FCFS+FirstFit", {})
    for metric, label, higher_better in [
        ("avg_wait_time_h",     "Wait time     ", False),
        ("p95_wait_time_h",     "P95 wait time ", False),
        ("avg_slowdown",        "Slowdown      ", False),
        ("avg_core_waste_pct",  "Core waste    ", False),
        ("avg_mem_waste_pct",   "Memory waste  ", False),
        ("jain_fairness_index", "Fairness      ", True),
    ]:
        bv, pv = base.get(metric, 0), m.get(metric, 0)
        if bv > 0:
            imp  = (bv - pv) / bv * 100
            if higher_better:
                imp = -imp
            sign = "↓ better" if imp > 0 else "↑ worse"
            print(f"  {label}: {imp:+.1f}%  ({bv:.3f} → {pv:.3f})  {sign}")


def print_ppo_vs_dqn(averaged: dict):
    if "PPO" not in averaged or "DQN" not in averaged:
        return
    print("\n" + "=" * 105)
    print("PPO vs DQN  (direct comparison, averaged across all windows)")
    print("=" * 105)
    ppo, dqn = averaged["PPO"], averaged["DQN"]
    for metric, label, higher_better in [
        ("avg_wait_time_h",     "Wait time     ", False),
        ("p95_wait_time_h",     "P95 wait time ", False),
        ("avg_slowdown",        "Slowdown      ", False),
        ("avg_core_waste_pct",  "Core waste    ", False),
        ("avg_mem_waste_pct",   "Memory waste  ", False),
        ("jain_fairness_index", "Fairness      ", True),
        ("invalid_action_rate", "Invalid rate  ", False),
    ]:
        pv, dv = ppo.get(metric, 0), dqn.get(metric, 0)
        winner = "PPO" if (pv < dv) != higher_better else "DQN"
        print(f"  {label}: PPO={pv:.3f}  DQN={dv:.3f}   -> {winner} better")


def print_distribution(all_results: list, methods: list,
                        metric: str = "avg_wait_time_h", label: str = "Wait time (h)"):
    print(f"\n{'-' * 76}")
    print(f"DISTRIBUTION ACROSS ALL WINDOWS  [{label}]  (mean ± std  |  min → max)")
    print(f"{'-' * 76}")
    for method in methods:
        vals = [wr[method][metric] for wr in all_results
                if method in wr and metric in wr[method]]
        if not vals:
            continue
        print(f"  {method:<20}  {np.mean(vals):6.2f} ± {np.std(vals):5.2f}  "
              f"|  {min(vals):6.2f} → {max(vals):6.2f}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    print("\n" + "=" * 76)
    print("EAGLE SETTRANSFORMER - STRATIFIED EVALUATION")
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
    print(f"DQN comparison      : {'enabled' if args.dqn else 'disabled (use --dqn to enable)'}")
    print(f"Warmup utilization  : {args.warmup:.0%}" if args.warmup > 0
          else "Warmup utilization  : disabled")
    print(f"\nEvaluation windows:")
    for s, lbl, pid in zip(starts, win_labels, period_ids):
        print(f"  [{lbl}] Period {pid}  jobs [{s:,} → {s + args.episode_jobs:,}]")

    t_start_total = time.time()

    ray.init(ignore_reinit_error=True, num_cpus=1, include_dashboard=False)
    print("\nLoading test dataset...")
    data_ref, _ = load_dataset(test_path)

    # PPO - the base model, loaded unless --baselines-only
    ppo_action_fn = None
    if not args.baselines_only:
        try:
            cp_path    = Path(args.checkpoint) if args.checkpoint else CHECKPOINT_DIR
            checkpoint = find_best_checkpoint(cp_path, "PPO_eagle-scheduler_*", "PPO")
            print("\nLoading PPO policy (once, reused across all windows)...")
            ppo_action_fn = load_ppo_policy(checkpoint)
        except Exception as e:
            print(f"WARNING: Could not load PPO - {e}\n")

    # DQN - opt-in via --dqn, evaluated in the same windows as PPO
    dqn_action_fn = None
    if args.dqn and not args.baselines_only:
        try:
            cp_path    = Path(args.dqn_checkpoint) if args.dqn_checkpoint else CHECKPOINT_DIR
            checkpoint = find_best_checkpoint(cp_path, "DQN_eagle-scheduler_*", "DQN")
            print("\nLoading DQN policy (once, reused across all windows)...")
            dqn_action_fn = load_dqn_policy(checkpoint)
        except Exception as e:
            print(f"WARNING: Could not load DQN - {e}\n")

    # ── Run all windows ───────────────────────────────────────────────────────
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    all_window_results = []
    methods_seen       = []
    timestamp          = datetime.now().strftime("%Y%m%d_%H%M%S")
    dir_plot = RESULTS_DIR / f"plots14_{timestamp}"
    dir_plot.mkdir(parents=True, exist_ok=True)

    for w_idx, (start, label, period) in enumerate(zip(starts, win_labels, period_ids)):
        t_win = time.time()

        print(f"\n{'-' * 76}")
        print(f"WINDOW {w_idx+1}/{n_windows} [{label}]  Period {period}  "
              f"jobs [{start:,} → {start + args.episode_jobs:,}]")
        print(f"{'-' * 76}")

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
        next_idx = 1

        # PPO always first (base), DQN second if enabled
        for method_name, action_fn in [("PPO", ppo_action_fn), ("DQN", dqn_action_fn)]:
            if action_fn is None:
                continue
            _reset_seeds()
            t0          = time.time()
            env         = EagleHPCEnvWithMetrics(dict(env_config))
            render_path = dir_plot / f"render_{label}_{method_name}.txt"
            m           = run_policy_on_window(action_fn, env, render_path=render_path)
            window_results[method_name] = m
            if method_name not in methods_seen:
                methods_seen.append(method_name)
            print(f"  [{next_idx}] {method_name:<12}✓  "
                  f"wait={m['avg_wait_time_h']:.2f}h  "
                  f"p95={m['p95_wait_time_h']:.2f}h  "
                  f"fairness={m['jain_fairness_index']:.3f}  "
                  f"jobs={m['jobs_completed']}  "
                  f"invalids={m['invalid_action_count']}  "
                  f"({time.time()-t0:.0f}s)")
            print(f"    Render → {render_path}")
            next_idx += 1

        # Baselines
        for name, fn in baselines.items():
            _reset_seeds()
            t0  = time.time()
            env = EagleHPCEnvWithMetrics(dict(env_config))
            m   = fn(env)
            window_results[name] = m
            if name not in methods_seen:
                methods_seen.append(name)
            print(f"  [{next_idx}] {name:<15} ✓  "
                  f"wait={m['avg_wait_time_h']:.2f}h  "
                  f"p95={m['p95_wait_time_h']:.2f}h  "
                  f"fairness={m['jain_fairness_index']:.3f}  "
                  f"jobs={m['jobs_completed']}  "
                  f"({time.time()-t0:.0f}s)")
            next_idx += 1

        all_window_results.append(window_results)
        elapsed   = time.time() - t_start_total
        remaining = elapsed / (w_idx + 1) * (n_windows - w_idx - 1)
        print(f"  Window done in {time.time()-t_win:.0f}s  |  "
              f"Elapsed: {elapsed/60:.1f}min  |  ETA: {remaining/60:.1f}min")

    ray.shutdown()

    # ── Aggregate ─────────────────────────────────────────────────────────────
    averaged  = aggregate_windows(all_window_results)
    by_period = aggregate_by_period(all_window_results, period_ids, args.n_periods)

    # ── Report ─────────────────────────────────────
    print_results_table(averaged, title=f"AVERAGED RESULTS ({n_windows} windows × "
                                         f"{args.episode_jobs:,} jobs)")
    print_vs_fcfs(averaged, "PPO")
    print_vs_fcfs(averaged, "DQN")
    print_ppo_vs_dqn(averaged)
    print_distribution(all_window_results, methods_seen,
                       metric="avg_wait_time_h", label="Wait time (h)")
    print_distribution(all_window_results, methods_seen,
                       metric="p95_wait_time_h", label="P95 wait time (h)")
    print_distribution(all_window_results, methods_seen,
                       metric="avg_slowdown",    label="Slowdown")

    # Per-period breakdown
    print(f"\n{'-' * 76}")
    print("PER-PERIOD BREAKDOWN  [avg_wait_time_h]")
    print(f"{'-' * 76}")
    for p in sorted(by_period.keys()):
        print(f"  Period {p}:")
        for method in methods_seen:
            if method in by_period[p]:
                wt  = by_period[p][method].get("avg_wait_time_h", 0)
                p95 = by_period[p][method].get("p95_wait_time_h", 0)
                sl  = by_period[p][method].get("avg_slowdown", 0)
                print(f"    {method:<20}  wait={wt:.2f}h  p95={p95:.2f}h  "
                      f"slowdown={sl:.2f}")

    # Per-window table 
    print(f"\n{'-' * 76}")
    print("PER-WINDOW DETAIL  [wait_h]")
    print(f"{'-' * 76}")
    header = f"{'Method':<20}" + "".join(f"  {lbl:>6}" for lbl in win_labels)
    print(header)
    for method in methods_seen:
        row = f"{method:<20}"
        for wr in all_window_results:
            if method in wr:
                row += f"  {wr[method]['avg_wait_time_h']:>5.1f}h"
        print(row)

    # ── Save  ───────────────────────────
    per_window_path = dir_plot / f"eval14_per_window_{timestamp}.json"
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

    avg_path = dir_plot / f"eval14_averaged_{timestamp}.json"
    with open(avg_path, "w") as f:
        json.dump({
            method: {k: v for k, v in m.items() if k in SCALAR_KEYS}
            for method, m in averaged.items()
        }, f, indent=2)

    period_path = dir_plot / f"eval14_by_period_{timestamp}.json"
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

    # ── Plots ─────────────────────────────────────────────
    print(f"\n{'-' * 76}")
    print("Generating plots...")
    try:
        from src.evaluation.eagle_visualizations import plot_comparison, _plot_per_window_wait
        plot_comparison(averaged, dir_plot)
        _plot_per_window_wait(averaged, all_window_results, starts, dir_plot)
        print(f"  Plots       : {dir_plot}")
    except Exception as e:
        print(f"  Plots skipped: {e}")

    total_time = time.time() - t_start_total
    print(f"\n  Total time  : {total_time/60:.1f} min")
    print("\n" + "=" * 76)
    print("STRATIFIED EVALUATION COMPLETE")
    print("=" * 76)


if __name__ == "__main__":
    main()