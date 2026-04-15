"""
14_eagle_evaluation_transformer.py
======================
Evaluate trained PPO agent (SetTransformerScheduler) vs baselines.

Runs all methods on N fixed windows of the test set.
Ray and the policy are loaded ONCE and reused across all windows.

Usage:
    python scripts/14_eagle_evaluation_transformer.py
    python scripts/14_eagle_evaluation_transformer.py --episode-jobs 5000 --n-windows 3
    python scripts/14_eagle_evaluation_transformer.py --eval-starts "0,100000,500000"
    python scripts/14_eagle_evaluation_transformer.py --baselines-only
"""

import sys
import json
import argparse
import contextlib
from pathlib import Path
from datetime import datetime
from xml.parsers.expat import model

import ray
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.envs.eagle_env import EagleHPCEnv
from src.envs.eagle_metrics import EagleHPCEnvWithMetrics
from src.evaluation.eagle_baselines import (
    evaluate_fcfs_firstfit,
    evaluate_memory_fit_best,
    evaluate_backfill_only,
    evaluate_random,
)
from src.models.set_transformer import SetTransformerScheduler

PROJECT_ROOT   = Path(__file__).parent.parent
SPLIT_INFO     = PROJECT_ROOT / "data" / "processed" / "split_infoEagle.json"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_DIR    = PROJECT_ROOT / "results" / "eagle" / "evaluation"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--episode-jobs",   type=int,   default=10_000)
    p.add_argument("--n-windows",      type=int,   default=3)
    p.add_argument("--eval-starts",    type=str,   default=None,
                   help="Comma-separated start indices, e.g. '0,100000,500000'")
    p.add_argument("--checkpoint",     type=str,   default=None)
    p.add_argument("--baselines-only", action="store_true")
    p.add_argument("--warmup",         type=float, default=0.0,
                   help="Pre-fill cluster to this utilization before each window.")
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
    """Load and preprocess the test dataset into the Ray object store."""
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

    data_ref = ray.put({"data": data_array, "col_index": col_index})
    print(f"  Dataset in object store: {data_array.nbytes/1e6:.0f} MB ({len(data_array):,} jobs)")
    return data_ref, len(data_array)


def load_set_transformer_policy(checkpoint_path: Path):
    import pickle
    from gymnasium import spaces

    policy_pkl = checkpoint_path / "policies" / "default_policy" / "policy_state.pkl"
    print(f"  Loading: {policy_pkl.relative_to(checkpoint_path.parent.parent.parent)}")

    with open(policy_pkl, "rb") as f:
        state = pickle.load(f)

    # ── DEBUG: real structure ──────────────────────────────
    print("\n[DEBUG] Top-level keys:", list(state.keys()))

    # RLlib structure handling 
    if "weights" in state:
        weights = state["weights"]
    elif "model" in state:
        weights = state["model"]
    else:
        weights = state  # fallback 

    print("[DEBUG] Sample checkpoint keys:", list(weights.keys())[:10])

    # ── Model init ────────────────────────────────────────
    obs_space = spaces.Dict({
        "obs":         spaces.Box(low=0.0, high=1.0, shape=(369,), dtype=np.float32),
        "action_mask": spaces.Box(low=0.0, high=1.0, shape=(4,),   dtype=np.float32),
    })

    model = SetTransformerScheduler(
        obs_space    = obs_space,
        action_space = spaces.Discrete(4),
        num_outputs  = 4,
        model_config = {},
        name         = "set_transformer",
    )

    model_keys = set(model.state_dict().keys())
    print("[DEBUG] Model keys:", list(model_keys)[:10])

    # ── Weight mapping ────────────────────
    filtered_w = {}

    for k, v in weights.items():
        clean_k = k

        # Remove prefix RLlib
        for prefix in ["_model.", "model.", "module.", "default_policy."]:
            if clean_k.startswith(prefix):
                clean_k = clean_k[len(prefix):]

        # Caso nested (ex: algo.algo.weight)
        if clean_k not in model_keys and "." in clean_k:
            suffix = clean_k.split(".", 1)[1]
            if suffix in model_keys:
                clean_k = suffix

        if clean_k in model_keys:
            filtered_w[clean_k] = torch.FloatTensor(v)

    # ── Debug final ───────────────────────────────────────
    missing = model_keys - set(filtered_w.keys())

    print(f"\n[DEBUG] Matched keys: {len(filtered_w)}")
    print("[DEBUG] Sample matched:", list(filtered_w.keys())[:5])

    if missing:
        print(f"  ⚠ Missing keys (random init): {missing}")

    # ── Load weights ──────────────────────────────────────
    model.load_state_dict(filtered_w, strict=False)
    model.eval()

    print(f"  ✓ SetTransformerScheduler loaded "
          f"({len(filtered_w)}/{len(model_keys)} weight tensors)\n")

    # ── Action fn ─────────────────────────────────────────
    def action_fn(obs_dict: dict) -> int:
        """
        obs_dict has keys:
          "obs"         → np.ndarray shape (369,)
          "action_mask" → np.ndarray shape (4,)

        Wraps them into the format SetTransformerScheduler.forward() expects.
        Action mask is applied inside forward() via log-mask.
        """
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


def run_ppo_on_window(action_fn, env, render_path=None) -> dict:
    """Run the PPO/SetTransformer policy for one evaluation window."""
    obs, _ = env.reset()
    done   = False
    steps  = 0

    render_file = open(render_path, "w", encoding="utf-8") if render_path else None

    try:
        while not done:
            action = action_fn(obs)
            obs, _, done, _, _ = env.step(action)
            steps += 1
            if steps % 50 == 0 or done:
                if render_file:
                    with contextlib.redirect_stdout(render_file):
                        env.render(last_action=action)
                else:
                    env.render(last_action=action)
    finally:
        if render_file:
            render_file.close()

    m = env.get_metrics()
    m["steps"] = steps
    return m


def print_results(results: dict):
    print("\n" + "=" * 90)
    print("RESULTS")
    print("=" * 90)
    print(f"{'Method':<20} {'Wait(h)':>8} {'P95Wait':>8} {'Slowdown':>9} "
          f"{'CoreW%':>8} {'MemW%':>7} {'Fairness':>9} {'Invalids':>9} {'Jobs':>7}")
    print("-" * 90)
    for method, m in results.items():
        print(f"{method:<20} "
              f"{m.get('avg_wait_time_h', 0):>8.2f} "
              f"{m.get('p95_wait_time_h', 0):>8.2f} "
              f"{m.get('avg_slowdown', 0):>9.2f} "
              f"{m.get('avg_core_waste_pct', 0):>8.1f} "
              f"{m.get('avg_mem_waste_pct', 0):>7.1f} "
              f"{m.get('jain_fairness_index', 0):>9.3f} "
              f"{int(m.get('invalid_action_count', 0)):>9d} "
              f"{int(m.get('jobs_completed', 0)):>7}")

    if "PPO" in results:
        print("\n" + "=" * 90)
        print("PPO vs FCFS+FirstFit")
        print("=" * 90)
        ppo  = results["PPO"]
        base = results.get("FCFS+FirstFit", {})
        for metric, label in [
            ("avg_wait_time_h",     "Wait time     "),
            ("p95_wait_time_h",     "P95 wait time "),
            ("avg_slowdown",        "Slowdown      "),
            ("avg_core_waste_pct",  "Core waste    "),
            ("avg_mem_waste_pct",   "Memory waste  "),
            ("jain_fairness_index", "Fairness (↑)  "),
        ]:
            bv, pv = base.get(metric, 0), ppo.get(metric, 0)
            if bv > 0:
                higher_better = metric == "jain_fairness_index"
                imp  = (bv - pv) / bv * 100
                if higher_better:
                    imp = -imp
                sign = "↓ better" if imp > 0 else "↑ worse"
                print(f"  {label}: {imp:+.1f}%  ({bv:.3f} → {pv:.3f})  {sign}")


def average_across_windows(all_results: list) -> dict:
    scalar_keys = [
        "jobs_completed", "jobs_started",
        "avg_wait_time_h", "avg_turnaround_h", "avg_slowdown",
        "avg_core_waste_pct", "avg_mem_waste_pct", "avg_gpu_waste_pct",
        "util_standard", "util_large", "util_huge", "util_gpu",
        "invalid_action_count", "invalid_action_rate",
        "throughput_jobs_per_hour", "wait_time_std_h",
        "p95_wait_time_h", "jain_fairness_index",
    ]
    methods  = all_results[0].keys()
    averaged = {}
    for method in methods:
        vals = [r[method] for r in all_results if method in r]
        averaged[method] = {k: float(np.mean([v[k] for v in vals if k in v]))
                            for k in scalar_keys}
        averaged[method]["utilization_snapshots"] = vals[-1].get("utilization_snapshots", [])
    return averaged


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    print("\n" + "=" * 76)
    print("EAGLE EVALUATION — SetTransformer")
    print("=" * 76 + "\n")

    info      = load_split_info()
    test_path = info["test_parquet"]
    n_test    = info["n_test"]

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

    ray.init(ignore_reinit_error=True, num_cpus=1, include_dashboard=False)
    print("\nLoading test dataset...")
    data_ref, _ = load_dataset(test_path)

    # ── Load policy ───────────────────────────────────────────────────────────
    action_fn = None
    if not args.baselines_only:
        try:
            cp_path    = Path(args.checkpoint) if args.checkpoint else CHECKPOINT_DIR
            checkpoint = find_best_checkpoint(cp_path)
            print("\nLoading SetTransformer policy (once, reused across all windows)...")
            action_fn = load_set_transformer_policy(checkpoint)
        except Exception as e:
            print(f"WARNING: Could not load PPO — {e}\nRunning baselines only.\n")

    # ── Baselines registry ────────────────────────────────────────────────────
    baselines = {
        "FCFS+FirstFit": evaluate_fcfs_firstfit,
        "MemoryFitBest": evaluate_memory_fit_best,
        "WorstFit":      evaluate_backfill_only,
        "Random":        evaluate_random,
    }

    # ── Run all windows ───────────────────────────────────────────────────────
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

        # PPO (SetTransformer)
        if action_fn is not None:
            print("  [1] PPO (SetTransformer)...")
            env         = EagleHPCEnvWithMetrics(dict(env_config))
            render_path = RESULTS_DIR / f"render_ppo_win{w_idx+1}.txt"
            m           = run_ppo_on_window(action_fn, env, render_path=render_path)
            window_results["PPO"] = m
            print(f"    ✓ {m['jobs_completed']} jobs · "
                  f"wait={m['avg_wait_time_h']:.2f}h · "
                  f"p95={m['p95_wait_time_h']:.2f}h · "
                  f"fairness={m['jain_fairness_index']:.3f} · "
                  f"invalids={m['invalid_action_count']}  ({m['steps']} steps)")
            print(f"    Render → {render_path}")

        # Baselines
        start_n = 2 if action_fn else 1
        for i, (name, fn) in enumerate(baselines.items(), start_n):
            print(f"  [{i}] {name}...")
            env = EagleHPCEnvWithMetrics(dict(env_config))
            m   = fn(env)
            window_results[name] = m
            print(f"    ✓ {m['jobs_completed']} jobs · "
                  f"wait={m['avg_wait_time_h']:.2f}h · "
                  f"p95={m['p95_wait_time_h']:.2f}h · "
                  f"fairness={m['jain_fairness_index']:.3f}")

        all_window_results.append(window_results)

    ray.shutdown()

    # ── Average and report ────────────────────────────────────────────────────
    print(f"\n{'─' * 76}")
    print(f"AVERAGED RESULTS ({len(starts)} windows × {args.episode_jobs:,} jobs)")
    print(f"{'─' * 76}")
    averaged = average_across_windows(all_window_results)
    print_results(averaged)

    # Per-window breakdown
    print(f"\n{'─' * 76}")
    print("PER-WINDOW BREAKDOWN  (wait_h)")
    print(f"{'─' * 76}")
    methods_to_show = list(all_window_results[0].keys())
    header = f"{'Method':<20}" + "".join(f"  Win{i+1:>2}" for i in range(len(starts)))
    print(header)
    for method in methods_to_show:
        row = f"{method:<20}"
        for wr in all_window_results:
            if method in wr:
                row += f"  {wr[method]['avg_wait_time_h']:>4.1f}h"
        print(row)

    # ── Save results ──────────────────────────────────────────────────────────
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp   = datetime.now().strftime("%Y%m%d_%H%M%S")
    scalar_keys = [
        "jobs_completed", "jobs_started",
        "avg_wait_time_h", "avg_turnaround_h", "avg_slowdown",
        "avg_core_waste_pct", "avg_mem_waste_pct", "avg_gpu_waste_pct",
        "util_standard", "util_large", "util_huge", "util_gpu",
        "invalid_action_count", "invalid_action_rate",
        "throughput_jobs_per_hour", "wait_time_std_h",
        "p95_wait_time_h", "jain_fairness_index",
    ]

    per_window_path = RESULTS_DIR / f"eval_per_window_{timestamp}.json"
    with open(per_window_path, "w") as f:
        json.dump([{
            "window":    i + 1,
            "start_idx": s,
            "end_idx":   s + args.episode_jobs,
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
        plots_dir = RESULTS_DIR / f"plots_{timestamp}"
        plots_dir.mkdir(parents=True, exist_ok=True)

        plot_comparison(averaged, plots_dir)
        print(f"\n  Plots → {plots_dir}")

        print("  Utilization timeseries:")
        for w_idx, (start, wr) in enumerate(zip(starts, all_window_results)):
            win_label = f"win{w_idx+1}_jobs{start//1000}k"
            win_dir   = plots_dir / win_label
            win_dir.mkdir(parents=True, exist_ok=True)
            for method, m in wr.items():
                snaps = m.get("utilization_snapshots", [])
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