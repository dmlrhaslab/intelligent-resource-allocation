"""
21_kestrel_evaluation.py
========================
Evaluate trained PPO agent vs baselines on the Kestrel test set.

Runs all methods on N fixed windows of the test set.
Ray and the policy are loaded ONCE and reused across all windows.

Usage:
    python scripts/kestrel/21_kestrel_evaluation.py
    python scripts/kestrel/21_kestrel_evaluation.py --episode-jobs 5000 --n-windows 3
    python scripts/kestrel/21_kestrel_evaluation.py --eval-starts "0,100000,500000"
    python scripts/kestrel/21_kestrel_evaluation.py --baselines-only

Baselines:
    FCFS+FirstFit  - SLURM default (primary baseline)
    MemoryFitBest  - memory-aware heuristic (informed upper bound)
    WorstFit       - worst-fit (lower bound)
    Random         - random valid action (absolute lower bound)

"""

import sys
import json
import argparse
import contextlib
from pathlib import Path
from datetime import datetime

import ray
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.envs.kestrel_env import KestrelHPCEnv
#from src.models.set_transformer import SetTransformerScheduler

PROJECT_ROOT   = Path(__file__).parent.parent.parent
SPLIT_INFO     = PROJECT_ROOT / "data" / "Kestrel" / "processed" / "split_infoKestrel.json"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_DIR    = PROJECT_ROOT / "results" / "kestrel" / "evaluation"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--episode-jobs",   type=int,   default=5_000)
    p.add_argument("--n-windows",      type=int,   default=3)
    p.add_argument("--eval-starts",    type=str,   default=None,
                   help="Comma-separated start indices, e.g. '0,100000,500000'")
    p.add_argument("--checkpoint",     type=str,   default=None)
    p.add_argument("--baselines-only", action="store_true")
    return p.parse_args()


def load_split_info():
    with open(SPLIT_INFO) as f:
        return json.load(f)

#PPO_kestrel-scheduler_c8cb7_00000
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
        "gpus_req", "mem_req", "qos_enc", "run_time",
    ]
    df = pd.read_parquet(parquet_path, columns=NEEDED_COLS)
    df = df.sort_values("submit_time").reset_index(drop=True)

    # qos_enc already encoded in preprocessing — no re-encoding needed
    t0 = df["submit_time"].min()
    df["submit_sec"] = (df["submit_time"] - t0).dt.total_seconds().astype("float32")

    df = df.drop(columns=["submit_time"])
    for col in ["wallclock_req", "nodes_req", "processors_req",
                "gpus_req", "mem_req", "run_time", "qos_enc"]:
        df[col] = df[col].astype("float32")

    col_index  = {c: i for i, c in enumerate(df.columns)}
    data_array = df.to_numpy(dtype="float32")

    data_ref = ray.put({"data": data_array, "col_index": col_index})
    print(f"  Dataset in object store: {data_array.nbytes/1e6:.0f} MB ({len(data_array):,} jobs)")
    return data_ref, len(data_array)


def load_policy_once(checkpoint_path: Path):
    """Load policy ONCE — reused across all windows."""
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
        new_sd[f"hidden.{i*2}.bias"]   = torch.FloatTensor(weights[k.replace(".weight", ".bias")])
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


def run_ppo_on_window(action_fn, env, render_path=None) -> dict:
    """Run the PPO policy for one evaluation window."""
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


# ── Baselines ─────────────────────────────────────────────────────────────────

def evaluate_fcfs_firstfit(env) -> dict:
    """
    FCFS + FirstFit: always pick the first eligible pool in order
    (standard → bigmem → gpu). Mirrors SLURM default behaviour.
    """
    from src.envs.kestrel_env import POOL_NAMES, N_ACTIONS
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
    MemoryFitBest: pick the smallest eligible pool that fits memory.
    Minimises memory waste — informed upper bound heuristic.
    """
    from src.envs.kestrel_env import POOL_NAMES, POOL_SPECS, N_ACTIONS
    obs, _ = env.reset()
    done   = False
    while not done:
        mask = obs["action_mask"]
        job  = env._job_to_schedule
        if job is not None:
            mem_gb = job["mem_req_mb"] / 1024.0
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
    Lower bound — maximises waste.
    """
    from src.envs.kestrel_env import POOL_NAMES, N_ACTIONS
    obs, _ = env.reset()
    done   = False
    while not done:
        mask   = obs["action_mask"]
        # Reverse order: gpu → bigmem → standard
        action = next((i for i in reversed(range(N_ACTIONS)) if mask[i] > 0), 0)
        obs, _, done, _, _ = env.step(action)
    m = env.get_metrics()
    m["invalid_action_count"] = 0
    m["invalid_action_rate"]  = 0.0
    return m


def evaluate_random(env) -> dict:
    """
    Random: random valid action. Absolute lower bound.
    """
    from src.envs.kestrel_env import N_ACTIONS
    rng    = np.random.default_rng(42)
    obs, _ = env.reset()
    done   = False
    invalids = 0
    steps    = 0
    while not done:
        mask    = obs["action_mask"]
        valid   = [i for i in range(N_ACTIONS) if mask[i] > 0]
        action  = int(rng.choice(valid)) if valid else 0
        obs, _, done, _, _ = env.step(action)
        steps += 1
    m = env.get_metrics()
    m["invalid_action_count"] = invalids
    m["invalid_action_rate"]  = invalids / max(steps, 1)
    return m


# ── Metrics & reporting ───────────────────────────────────────────────────────

def enrich_metrics(m: dict, env: KestrelHPCEnv) -> dict:
    """Add Kestrel-specific metrics not in get_metrics()."""
    from src.envs.kestrel_env import POOL_SPECS

    n = max(m.get("jobs_completed", 1), 1)

    # Per-pool utilization
    from src.envs.kestrel_env import POOL_SPECS
    for pool, spec in POOL_SPECS.items():
        used = spec["nodes"] - env.pool_free_nodes.get(pool, spec["nodes"])
        m[f"util_{pool}"] = used / spec["nodes"]

    # Derived
    m.setdefault("wait_time_std_h",        0.0)
    m.setdefault("p95_wait_time_h",        0.0)
    m.setdefault("jain_fairness_index",    1.0)
    m.setdefault("throughput_jobs_per_hour", 0.0)
    m.setdefault("invalid_action_count",   0)
    m.setdefault("invalid_action_rate",    0.0)
    m.setdefault("utilization_snapshots",  [])
    return m


def print_results(results: dict):
    print("\n" + "=" * 100)
    print("RESULTS")
    print("=" * 100)
    print(f"{'Method':<20} {'Wait(h)':>8} {'Slowdown':>9} "
          f"{'CoreW%':>8} {'MemW%':>7} {'GPUW%':>7} "
          f"{'Std%':>7} {'Big%':>7} {'G384%':>7} {'G768%':>7} {'G1536%':>8} {'Jobs':>7}")
    print("-" * 100)
    for method, m in results.items():
        print(f"{method:<20} "
              f"{m.get('avg_wait_time_h',    0):>8.2f} "
              f"{m.get('avg_slowdown',       0):>9.2f} "
              f"{m.get('avg_core_waste_pct', 0):>8.1f} "
              f"{m.get('avg_mem_waste_pct',  0):>7.1f} "
              f"{m.get('avg_gpu_waste_pct',  0):>7.1f} "
              f"{m.get('util_standard',      0)*100:>7.1f} "
              f"{m.get('util_bigmem',        0)*100:>7.1f} "
              f"{m.get('util_gpu_384',       0)*100:>7.1f} "
              f"{m.get('util_gpu_768',       0)*100:>7.1f} "
              f"{m.get('util_gpu_1536',      0)*100:>8.1f} "
              f"{int(m.get('jobs_completed', 0)):>7}")

    if "PPO" in results:
        print("\n" + "=" * 100)
        print("PPO vs FCFS+FirstFit")
        print("=" * 100)
        ppo  = results["PPO"]
        base = results.get("FCFS+FirstFit", {})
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
        "util_standard", "util_bigmem", "util_gpu_384", "util_gpu_768", "util_gpu_1536",
        "invalid_action_count", "invalid_action_rate",
        "throughput_jobs_per_hour", "wait_time_std_h",
        "p95_wait_time_h", "jain_fairness_index",
    ]
    methods  = all_results[0].keys()
    averaged = {}
    for method in methods:
        vals = [r[method] for r in all_results if method in r]
        averaged[method] = {k: float(np.mean([v[k] for v in vals if k in v]))
                            for k in scalar_keys if any(k in v for v in vals)}
        averaged[method]["utilization_snapshots"] = vals[-1].get("utilization_snapshots", [])
    return averaged


# ── Obs-dim padding wrapper ───────────────────────────────────────────────────

class ObsPadWrapper:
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

    def render(self, **kwargs):
        return self.env.render(**kwargs)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    print("\n" + "=" * 76)
    print("KESTREL EVALUATION")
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
        probe_config = {
            "data_ref":         data_ref,
            "max_jobs_episode": 10,
            "backfill_enabled": True,
            "eval_start_idx":   0,
            "window_size":      32,
        }
        probe_env   = KestrelHPCEnv(probe_config)
        obs_dict, _ = probe_env.reset()
        actual_dim  = len(obs_dict["obs"]) + len(obs_dict["action_mask"])
        probe_env   = None

        print(f"  Checkpoint obs_dim  = {ckpt_obs_dim}")
        print(f"  Environment obs_dim = {actual_dim}")

        if ckpt_obs_dim == actual_dim:
            print("  ✓ obs_dim matched perfectly!\n")
        else:
            diff = ckpt_obs_dim - actual_dim
            print(f"  ⚠ Mismatch: checkpoint expects {ckpt_obs_dim}, "
                  f"env produces {actual_dim} (diff={diff:+d})")
            if diff > 0:
                print(f"    → Padding env obs with {diff} zeros for compatibility\n")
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

    for w_idx, start in enumerate(starts):
        print(f"\n{'─' * 76}")
        print(f"WINDOW {w_idx+1}/{len(starts)}  -  jobs [{start:,} → {start+args.episode_jobs:,}]")
        print(f"{'─' * 76}")

        env_config = {
            "data_ref":         data_ref,
            "window_size":      32,
            "max_jobs_episode": args.episode_jobs,
            "backfill_enabled": True,
            "eval_start_idx":   start,
        }
        window_results = {}

        # PPO
        if action_fn is not None:
            print("  [1] PPO...")
            env         = KestrelHPCEnv(dict(env_config))
            env         = ObsPadWrapper(env, ckpt_obs_dim) if needs_pad else env
            render_path = RESULTS_DIR / f"render_ppo_win{w_idx+1}.txt"
            RESULTS_DIR.mkdir(parents=True, exist_ok=True)
            m = run_ppo_on_window(action_fn, env, render_path=render_path)
            m = enrich_metrics(m, env.env if needs_pad else env)
            window_results["PPO"] = m
            print(f"    ✓ {m['jobs_completed']} jobs · "
                  f"wait={m['avg_wait_time_h']:.2f}h · "
                  f"slowdown={m['avg_slowdown']:.2f} · "
                  f"invalids={m['invalid_action_count']}  ({m['steps']} steps)")
            print(f"    Render → {render_path}")

        # Baselines
        start_n = 2 if action_fn else 1
        for i, (name, fn) in enumerate(baselines.items(), start_n):
            print(f"  [{i}] {name}...")
            env = KestrelHPCEnv(dict(env_config))
            m   = fn(env)
            m   = enrich_metrics(m, env)
            window_results[name] = m
            print(f"    ✓ {m['jobs_completed']} jobs · "
                  f"wait={m['avg_wait_time_h']:.2f}h · "
                  f"slowdown={m['avg_slowdown']:.2f}")

        all_window_results.append(window_results)

    ray.shutdown()

    # ── Average and report ────────────────────────────────────────────────────
    print(f"\n{'─' * 76}")
    print(f"AVERAGED RESULTS ({len(starts)} windows x {args.episode_jobs:,} jobs)")
    print(f"{'─' * 76}")
    averaged = average_across_windows(all_window_results)
    print_results(averaged)

    # Per-window breakdown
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
                row += f"  {wr[method]['avg_wait_time_h']:>4.1f}h"
        print(row)

    # ── Save results ──────────────────────────────────────────────────────────
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    scalar_keys = [
        "jobs_completed", "jobs_started",
        "avg_wait_time_h", "avg_turnaround_h", "avg_slowdown",
        "avg_core_waste_pct", "avg_mem_waste_pct", "avg_gpu_waste_pct",
        "util_standard", "util_bigmem", "util_gpu_384", "util_gpu_768", "util_gpu_1536"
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
        from src.evaluation.kestrel_visualizations import (
            plot_comparison,
            plot_utilization_timeseries,
        )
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