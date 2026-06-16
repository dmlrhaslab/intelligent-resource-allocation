"""
25_kestrel_evaluation_coalloc.py
==================================
Stratified evaluation of the PPO co-allocation agent vs baselines on the
Kestrel test set.

KestrelHPCEnvCoalloc environment (Discrete(11): 5 pools x {full, half} + defer).

Action space - Discrete(11):
  0  standard / full    1  standard / half
  2  bigmem   / full    3  bigmem   / half
  4  gpu_384  / full    5  gpu_384  / half
  6  gpu_768  / full    7  gpu_768  / half
  8  gpu_1536 / full    9  gpu_1536 / half
  10 defer

Usage:
    python scripts/kestrel/25_kestrel_evaluation_coalloc.py
    python scripts/kestrel/25_kestrel_evaluation_coalloc.py --episode-jobs 5000 --n-periods 3 --windows-per-period 3
    python scripts/kestrel/25_kestrel_evaluation_coalloc.py --baselines-only
    python scripts/kestrel/25_kestrel_evaluation_coalloc.py --checkpoint checkpoints/ppo_kestrel_coalloc_v1

Baselines:
    FCFS+FirstFit  - first eligible pool, always full slot (SLURM default)
    MemoryFitBest  - memory-aware heuristic, always full slot (informed upper bound)
    WorstFit       - most-capable eligible pool, full slot (lower bound)
    Random         - random valid action (absolute lower bound)
    GreedyCoalloc  - prefers half slot when mixed nodes exist, else first-fit full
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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.envs.kestrel_env_coalloc import (
    KestrelHPCEnvCoalloc, ACTION_TO_POOL_SLOT, POOL_SPECS, POOL_NAMES,
    N_ACTIONS, DEFER_ACTION, POOL_TO_FULL_ACTION, POOL_TO_HALF_ACTION,
)

PROJECT_ROOT   = Path(__file__).parent.parent.parent
SPLIT_INFO     = PROJECT_ROOT / "data" / "Kestrel" / "processed" / "split_infoKestrel.json"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_DIR    = PROJECT_ROOT / "results" / "kestrel" / "evaluation_coalloc"

# Pool display order (matches POOL_NAMES)
POOL_DISPLAY = {
    "standard": "Standard\n(2240n, 104c, 256GB)",
    "bigmem":   "Bigmem\n(64n, 104c, 1024GB)",
    "gpu_384":  "GPU-384\n(108n, 128c, 4xH100)",
    "gpu_768":  "GPU-768\n(24n, 128c, 4xH100)",
    "gpu_1536": "GPU-1536\n(24n, 128c, 4xH100)",
}

# ── Argument parsing ──────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Stratified evaluation of PPO co-allocation scheduler on Kestrel test set"
    )
    p.add_argument("--episode-jobs",       type=int,   default=20_000)
    p.add_argument("--n-periods",          type=int,   default=3)
    p.add_argument("--windows-per-period", type=int,   default=3)
    p.add_argument("--checkpoint",         type=str,   default=None)
    p.add_argument("--baselines-only",     action="store_true")
    return p.parse_args()


# ── Data loading ──────────────────────────────────────────────────────────────

def load_split_info() -> dict:
    with open(SPLIT_INFO) as f:
        return json.load(f)


def load_dataset(parquet_path: str):
    NEEDED_COLS = [
        "submit_time", "wallclock_req", "nodes_req", "processors_req",
        "gpus_req", "mem_req", "qos_enc", "run_time",
    ]
    df = pd.read_parquet(parquet_path, columns=NEEDED_COLS)
    df = df.sort_values("submit_time").reset_index(drop=True)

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


# ── Checkpoint loading ────────────────────────────────────────────────────────

def find_best_checkpoint(checkpoint_dir: Path) -> Path:
    search_dirs = [checkpoint_dir]
    ppo_dirs = []
    for d in search_dirs:
        ppo_dirs += sorted(
            [p for p in d.glob("**/PPO_*") if p.is_dir()],
            key=lambda p: p.stat().st_mtime,
        )
    # Also search for coalloc-specific run name
    ppo_dirs += sorted(
        [p for p in checkpoint_dir.glob("ppo_kestrel_coalloc_v*") if p.is_dir()],
        key=lambda p: p.stat().st_mtime,
    )
    if not ppo_dirs:
        raise FileNotFoundError(f"No PPO experiment found under {checkpoint_dir}")
    latest_exp  = ppo_dirs[-1]
    checkpoints = list(latest_exp.glob("checkpoint_*"))
    if not checkpoints:
        # Try looking one level deeper (tune storage layout)
        checkpoints = list(latest_exp.glob("*/checkpoint_*"))
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoints in {latest_exp}")
    best = max(checkpoints, key=lambda p: int(p.name.split("_")[-1]))
    print(f"  Experiment : {latest_exp.name}")
    print(f"  Checkpoint : {best.name}")
    return best


def load_policy_once(checkpoint_path: Path):
    """
    Load SetTransformer policy weights from a RLlib checkpoint.

    Returns (action_fn, obs_dim) where action_fn takes an obs_dict
    {"obs": np.ndarray, "action_mask": np.ndarray} and returns an int action.
    """
    import pickle
    import torch
    import torch.nn as nn

    sys.path.insert(0, str(PROJECT_ROOT))
    from src.models.set_transformer_kestrel2 import SetTransformerScheduler

    policy_pkl = checkpoint_path / "policies" / "default_policy" / "policy_state.pkl"
    print(f"  Loading: {policy_pkl.relative_to(PROJECT_ROOT)}")
    with open(policy_pkl, "rb") as f:
        state = pickle.load(f)

    weights = state["weights"]

    # obs_dim is fixed by the env's observation_space definition (417 for the
    # coalloc env: window_size*7 + run_window*8 + agg(8) + pool_release(5) +
    # backfill(1) + eligible_mask(11) + mem_fit(11) + defer(3) + cluster(26)).
    # No environment instance is needed to know this - building one without
    # a dataset (data_ref/parquet_path) would fail in __init__ anyway, since
    # the env requires a real dataset to load job rows.
    obs_dim_env = (
        32 * 7    # window_size * JOB_FEATS
        + 16 * 8  # RUN_WINDOW * RUN_FEATS
        + 8       # QUEUE_AGG_FEATS
        + 5       # POOL_RELEASE_FEATS (N_POOLS)
        + 1       # IS_BACKFILL_FEATS
        + N_ACTIONS  # ELIGIBLE_MASK_FEATS
        + N_ACTIONS  # MEM_FIT_FEATS
        + 3          # DEFER_FEATS
        + (5 * 4 + 6)  # CLUSTER_FEATS (N_POOLS*4 + 6)
    )

    # Build a minimal inference wrapper using the registered model.
    # We rebuild the SetTransformerScheduler forward pass via a thin wrapper
    # that loads state_dict keys from the RLlib checkpoint format.

    import gymnasium as gym
    from ray.rllib.models import ModelCatalog

    # Reconstruct the model by inspecting weight shapes
    class _InferenceModel(nn.Module):
        """
        Thin wrapper that replicates SetTransformerScheduler forward pass
        for inference-only use (no RLlib dependency at eval time).
        """
        def __init__(self, weights: dict, obs_dim_env: int, n_actions: int):
            super().__init__()
            embed_dim = weights["waiting_embed.0.weight"].shape[0]
            n_heads   = 4
            self.waiting_job_feats = 7
            self.running_job_feats = 8
            self.waiting_jobs      = 32
            self.running_jobs_n    = 16
            self.waiting_dim       = self.waiting_jobs * self.waiting_job_feats
            self.running_dim       = self.running_jobs_n * self.running_job_feats
            rest_dim               = obs_dim_env - self.waiting_dim - self.running_dim

            self.waiting_embed = nn.Sequential(nn.Linear(self.waiting_job_feats, embed_dim), nn.ReLU())
            self.running_embed = nn.Sequential(nn.Linear(self.running_job_feats, embed_dim), nn.ReLU())
            self.attn          = nn.MultiheadAttention(embed_dim, n_heads, batch_first=True)
            self.attn_norm     = nn.LayerNorm(embed_dim)

            mlp_input_dim = embed_dim * 6 + rest_dim
            self.mlp          = nn.Sequential(nn.Linear(mlp_input_dim, 256), nn.Tanh(),
                                              nn.Linear(256, 256), nn.Tanh())
            self.logits_layer = nn.Linear(256, n_actions)

            # Load weights
            sd = {}
            for k, v in weights.items():
                sd[k] = torch.FloatTensor(v)
            self.load_state_dict(sd, strict=False)

        def forward(self, obs: "torch.Tensor") -> "torch.Tensor":
            import torch as _t
            waiting = obs[:, :self.waiting_dim].reshape(-1, self.waiting_jobs, self.waiting_job_feats)
            running = obs[:, self.waiting_dim:self.waiting_dim + self.running_dim].reshape(
                -1, self.running_jobs_n, self.running_job_feats)
            rest    = obs[:, self.waiting_dim + self.running_dim:]

            job_current  = waiting[:, 0, :]
            waiting_rest = waiting[:, 1:, :]

            job_emb     = self.waiting_embed(job_current)
            waiting_emb = self.waiting_embed(waiting_rest)
            running_emb = self.running_embed(running)

            waiting_out, _ = self.attn(waiting_emb, waiting_emb, waiting_emb)
            waiting_ctx    = self.attn_norm(waiting_emb + waiting_out)
            running_out, _ = self.attn(running_emb, running_emb, running_emb)
            running_ctx    = self.attn_norm(running_emb + running_out)

            job_q            = job_emb.unsqueeze(1)
            waiting_cross, _ = self.attn(job_q, waiting_ctx, waiting_ctx)
            waiting_job_ctx  = waiting_cross.squeeze(1)
            running_cross, _ = self.attn(job_q, running_ctx, running_ctx)
            running_job_ctx  = running_cross.squeeze(1)

            waiting_mean = waiting_ctx.mean(dim=1)
            waiting_max  = waiting_ctx.max(dim=1).values
            running_mean = running_ctx.mean(dim=1)
            running_max  = running_ctx.max(dim=1).values

            combined    = _t.cat([waiting_job_ctx, running_job_ctx,
                                   waiting_mean, waiting_max,
                                   running_mean, running_max, rest], dim=1)
            features    = self.mlp(combined)
            return self.logits_layer(features)

    import torch as _t
    net = _InferenceModel(weights, obs_dim_env, N_ACTIONS)
    net.eval()
    print(f"  SetTransformer loaded - obs_dim={obs_dim_env}, n_actions={N_ACTIONS}")

    def action_fn(obs_dict: dict) -> int:
        obs  = obs_dict["obs"]
        mask = obs_dict.get("action_mask", None)
        with _t.no_grad():
            logits = net(_t.FloatTensor(obs).unsqueeze(0))[0]
            if mask is not None:
                inf_mask = _t.clamp(_t.log(_t.FloatTensor(mask)), min=-1e9)
                logits   = logits + inf_mask
        return int(logits.argmax().item())

    return action_fn, obs_dim_env


# ── Stratified windows ────────────────────────────────────────────────────────

def compute_stratified_starts(n_test, episode_jobs, n_periods, windows_per_period):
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


# ── PPO runner ────────────────────────────────────────────────────────────────

def run_ppo_on_window(action_fn, env) -> dict:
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
# Ported from Eagle coalloc baselines (document 5), adapted for 5-pool Kestrel
# action space (Discrete(11): 5 pools x full/half + defer).

POOL_PRIORITY_FIRSTFIT = ["standard", "bigmem", "gpu_384", "gpu_768", "gpu_1536"]
WORSTFIT_ORDER         = ["gpu_1536", "gpu_768", "gpu_384", "bigmem", "standard"]


def _empty_coalloc_metrics(steps: int) -> dict:
    return {
        "steps":                steps,
        "invalid_action_count": 0,
        "invalid_action_rate":  0.0,
        "half_slot_rate":       0.0,
        "colocation_rate":      0.0,
        "action_counts":        {i: 0 for i in range(N_ACTIONS)},
    }


def _pick_full_action(mask: np.ndarray, pool_order: list) -> int:
    for pool in pool_order:
        a = POOL_TO_FULL_ACTION[pool]
        if mask[a] > 0:
            return a
    # Fallback: any valid non-defer action
    for i in range(N_ACTIONS - 1):
        if mask[i] > 0:
            return i
    return int(np.argmax(mask))


def evaluate_fcfs_firstfit(env: KestrelHPCEnvCoalloc) -> dict:
    """
    FCFS + FirstFit: always pick the first eligible pool (standard first),
    always full slot. Mirrors SLURM default - primary baseline.
    """
    obs, _ = env.reset()
    done   = False
    steps  = 0
    action_counts = {i: 0 for i in range(N_ACTIONS)}

    while not done:
        mask   = obs["action_mask"]
        action = _pick_full_action(mask, POOL_PRIORITY_FIRSTFIT)
        action_counts[action] += 1
        obs, _, done, _, _ = env.step(action)
        steps += 1

    m = env.get_metrics()
    m.update(_empty_coalloc_metrics(steps))
    m["action_counts"] = action_counts
    return m


def evaluate_memory_fit_best(env: KestrelHPCEnvCoalloc) -> dict:
    """
    MemoryFitBest: pick the full-slot pool with minimum memory waste.
    Informed upper bound - knows memory requirements and picks accordingly.
    """
    obs, _ = env.reset()
    done   = False
    steps  = 0
    action_counts = {i: 0 for i in range(N_ACTIONS)}

    while not done:
        mask   = obs["action_mask"]
        job    = env._job_to_schedule
        action = None

        if job is not None:
            mem_req_gb = job["mem_req_mb"] / 1024.0
            nodes      = max(job["nodes_req"], 1)
            best_waste = float("inf")
            for pool in POOL_PRIORITY_FIRSTFIT:
                a = POOL_TO_FULL_ACTION[pool]
                if mask[a] == 0:
                    continue
                pool_mem  = POOL_SPECS[pool]["mem_gb"] * nodes
                mem_waste = (pool_mem - mem_req_gb) / max(pool_mem, 1.0)
                if mem_waste < best_waste:
                    best_waste = mem_waste
                    action     = a

        if action is None:
            action = _pick_full_action(mask, POOL_PRIORITY_FIRSTFIT)

        action_counts[action] += 1
        obs, _, done, _, _ = env.step(action)
        steps += 1

    m = env.get_metrics()
    m.update(_empty_coalloc_metrics(steps))
    m["action_counts"] = action_counts
    return m


def evaluate_worst_fit(env: KestrelHPCEnvCoalloc) -> dict:
    """
    WorstFit: always pick the most-capable eligible pool, full slot.
    Lower bound - maximises resource waste.
    """
    obs, _ = env.reset()
    done   = False
    steps  = 0
    action_counts = {i: 0 for i in range(N_ACTIONS)}

    while not done:
        mask   = obs["action_mask"]
        action = _pick_full_action(mask, WORSTFIT_ORDER)
        action_counts[action] += 1
        obs, _, done, _, _ = env.step(action)
        steps += 1

    m = env.get_metrics()
    m.update(_empty_coalloc_metrics(steps))
    m["action_counts"] = action_counts
    return m


def evaluate_random(env: KestrelHPCEnvCoalloc, seed: int = 42) -> dict:
    """
    Random: uniformly random valid action (including half and defer).
    Absolute lower bound. Fixed seed for reproducibility.
    """
    rng    = np.random.default_rng(seed)
    obs, _ = env.reset()
    done   = False
    steps  = 0
    action_counts = {i: 0 for i in range(N_ACTIONS)}

    while not done:
        mask  = obs["action_mask"]
        valid = [i for i in range(N_ACTIONS) if mask[i] > 0]
        action = int(rng.choice(valid)) if valid else 0
        action_counts[action] += 1
        obs, _, done, _, _ = env.step(action)
        steps += 1

    m = env.get_metrics()
    m.update(_empty_coalloc_metrics(steps))
    m["action_counts"] = action_counts
    return m


def evaluate_greedy_coalloc(env: KestrelHPCEnvCoalloc) -> dict:
    """
    GreedyCoalloc: prefers half-slot when a mixed node already exists in the
    eligible pool (fills the pair immediately). Falls back to half-slot on a
    fresh node if the job fits, then to first-fit full-slot.

    This is the co-allocation-aware heuristic baseline - directly comparable
    to the learned PPO policy's half-slot decisions.
    """
    obs, _ = env.reset()
    done   = False
    steps  = 0
    half_count    = 0
    coloc_count   = 0
    action_counts = {i: 0 for i in range(N_ACTIONS)}

    while not done:
        mask   = obs["action_mask"]
        action = None

        # 1. Prefer half-slot on a mixed node (co-location bonus target)
        for pool in POOL_PRIORITY_FIRSTFIT:
            half_a = POOL_TO_HALF_ACTION.get(pool)
            if half_a is None or mask[half_a] == 0:
                continue
            if env.pool_nodes_mixed.get(pool, 0) > 0:
                action = half_a
                coloc_count += 1
                break

        # 2. Half-slot on a fresh node (intra-node packing)
        if action is None:
            for pool in POOL_PRIORITY_FIRSTFIT:
                half_a = POOL_TO_HALF_ACTION.get(pool)
                if half_a is not None and mask[half_a] > 0:
                    action = half_a
                    break

        # 3. Full-slot first-fit
        if action is None:
            action = _pick_full_action(mask, POOL_PRIORITY_FIRSTFIT)

        # 4. Any valid action
        if action is None or mask[action] == 0:
            valid  = np.where(mask > 0)[0]
            action = int(valid[0]) if len(valid) > 0 else 0

        pool_name, slot = ACTION_TO_POOL_SLOT.get(action, ("standard", "full"))
        if slot == "half":
            half_count += 1

        action_counts[action] += 1
        obs, _, done, _, _ = env.step(action)
        steps += 1

    m = env.get_metrics()
    m.update(_empty_coalloc_metrics(steps))
    m["half_slot_rate"]  = half_count  / max(steps, 1)
    m["colocation_rate"] = coloc_count / max(half_count, 1)
    m["action_counts"]   = action_counts
    return m


# ── Metrics helpers ───────────────────────────────────────────────────────────

def enrich_metrics(m: dict, env: KestrelHPCEnvCoalloc) -> dict:
    """Add pool utilization and co-allocation metrics."""
    for pool, spec in POOL_SPECS.items():
        used = spec["nodes"] - env._free_nodes(pool)
        m[f"util_{pool}"] = used / max(spec["nodes"], 1)

    mixed_total = sum(env.pool_nodes_mixed.values())
    total_nodes = sum(POOL_SPECS[p]["nodes"] for p in POOL_NAMES)
    m["mixed_node_frac"] = mixed_total / max(total_nodes, 1)

    m.setdefault("half_slot_rate",       0.0)
    m.setdefault("colocation_rate",      0.0)
    m.setdefault("avg_defers_per_job",   0.0)
    m.setdefault("total_defers",         0)
    m.setdefault("invalid_action_count", 0)
    m.setdefault("invalid_action_rate",  0.0)
    m.setdefault("action_counts",        {i: 0 for i in range(N_ACTIONS)})
    return m


SCALAR_KEYS = [
    "jobs_completed", "jobs_started",
    "avg_wait_time_h", "avg_turnaround_h", "avg_slowdown",
    "avg_core_waste_pct", "avg_mem_waste_pct", "avg_gpu_waste_pct",
    "util_standard", "util_bigmem", "util_gpu_384", "util_gpu_768", "util_gpu_1536",
    "mixed_node_frac", "half_slot_rate", "colocation_rate",
    "avg_defers_per_job", "total_defers",
    "invalid_action_count", "invalid_action_rate",
]


def aggregate_windows(all_results: list) -> dict:
    methods  = list(all_results[0].keys())
    averaged = {}
    for method in methods:
        vals = [r[method] for r in all_results if method in r]
        averaged[method] = {
            k: float(np.mean([v[k] for v in vals if k in v]))
            for k in SCALAR_KEYS if any(k in v for v in vals)
        }
    return averaged


def aggregate_by_period(all_results: list, period_ids: list, n_periods: int) -> dict:
    methods   = list(all_results[0].keys())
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
    print("\n" + "=" * 120)
    print(title)
    print("=" * 120)
    print(f"{'Method':<20} {'Wait(h)':>8} {'Slowdown':>9} "
          f"{'CoreW%':>8} {'MemW%':>7} {'GPUW%':>7} "
          f"{'Std%':>6} {'Big%':>6} {'G384%':>6} {'G768%':>7} {'G1536%':>8} "
          f"{'Half%':>7} {'Coloc%':>8} {'Defers':>7} {'Jobs':>7}")
    print("-" * 120)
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
              f"{m.get('half_slot_rate',     0)*100:>7.1f} "
              f"{m.get('colocation_rate',    0)*100:>8.1f} "
              f"{m.get('avg_defers_per_job', 0):>7.3f} "
              f"{int(m.get('jobs_completed', 0)):>7}")


def print_distribution(all_results: list, methods: list,
                        metric: str = "avg_wait_time_h", label: str = "Wait time (h)"):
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
    if "PPO" not in averaged:
        return
    print("\n" + "=" * 90)
    print("PPO vs FCFS+FirstFit  (averaged across all windows)")
    print("=" * 90)
    ppo  = averaged["PPO"]
    base = averaged.get("FCFS+FirstFit", {})
    for metric, label in [
        ("avg_wait_time_h",    "Wait time    "),
        ("avg_slowdown",       "Slowdown     "),
        ("avg_core_waste_pct", "Core waste   "),
        ("avg_mem_waste_pct",  "Memory waste "),
        ("avg_gpu_waste_pct",  "GPU waste    "),
        ("half_slot_rate",     "Half-slot %  "),
        ("avg_defers_per_job", "Defers/job   "),
    ]:
        bv, pv = base.get(metric, 0), ppo.get(metric, 0)
        if bv > 0:
            imp  = (bv - pv) / bv * 100
            sign = "↓ better" if imp > 0 else "↑ worse"
            print(f"  {label}: {imp:+.1f}%  ({bv:.3f} → {pv:.3f})  {sign}")
        else:
            print(f"  {label}: baseline=0  ppo={pv:.3f}")


# ── Visualizations ────────────────────────────────────────────────────────────
# Adapted from kestrel_visualizations.py (document 6), extended for 5 pools
# and new co-allocation metrics (half_slot_rate, colocation_rate, defers).

METHOD_COLORS = {
    "PPO":           "#2ecc71",
    "FCFS+FirstFit": "#3498db",
    "MemoryFitBest": "#f39c12",
    "WorstFit":      "#e74c3c",
    "Random":        "#95a5a6",
    "GreedyCoalloc": "#9b59b6",
}
LEGEND_NAMES = {
    "PPO":           "PPO Agent (co-alloc)",
    "FCFS+FirstFit": "FCFS + First-Fit",
    "MemoryFitBest": "Memory Best-Fit",
    "WorstFit":      "Worst-Fit",
    "Random":        "Random",
    "GreedyCoalloc": "Greedy Co-alloc",
}


def _color(method: str) -> str:
    for key, color in METHOD_COLORS.items():
        if key in method:
            return color
    return "#95a5a6"


def plot_all(metrics_dict: dict, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    _plot_bar(metrics_dict, output_dir)
    _plot_pool_utilization(metrics_dict, output_dir)
    _plot_coalloc_metrics(metrics_dict, output_dir)
    _plot_radar(metrics_dict, output_dir)
    _plot_resource_waste(metrics_dict, output_dir)
    print(f"  Plots saved → {output_dir}")


def _plot_bar(metrics_dict: dict, output_dir: Path):
    """6-panel bar chart: wait, turnaround, slowdown, core waste, mem waste, GPU waste."""
    methods = list(metrics_dict.keys())
    colors  = [_color(m) for m in methods]

    panels = [
        ("avg_wait_time_h",    "Avg wait time (h)",  False),
        ("avg_turnaround_h",   "Avg turnaround (h)", False),
        ("avg_slowdown",       "Avg slowdown",       False),
        ("avg_core_waste_pct", "Core waste (%)",     False),
        ("avg_mem_waste_pct",  "Memory waste (%)",   False),
        ("avg_gpu_waste_pct",  "GPU waste (%)",      False),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    fig.suptitle("Scheduling policy comparison - Kestrel co-allocation",
                 fontsize=14, fontweight="bold", y=1.01)

    for ax, (key, label, higher_is_better) in zip(axes.flat, panels):
        values = [metrics_dict[m].get(key, 0) for m in methods]
        bars   = ax.bar(methods, values, color=colors, alpha=0.85,
                        edgecolor="white", linewidth=0.5)
        best_v = max(values) if higher_is_better else min(values)
        for bar, v in zip(bars, values):
            if abs(v - best_v) < 1e-6:
                bar.set_edgecolor("black")
                bar.set_linewidth(2)
            h   = bar.get_height()
            fmt = f"{v:.0f}" if v >= 100 else f"{v:.2f}"
            ax.text(bar.get_x() + bar.get_width() / 2, h * 1.01,
                    fmt, ha="center", va="bottom", fontsize=8)
        ax.set_title(label, fontsize=11, fontweight="bold")
        ax.set_ylabel(label, fontsize=9)
        ax.tick_params(axis="x", rotation=25, labelsize=8)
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
    print(f"  Bar chart:        {path.name}")


def _plot_pool_utilization(metrics_dict: dict, output_dir: Path):
    """5-pool utilization breakdown - adapted for Kestrel's 5-pool layout."""
    pool_keys   = [f"util_{p}" for p in POOL_NAMES]
    pool_labels = [POOL_DISPLAY[p] for p in POOL_NAMES]
    methods     = [m for m in metrics_dict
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
    ax.set_title("Pool utilization by method - Kestrel co-allocation (5 pools)",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=9, frameon=False)
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.set_ylim(0, 110)

    plt.tight_layout()
    path = output_dir / "pool_utilization.png"
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Pool utilization: {path.name}")


def _plot_coalloc_metrics(metrics_dict: dict, output_dir: Path):
    """
    Co-allocation-specific panel: half_slot_rate, colocation_rate, defers.
    These are the new metrics relative to kestrel_visualizations.py.
    """
    methods = list(metrics_dict.keys())
    colors  = [_color(m) for m in methods]

    panels = [
        ("half_slot_rate",     "Half-slot rate",       True),
        ("colocation_rate",    "Co-location rate",     True),
        ("avg_defers_per_job", "Avg defers / job",     False),
        ("mixed_node_frac",    "Mixed-node fraction",  True),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(18, 4))
    fig.suptitle("Co-allocation behaviour - Kestrel", fontsize=13, fontweight="bold")

    for ax, (key, label, higher_is_better) in zip(axes, panels):
        values = [metrics_dict[m].get(key, 0) for m in methods]
        bars   = ax.bar(methods, values, color=colors, alpha=0.85,
                        edgecolor="white", linewidth=0.5)
        for bar, v in zip(bars, values):
            h   = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h * 1.01,
                    f"{v:.3f}", ha="center", va="bottom", fontsize=8)
        ax.set_title(label, fontsize=10, fontweight="bold")
        ax.tick_params(axis="x", rotation=25, labelsize=7)
        ax.grid(axis="y", alpha=0.3, linestyle="--")
        ax.set_ylim(0, max(values) * 1.2 if max(values) > 0 else 1)
        arrow = "↑ better" if higher_is_better else "↓ better"
        ax.text(0.98, 0.97, arrow, transform=ax.transAxes,
                ha="right", va="top", fontsize=8, color="#666")

    plt.tight_layout()
    path = output_dir / "coalloc_metrics.png"
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Co-alloc metrics: {path.name}")


def _plot_radar(metrics_dict: dict, output_dir: Path):
    radar_metrics = [
        ("avg_wait_time_h",    "Wait\ntime"),
        ("avg_slowdown",       "Slow-\ndown"),
        ("avg_core_waste_pct", "Core\nwaste"),
        ("avg_mem_waste_pct",  "Mem\nwaste"),
        ("avg_gpu_waste_pct",  "GPU\nwaste"),
        ("half_slot_rate",     "Half-\nslot"),
    ]
    labels  = [r[1] for r in radar_metrics]
    keys    = [r[0] for r in radar_metrics]
    invert  = {k: False for k in keys}
    invert["half_slot_rate"] = True  # higher is better

    N   = len(keys)
    raw = {m: [metrics_dict[m].get(k, 0) for k in keys] for m in metrics_dict}
    # Normalise: 0 = best, 1 = worst (so smaller polygon = better)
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

    ax.set_title("Performance radar - Kestrel co-allocation\n(smaller = better)",
                 fontsize=11, fontweight="bold", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.15), fontsize=8)

    plt.tight_layout()
    path = output_dir / "comparison_radar.png"
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Radar chart:      {path.name}")


def _plot_resource_waste(metrics_dict: dict, output_dir: Path):
    """3-panel waste breakdown: core, memory, GPU. GPU waste is Kestrel-specific."""
    methods = list(metrics_dict.keys())
    colors  = [_color(m) for m in methods]

    panels = [
        ("avg_core_waste_pct", "Core waste (%)"),
        ("avg_mem_waste_pct",  "Memory waste (%)"),
        ("avg_gpu_waste_pct",  "GPU waste (%)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    fig.suptitle("Resource waste breakdown - Kestrel co-allocation",
                 fontsize=12, fontweight="bold")

    for ax, (key, label) in zip(axes, panels):
        values   = [metrics_dict[m].get(key, 0) for m in methods]
        bars     = ax.bar(methods, values, color=colors, alpha=0.85,
                          edgecolor="white", linewidth=0.5)
        best_idx = int(np.argmin(values))
        bars[best_idx].set_edgecolor("black")
        bars[best_idx].set_linewidth(2)

        for bar, v in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 1.01,
                    f"{v:.1f}%", ha="center", va="bottom", fontsize=9)

        ax.set_title(label, fontsize=11, fontweight="bold")
        ax.set_ylabel(label, fontsize=9)
        ax.tick_params(axis="x", rotation=25, labelsize=8)
        ax.grid(axis="y", alpha=0.3, linestyle="--")
        ax.set_ylim(0, max(values) * 1.2 if max(values) > 0 else 1)
        ax.text(0.98, 0.97, "↓ better", transform=ax.transAxes,
                ha="right", va="top", fontsize=8, color="#666")

    plt.tight_layout()
    path = output_dir / "resource_waste.png"
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Resource waste:   {path.name}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    print("\n" + "=" * 76)
    print("KESTREL CO-ALLOCATION STRATIFIED EVALUATION")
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

    ray.init(ignore_reinit_error=True, num_cpus=1, include_dashboard=False)
    print("\nLoading test dataset...")
    data_ref, _ = load_dataset(test_path)

    # ── Load PPO policy ───────────────────────────────────────────────────────
    action_fn = None
    if not args.baselines_only:
        try:
            cp_path    = Path(args.checkpoint) if args.checkpoint else CHECKPOINT_DIR
            checkpoint = find_best_checkpoint(cp_path)
            print("\nLoading PPO policy (SetTransformer, once, reused across all windows)...")
            action_fn, obs_dim_env = load_policy_once(checkpoint)
        except Exception as e:
            print(f"WARNING: Could not load PPO - {e}\nRunning baselines only.\n")

    # ── Baselines ─────────────────────────────────────────────────────────────
    baselines = {
        "FCFS+FirstFit": evaluate_fcfs_firstfit,
        "MemoryFitBest": evaluate_memory_fit_best,
        "WorstFit":      evaluate_worst_fit,
        "Random":        evaluate_random,
        "GreedyCoalloc": evaluate_greedy_coalloc,
    }

    # ── Evaluate all windows ──────────────────────────────────────────────────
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

        # PPO
        if action_fn is not None:
            t0  = time.time()
            env = KestrelHPCEnvCoalloc(dict(env_config))
            m   = run_ppo_on_window(action_fn, env)
            m   = enrich_metrics(m, env)
            window_results["PPO"] = m
            if "PPO" not in methods_seen:
                methods_seen.append("PPO")
            print(f"  [1] PPO            ✓  "
                  f"wait={m['avg_wait_time_h']:.2f}h  "
                  f"slowdown={m['avg_slowdown']:.2f}  "
                  f"half={m['half_slot_rate']*100:.1f}%  "
                  f"jobs={m['jobs_completed']}  "
                  f"({time.time()-t0:.0f}s)")

        # Baselines
        start_n = 2 if action_fn else 1
        for i, (name, fn) in enumerate(baselines.items(), start_n):
            t0  = time.time()
            env = KestrelHPCEnvCoalloc(dict(env_config))
            m   = fn(env)
            m   = enrich_metrics(m, env)
            window_results[name] = m
            if name not in methods_seen:
                methods_seen.append(name)
            print(f"  [{i}] {name:<16} ✓  "
                  f"wait={m['avg_wait_time_h']:.2f}h  "
                  f"slowdown={m['avg_slowdown']:.2f}  "
                  f"half={m['half_slot_rate']*100:.1f}%  "
                  f"jobs={m['jobs_completed']}  "
                  f"({time.time()-t0:.0f}s)")

        all_window_results.append(window_results)
        elapsed = time.time() - t_start_total
        eta     = elapsed / (w_idx + 1) * (n_windows - w_idx - 1)
        print(f"  Window done in {time.time()-t_win:.0f}s  |  "
              f"Elapsed: {elapsed/60:.1f}min  |  ETA: {eta/60:.1f}min")

    ray.shutdown()

    # ── Aggregate ─────────────────────────────────────────────────────────────
    averaged  = aggregate_windows(all_window_results)
    by_period = aggregate_by_period(all_window_results, period_ids, args.n_periods)

    print_results_table(averaged,
                        title=f"AVERAGED RESULTS ({n_windows} windows x "
                              f"{args.episode_jobs:,} jobs)")
    print_ppo_vs_fcfs(averaged)

    for metric, label in [("avg_wait_time_h", "Wait time (h)"),
                           ("avg_slowdown",    "Slowdown"),
                           ("half_slot_rate",  "Half-slot rate")]:
        print_distribution(all_window_results, methods_seen,
                           metric=metric, label=label)

    # Per-period breakdown
    print(f"\n{'─' * 76}")
    print("PER-PERIOD BREAKDOWN  [avg_wait_time_h]")
    print(f"{'─' * 76}")
    for p in sorted(by_period.keys()):
        print(f"  Period {p}:")
        for method in methods_seen:
            if method in by_period[p]:
                wt = by_period[p][method].get("avg_wait_time_h", 0)
                sl = by_period[p][method].get("avg_slowdown",    0)
                hs = by_period[p][method].get("half_slot_rate",  0) * 100
                print(f"    {method:<20}  wait={wt:.2f}h  slowdown={sl:.2f}  half={hs:.1f}%")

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

    # ── Save ──────────────────────────────────────────────────────────────────
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    per_window_path = RESULTS_DIR / f"eval25_per_window_{timestamp}.json"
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

    avg_path = RESULTS_DIR / f"eval25_averaged_{timestamp}.json"
    with open(avg_path, "w") as f:
        json.dump({
            method: {k: v for k, v in m.items() if k in SCALAR_KEYS}
            for method, m in averaged.items()
        }, f, indent=2)

    period_path = RESULTS_DIR / f"eval25_by_period_{timestamp}.json"
    with open(period_path, "w") as f:
        json.dump({
            str(p): {
                method: {k: v for k, v in m.items() if k in SCALAR_KEYS}
                for method, m in pd.items()
            }
            for p, pd in by_period.items()
        }, f, indent=2)

    # ── Plots ─────────────────────────────────────────────────────────────────
    plots_dir = RESULTS_DIR / f"plots25_{timestamp}"
    try:
        plot_all(averaged, plots_dir)
    except Exception as e:
        print(f"  Plots skipped: {e}")

    print(f"\n  Per-window  : {per_window_path}")
    print(f"  Averaged    : {avg_path}")
    print(f"  By period   : {period_path}")
    print(f"  Plots       : {plots_dir}")

    total_time = time.time() - t_start_total
    print(f"\n  Total time  : {total_time/60:.1f} min")
    print("\n" + "=" * 76)
    print("KESTREL CO-ALLOCATION EVALUATION COMPLETE")
    print("=" * 76)


if __name__ == "__main__":
    main()