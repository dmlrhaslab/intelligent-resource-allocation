"""
eval_common.py
=======================
Shared evaluation harness for the Kestrel and eagle evaluation scripts. Everything here is env-agnostic:
it only touches obs/action_mask dicts, get_metrics() output, and generic
window/checkpoint bookkeeping - never a pool name or action index.
"""

import json
import time
import pickle
import contextlib
import random
from pathlib import Path
from typing import Dict, List, Optional, Callable

import ray
import numpy as np
import pandas as pd
import torch
from gymnasium import spaces


# ── Split / dataset loading ────────────────────────────────────────────────

def load_split_info(split_info_path) -> dict:
    with open(split_info_path) as f:
        return json.load(f)


def load_dataset(parquet_path: str):
    """
    Load and preprocess the test dataset into the Ray object store.
    """
    import pyarrow.parquet as pq
 
    BASE_COLS = ["submit_time", "wallclock_req", "nodes_req", "processors_req",
                 "gpus_req", "mem_req", "run_time"]
    available = set(pq.ParquetFile(parquet_path).schema.names)
 
    if "qos_enc" in available:
        df = pd.read_parquet(parquet_path, columns=BASE_COLS + ["qos_enc"])
    elif "qos" in available:
        df = pd.read_parquet(parquet_path, columns=BASE_COLS + ["qos"])
        qos_order     = {"standby": 0, "normal": 1, "high": 2}
        df["qos_enc"] = df["qos"].map(qos_order).fillna(1).astype("float32")
        df = df.drop(columns=["qos"])
    else:
        raise KeyError(f"Neither 'qos_enc' nor 'qos' column found in {parquet_path} "
                        f"(available columns: {sorted(available)})")
 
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


# ── Stratified window generation ─────────────────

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
 
 
# ── Checkpoint discovery ───────────────────────────────────────────────────
 
def find_best_checkpoint(checkpoint_dir: Path, glob_pattern: str,
                          algo_label: Optional[str] = None) -> Path:
    """
    glob_pattern: e.g. "PPO_kestrel-scheduler_*" / "PPO_kestrel-coalloc_*"
                     or "PPO_eagle-scheduler_*"  / "DQN_eagle-coalloc_*"
    algo_label: optional tag for the printed lines, useful when loading
                PPO and DQN side by side in the same run (Eagle scripts).
                Kestrel call sites can omit it.
    """
    ppo_dirs = sorted(
        [p for p in checkpoint_dir.glob(f"*/{glob_pattern}") if p.is_dir()],
        key=lambda p: p.stat().st_mtime,
    )
    ppo_dirs += sorted(
        [p for p in checkpoint_dir.glob(glob_pattern) if p.is_dir()],
        key=lambda p: p.stat().st_mtime,
    )
    if not ppo_dirs:
        raise FileNotFoundError(f"No experiment found under {checkpoint_dir} "
                                 f"(pattern={glob_pattern!r})")
    latest_exp  = ppo_dirs[-1]
    checkpoints = list(latest_exp.glob("checkpoint_*"))
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoints in {latest_exp}")
    best = max(checkpoints, key=lambda p: int(p.name.split("_")[-1]))
 
    tag = f"[{algo_label}] " if algo_label else ""
    print(f"  {tag}Experiment : {latest_exp.name}")
    print(f"  {tag}Checkpoint : {best.name}")
    return best
 
 
# ── SetTransformer policy loader (PPO and DQN, Kestrel and Eagle) ────────────
 
def load_set_transformer_policy(checkpoint_path: Path, model_cls, model_name: str,
                                 output_layer_key: str = "logits_layer.weight",
                                 model_kwargs: Optional[dict] = None):
    """
    output_layer_key: "logits_layer.weight" for PPO (default),
                       "q_layer.weight" for DQN.
    model_kwargs: extra constructor kwargs the model class needs beyond
                  obs_space/action_space/num_outputs/model_config/name -
                  e.g. {"q_hiddens": [], "dueling": False} for the DQN
                  SetTransformer, so forward() returns final masked
                  Q-values directly (must match training-time config).
 
    Returns (action_fn, obs_dim) - obs_dim is handy for the caller's own
    obs_dim-vs-live-env compatibility probe.
    """
    policy_pkl = checkpoint_path / "policies" / "default_policy" / "policy_state.pkl"
    print(f"  Loading policy from: {policy_pkl}")

    with open(policy_pkl, "rb") as f:
        state = pickle.load(f)

    weights = state.get("weights") or state.get("model") or state

    mlp_key = next((k for k in weights if "mlp.0.weight" in k), None)
    if mlp_key is None:
        raise ValueError("Could not find mlp.0.weight in checkpoint")
 
    out_key = next((k for k in weights if output_layer_key in k), None)
    if out_key is None:
        raise ValueError(f"Could not find {output_layer_key} in checkpoint")
 
    mlp_input_dim = weights[mlp_key].shape[1]
    n_actions     = weights[out_key].shape[0]

    embed_dim = 64
    rest_dim  = mlp_input_dim - embed_dim * 6
    obs_dim   = 224 + 128 + rest_dim   # waiting(224) + running(128) + rest

    print(f"  Inferred: mlp_input={mlp_input_dim}, rest_dim={rest_dim}, "
          f"obs_dim={obs_dim}, n_actions={n_actions}")

    obs_space = spaces.Dict({
        "obs":         spaces.Box(0.0, 1.0, shape=(obs_dim,), dtype=np.float32),
        "action_mask": spaces.Box(0.0, 1.0, shape=(n_actions,), dtype=np.float32),
    })

    model = model_cls(
        obs_space    = obs_space,
        action_space = spaces.Discrete(n_actions),
        num_outputs  = n_actions,
        model_config = {},
        name         = model_name,
        **(model_kwargs or {}),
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
        print(f"  Missing keys (random init): {missing}")

    model.load_state_dict(filtered_w, strict=False)
    model.eval()
    print(f"  {model_name} loaded (obs_dim={obs_dim}, n_actions={n_actions})\n")

    def action_fn(obs_dict: dict) -> int:
        with torch.no_grad():
            input_dict = {
                "obs": {
                    "obs":         torch.FloatTensor(obs_dict["obs"]).unsqueeze(0),
                    "action_mask": torch.FloatTensor(obs_dict["action_mask"]).unsqueeze(0),
                }
            }
            out, _ = model.forward(input_dict, None, None)  # logits (PPO) or Q-values (DQN)
            return int(out.argmax(dim=-1).item())
 
    return action_fn, obs_dim
 
 
# ── RNG reset (for any baseline that uses randomness such as Random/tie-breaking) ──────
 
def reset_seeds(seed: int = 0):
    """Reset all global RNG state before each method's window run."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
 
 
# ── Generic episode runner (Kestrel needs no hook; Eagle passes one) ─────────
 
def run_episode_with_action_fn(action_fn: Callable, env, render_path=None,
                                step_hook: Optional[Callable] = None) -> dict:
    """
    Run action_fn against env for one full window/episode.
    """
    obs, _ = env.reset()
    done   = False
    steps  = 0
    total_inference_time = 0.0
    inference_times = []

    render_file = open(render_path, "w", encoding="utf-8") if render_path else None
    try:
        while not done:
            t0 = time.perf_counter()
            action = action_fn(obs)
            t1 = time.perf_counter()

            step_time = t1 - t0
            total_inference_time += step_time
            inference_times.append(step_time)
 
            if step_hook is not None:
                action = step_hook(action, obs, env)
 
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


# ── Reporting ──────────────────────────────────────────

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
        print(f"  {method:<25}  {np.mean(vals):6.2f} ± {np.std(vals):5.2f}  "
              f"|  {min(vals):6.2f} → {max(vals):6.2f}")


# ── Aggregation (parametrised by SCALAR_KEYS, each script keeps its own) ──────

def _merge_action_counts(vals: list) -> dict:
    merged = {}
    for v in vals:
        for k, c in v.get("action_counts", {}).items():
            merged[int(k)] = merged.get(int(k), 0) + c
    return merged


def aggregate_windows(all_results: list, scalar_keys: list) -> dict:
    methods  = list(all_results[0].keys())
    averaged = {}
    for method in methods:
        vals = [r[method] for r in all_results if method in r]
        averaged[method] = {
            k: float(np.mean([v[k] for v in vals if k in v]))
            for k in scalar_keys if any(k in v for v in vals)
        }
        averaged[method]["utilization_snapshots"] = (
            vals[-1].get("utilization_snapshots", []) if vals else []
        )
        averaged[method]["action_counts"] = _merge_action_counts(vals)
    return averaged


def aggregate_by_period(all_results: list, period_ids: list, n_periods: int,
                         scalar_keys: list) -> dict:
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
                for k in scalar_keys if any(k in v for v in vals)
            }
            by_period[p][method]["action_counts"] = _merge_action_counts(vals)
    return by_period