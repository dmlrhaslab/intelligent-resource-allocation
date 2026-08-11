#!/usr/bin/env python3
"""
Cross-workload generalisation: Kestrel-trained agents evaluated on the Eagle
test workload, inside the Kestrel environment.

What can be swapped is the *workload*: the Eagle test trace is streamed through
the unchanged Kestrel environment, driven by the unchanged Kestrel policy.
This measures transfer to a different job-arrival and resource-request
distribution under a fixed cluster model - not transfer to a different cluster.

WHICH EAGLE WORKLOAD
--------------------
Default is the plain Eagle test split. The Eagle co-allocation split applies a
0.45 factor to memory requests, which exists to fit Eagle's half-slot geometry
(standard node = 96 GB -> half-slot = 48 GB). Kestrel's standard half-slot is
128 GB, so that correction is calibrated for hardware that is not in play here
and would inflate half-slot eligibility for reasons unrelated to the policy.
Use --workload eagle_coalloc only as a sanity check, never as the headline
result.

KNOWN CONFOUNDS (report these alongside the numbers)
----------------------------------------------------
1. Cores.  Eagle jobs request at most 36 cores/node; Kestrel pools provide
   104-128. Core waste saturates and the r_core signal degenerates.
2. Memory. Eagle "huge"/"gpu" jobs request up to 768 GB/node, which on Kestrel
   only fits bigmem (1024), gpu_768 or gpu_1536 - pushing high-memory CPU jobs
   onto GPU pools, the exact pathology the misuse penalty targets.
3. GPUs.   Eagle nodes carry 2 GPUs, Kestrel 4; an Eagle 2-GPU job wastes 50%
   of a Kestrel GPU node by construction.

No job filtering is required: Kestrel dominates Eagle in cores/node,
memory/node and GPUs/node, so every Eagle job is schedulable.

USAGE
-----
  python scripts/cross/26_crossworkload_kestrel_on_eagle.py \
      --variant base    --episode-jobs 10000 --n-periods 5 --windows-per-period 5
  python scripts/cross/26_crossworkload_kestrel_on_eagle.py \
      --variant coalloc --episode-jobs 10000 --n-periods 5 --windows-per-period 5
"""

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import ray

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.evaluation.eval_common import (
    load_split_info, load_dataset, compute_stratified_starts,
    find_best_checkpoint, load_set_transformer_policy,
    run_episode_with_action_fn,
    aggregate_windows, aggregate_by_period,
)

PROJECT_ROOT = Path(__file__).parent.parent.parent
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_DIR = PROJECT_ROOT / "results" / "cross_workload"

# Eagle splits. The plain split is the default; see module docstring.
SPLIT_EAGLE = PROJECT_ROOT / "data" / "Eagle" / "processed" / "split_infoEagle.json"
SPLIT_EAGLE_COALLOC = PROJECT_ROOT / "data" / "Eagle" / "processed" / "split_infoEagle_coalloc.json"

# Reference Kestrel split, used only to report the magnitude of the shift.
SPLIT_KESTREL = PROJECT_ROOT / "data" / "Kestrel" / "processed" / "split_infoKestrel.json"


# ── Variant wiring ────────────────────────────────────────────────────────────

def build_variant(variant: str):
    """Return everything that differs between the base and coalloc setups."""
    if variant == "base":
        from src.envs.kestrel_env import (
            KestrelHPCEnv as EnvCls, POOL_SPECS, POOL_NAMES, N_ACTIONS,
        )
        from src.evaluation.kestrel_baselines import SIMPLE_BASELINES as baselines

        scalar_keys = [
            "jobs_completed", "jobs_started",
            "avg_wait_time_h", "avg_turnaround_h", "avg_slowdown",
            "avg_core_waste_pct", "avg_mem_waste_pct", "avg_gpu_waste_pct",
            "util_standard", "util_bigmem", "util_gpu_384", "util_gpu_768", "util_gpu_1536",
            "invalid_action_count", "invalid_action_rate",
            "throughput_jobs_per_hour", "wait_time_std_h",
            "p95_wait_time_h", "jain_fairness_index",
            "total_inference_time_s", "avg_inference_time_ms",
            "p50_inference_time_ms", "p95_inference_time_ms", "p99_inference_time_ms",
            "pct_action_standard", "pct_action_bigmem", "pct_action_gpu_384",
            "pct_action_gpu_768", "pct_action_gpu_1536",
            "defer_requested", "defer_executed", "defer_forced",
            "defer_request_rate", "defer_forced_rate",
            "mean_defer_walltime_h", "mean_alloc_walltime_h",
            "mean_defer_nodes", "mean_alloc_nodes",
            "mean_defer_mem_gb", "mean_alloc_mem_gb",
            "n_defer_decisions", "n_alloc_decisions",
        ]

        def enrich(m, env):
            for k in ("invalid_action_count", "total_defers"):
                m.setdefault(k, 0)
            m.setdefault("invalid_action_rate", 0.0)
            return m

        return dict(
            EnvCls=EnvCls, baselines=baselines, scalar_keys=scalar_keys,
            enrich=enrich, POOL_SPECS=POOL_SPECS, POOL_NAMES=POOL_NAMES,
            N_ACTIONS=N_ACTIONS,
            ckpt_glob="PPO_kestrel-scheduler_*",
            model_name="set_transformer_kestrel",
        )

    from src.envs.kestrel_env_coalloc import (
        KestrelHPCEnvCoalloc as EnvCls, POOL_SPECS, POOL_NAMES, N_ACTIONS,
    )
    from src.evaluation.kestrel_baselines import COALLOC_BASELINES as baselines

    scalar_keys = [
        "jobs_completed", "jobs_started",
        "avg_wait_time_h", "avg_turnaround_h", "avg_slowdown",
        "avg_core_waste_pct", "avg_mem_waste_pct", "avg_gpu_waste_pct",
        "util_standard", "util_bigmem", "util_gpu_384", "util_gpu_768", "util_gpu_1536",
        "mixed_node_frac", "half_slot_rate", "colocation_rate",
        "avg_defers_per_job", "total_defers",
        "invalid_action_count", "invalid_action_rate",
        "total_inference_time_s", "avg_inference_time_ms",
        "p50_inference_time_ms", "p95_inference_time_ms", "p99_inference_time_ms",
        "mean_defer_walltime_h", "mean_alloc_walltime_h",
        "mean_defer_nodes", "mean_alloc_nodes",
        "mean_defer_mem_gb", "mean_alloc_mem_gb",
        "n_defer_decisions", "n_alloc_decisions",
    ]

    def enrich(m, env):
        mixed_total = sum(env.pool_nodes_mixed.values())
        total_nodes = sum(POOL_SPECS[p]["nodes"] for p in POOL_NAMES)
        m["mixed_node_frac"] = mixed_total / max(total_nodes, 1)
        m.setdefault("half_slot_rate", 0.0)
        m.setdefault("colocation_rate", 0.0)
        m.setdefault("avg_defers_per_job", 0.0)
        m.setdefault("total_defers", 0)
        m.setdefault("invalid_action_count", 0)
        m.setdefault("invalid_action_rate", 0.0)
        return m

    return dict(
        EnvCls=EnvCls, baselines=baselines, scalar_keys=scalar_keys,
        enrich=enrich, POOL_SPECS=POOL_SPECS, POOL_NAMES=POOL_NAMES,
        N_ACTIONS=N_ACTIONS,
        ckpt_glob="PPO_kestrel-coalloc_*",
        model_name="set_transformer_kestrel_coalloc",
    )


# ── Pre-flight checks ─────────────────────────────────────────────────────────

KESTREL_COLS = [
    "submit_sec", "wallclock_req", "run_time", "nodes_req",
    "processors_req", "gpus_req", "mem_req", "qos_enc",
]

EAGLE_TO_KESTREL_ALIASES = {"qos": "qos_enc"}


def adapt_columns(data_ref, verbose: bool = True):
    """Alias Eagle column names onto the names the Kestrel environment expects,
    then verify that every required column is present.

    Returns a (possibly new) data_ref. Fails loudly before the first window
    rather than mid-run.
    """
    payload = ray.get(data_ref)
    ci = dict(payload["col_index"])

    applied = []
    for src, dst in EAGLE_TO_KESTREL_ALIASES.items():
        if dst not in ci and src in ci:
            ci[dst] = ci[src]
            applied.append(f"{src} -> {dst}")

    missing = [c for c in KESTREL_COLS if c not in ci]
    if missing:
        raise SystemExit(
            f"\nERROR: the Eagle dataset lacks columns required by the Kestrel "
            f"environment: {missing}\n"
            f"Available: {sorted(ci.keys())}\n"
            f"Either add them in the Eagle pre-processing step, or extend "
            f"EAGLE_TO_KESTREL_ALIASES above.\n"
        )

    if applied:
        if verbose:
            print(f"  Column aliases applied: {', '.join(applied)}")
            print("  CAVEAT: 'qos' (Eagle) and 'qos_enc' (Kestrel) are aliased by "
                  "position, not by meaning.\n"
                  "          If the two pipelines encode QoS on different scales, "
                  "this feature is\n"
                  "          not commensurable across workloads and the transfer "
                  "result is confounded\n"
                  "          on that channel. Verify the encodings before "
                  "reporting.")
        payload = {"data": payload["data"], "col_index": ci}
        data_ref = ray.put(payload)

    return data_ref


def report_domain_shift(eagle_info: dict, kestrel_split: Path) -> dict:
    """Quantify how far the Eagle test workload sits from the Kestrel one.

    This is what turns the section from 'here are some numbers' into 'here is
    the shift, and here is its effect'. Reported in the JSON so it can be
    tabulated in the dissertation.
    """
    import pandas as pd

    shift = {}
    cols = ["nodes_req", "processors_req", "mem_req", "gpus_req", "wallclock_req"]
    try:
        k_info = load_split_info(kestrel_split)
        e = pd.read_parquet(eagle_info["test_parquet"], columns=cols)
        k = pd.read_parquet(k_info["test_parquet"], columns=cols)

        print("\n" + "-" * 76)
        print("DOMAIN SHIFT  (Eagle test workload vs Kestrel test workload)")
        print("-" * 76)
        print(f"{'feature':<18}{'Eagle mean':>14}{'Kestrel mean':>16}{'ratio':>10}")
        for c in cols:
            em, km = float(e[c].mean()), float(k[c].mean())
            ratio = em / km if km else float("nan")
            shift[c] = {"eagle_mean": em, "kestrel_mean": km, "ratio": ratio}
            print(f"{c:<18}{em:>14.2f}{km:>16.2f}{ratio:>10.2f}")
        print("-" * 76)
    except Exception as exc:  # non-fatal: this is diagnostic only
        print(f"  (domain-shift summary unavailable: {exc})")
    return shift


# ── Arguments ─────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Kestrel-trained agent evaluated on the Eagle test workload."
    )
    p.add_argument("--variant", choices=["base", "coalloc"], required=True)
    p.add_argument("--workload", choices=["eagle", "eagle_coalloc"], default="eagle",
                   help="Eagle test split to stream. Default 'eagle'; "
                        "'eagle_coalloc' applies the 0.45 memory factor and is "
                        "a sanity check only (see module docstring).")
    p.add_argument("--episode-jobs", type=int, default=10_000)
    p.add_argument("--n-periods", type=int, default=5)
    p.add_argument("--windows-per-period", type=int, default=5)
    p.add_argument("--warmup", type=float, default=0.0)
    p.add_argument("--checkpoint", type=str, default=None)
    p.add_argument("--baselines-only", action="store_true")
    p.add_argument("--no-shift-report", action="store_true")
    return p.parse_args()


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    V = build_variant(args.variant)

    split_path = SPLIT_EAGLE if args.workload == "eagle" else SPLIT_EAGLE_COALLOC

    print("\n" + "=" * 76)
    print(f"CROSS-WORKLOAD EVALUATION - Kestrel {args.variant} agent on Eagle jobs")
    print("=" * 76)
    print("Environment : Kestrel (unchanged hardware model, obs/action spaces)")
    print(f"Workload    : Eagle test split ({args.workload})")
    if args.workload == "eagle_coalloc":
        print("  WARNING: this split carries the 0.45 memory factor calibrated for")
        print("           Eagle half-slots. Sanity check only - do not report as")
        print("           the headline cross-workload result.")

    info = load_split_info(split_path)
    test_path = info["test_parquet"]
    n_test = info["n_test"]

    starts, win_labels, period_ids = compute_stratified_starts(
        n_test, args.episode_jobs, args.n_periods, args.windows_per_period
    )
    n_windows = len(starts)

    print(f"\nTest set            : {test_path}")
    print(f"Test jobs           : {n_test:,}")
    print(f"Period              : {info['test_start']} -> {info['test_end']}")
    print(f"Episode jobs        : {args.episode_jobs:,}")
    print(f"Total windows       : {n_windows}")
    print("Warm-up             : "
          + (f"{args.warmup:.0%} of nodes per pool" if args.warmup
             else "disabled (idle cluster)"))

    if not args.no_shift_report:
        shift = report_domain_shift(info, SPLIT_KESTREL)
    else:
        shift = {}

    t_start_total = time.time()
    ray.init(ignore_reinit_error=True, num_cpus=1, include_dashboard=False)

    print("\nLoading Eagle test dataset...")
    data_ref, _ = load_dataset(test_path)
    data_ref = adapt_columns(data_ref)

    # ── Policy ────────────────────────────────────────────────────────────────
    action_fn = None
    if not args.baselines_only:
        from src.models.set_transformer_kestrel_ppo import SetTransformerScheduler
        try:
            cp_path = Path(args.checkpoint) if args.checkpoint else CHECKPOINT_DIR
            checkpoint = find_best_checkpoint(cp_path, V["ckpt_glob"])
            print(f"\nLoading Kestrel {args.variant} policy from {checkpoint} ...")
            action_fn, _ = load_set_transformer_policy(
                checkpoint, SetTransformerScheduler, V["model_name"]
            )
        except Exception as exc:
            print(f"WARNING: could not load PPO - {exc}\nRunning baselines only.\n")

    # ── Windows ───────────────────────────────────────────────────────────────
    all_window_results = []
    methods_seen = []
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    for w_idx, (start, label, period) in enumerate(zip(starts, win_labels, period_ids)):
        t_win = time.time()
        print(f"\n{'-' * 76}")
        print(f"WINDOW {w_idx + 1}/{n_windows} [{label}]  Period {period}  "
              f"jobs [{start:,} -> {start + args.episode_jobs:,}]")
        print(f"{'-' * 76}")

        env_config = {
            "data_ref": data_ref,
            "window_size": 32,
            "max_jobs_episode": args.episode_jobs,
            "backfill_enabled": True,
            "eval_start_idx": start,
            "warmup_node_utilization": args.warmup,
        }
        window_results = {}

        if action_fn is not None:
            t0 = time.time()
            env = V["EnvCls"](dict(env_config))
            m = run_episode_with_action_fn(action_fn, env, None)
            m = V["enrich"](m, env)
            window_results["PPO"] = m
            if "PPO" not in methods_seen:
                methods_seen.append("PPO")
            extra = (f"  half={m['half_slot_rate'] * 100:.1f}%"
                     if args.variant == "coalloc" else "")
            print(f"  [1] PPO            OK  wait={m['avg_wait_time_h']:.2f}h  "
                  f"slowdown={m['avg_slowdown']:.2f}{extra}  "
                  f"jobs={m['jobs_completed']}  ({time.time() - t0:.0f}s)")

        # Baselines must run on the identical job stream, otherwise there is
        # nothing to compare the transferred policy against.
        start_n = 2 if action_fn else 1
        for i, (name, fn) in enumerate(V["baselines"].items(), start_n):
            t0 = time.time()
            env = V["EnvCls"](dict(env_config))
            m = fn(env)
            m = V["enrich"](m, env)
            window_results[name] = m
            if name not in methods_seen:
                methods_seen.append(name)
            extra = (f"  half={m['half_slot_rate'] * 100:.1f}%"
                     if args.variant == "coalloc" else "")
            print(f"  [{i}] {name:<16} OK  wait={m['avg_wait_time_h']:.2f}h  "
                  f"slowdown={m['avg_slowdown']:.2f}{extra}  "
                  f"jobs={m['jobs_completed']}  ({time.time() - t0:.0f}s)")

        all_window_results.append(window_results)
        elapsed = time.time() - t_start_total
        eta = elapsed / (w_idx + 1) * (n_windows - w_idx - 1)
        print(f"  Window done in {time.time() - t_win:.0f}s  |  "
              f"Elapsed: {elapsed / 60:.1f}min  |  ETA: {eta / 60:.1f}min")

    # ── Aggregate and persist ─────────────────────────────────────────────────
    sk = V["scalar_keys"]
    averaged = aggregate_windows(all_window_results, sk)
    by_period = aggregate_by_period(all_window_results, period_ids,
                                    args.n_periods, sk)

    out = {
        "experiment": "cross_workload_kestrel_agent_on_eagle_jobs",
        "variant": args.variant,
        "workload": args.workload,
        "environment": f"kestrel_{args.variant}",
        "note": ("Observation and action spaces are Kestrel's throughout; only "
                 "the job stream is Eagle's. This measures workload transfer "
                 "under a fixed cluster model, not cluster transfer."),
        "confounds": [
            "Eagle jobs request <=36 cores/node vs 104-128 on Kestrel: core "
            "waste saturates and r_core degenerates.",
            "Eagle high-memory jobs (768 GB/node) only fit Kestrel bigmem or "
            "GPU pools, forcing CPU jobs onto GPU nodes.",
            "Eagle nodes carry 2 GPUs vs 4 on Kestrel: a 2-GPU job wastes 50% "
            "of a Kestrel GPU node by construction.",
        ],
        "config": {
            "episode_jobs": args.episode_jobs,
            "n_periods": args.n_periods,
            "windows_per_period": args.windows_per_period,
            "n_windows": n_windows,
            "warmup": args.warmup,
            "test_parquet": str(test_path),
            "starts": list(map(int, starts)),
        },
        "domain_shift": shift,
        "averaged": {
            method: {k: v for k, v in m.items() if k in sk}
            for method, m in averaged.items()
        },
        "by_period": {
            str(p): {
                method: {k: v for k, v in m.items() if k in sk}
                for method, m in per_method.items()
            }
            for p, per_method in by_period.items()
        },
        "per_window": [
            {method: {k: v for k, v in m.items() if k in sk}
             for method, m in win.items()}
            for win in all_window_results
        ],
        "window_labels": list(win_labels),
        "period_ids": list(map(int, period_ids)),
    }

    out_path = (RESULTS_DIR /
                f"crossworkload_{args.variant}_{args.workload}_"
                f"{args.episode_jobs}_{int(args.warmup * 100)}pct_{timestamp}.json")
    with open(out_path, "w") as fh:
        json.dump(out, fh, indent=2)

    print("\n" + "=" * 76)
    print(f"AVERAGED OVER {n_windows} WINDOWS")
    print("=" * 76)
    hdr = f"{'method':<18}{'wait_h':>10}{'turn_h':>10}{'slowdown':>11}{'mem_w%':>9}{'gpu_w%':>9}"
    if args.variant == "coalloc":
        hdr += f"{'half%':>8}"
    print(hdr)
    for method in methods_seen:
        m = averaged[method]
        line = (f"{method:<18}{m['avg_wait_time_h']:>10.2f}"
                f"{m['avg_turnaround_h']:>10.2f}{m['avg_slowdown']:>11.2f}"
                f"{m['avg_mem_waste_pct']:>9.2f}{m['avg_gpu_waste_pct']:>9.2f}")
        if args.variant == "coalloc":
            line += f"{m['half_slot_rate'] * 100:>8.1f}"
        print(line)

    print(f"\nSaved: {out_path}")
    print(f"Total time: {(time.time() - t_start_total) / 60:.1f} min\n")

    ray.shutdown()


if __name__ == "__main__":
    main()