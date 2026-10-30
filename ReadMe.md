# DRL HPC Scheduler

This repository contains the implementation and evaluation framework for my Master's thesis: **"Intelligent Resource Allocation in HPC Systems via Deep Reinforcement Learning."**

The project proposes a **hybrid scheduling framework** that retains deterministic **FCFS with EASY backfilling** for job ordering, while using a **Proximal Policy Optimization (PPO)** agent to learn optimal **resource placement** decisions (pool selection, co-allocation granularity, and deferral). The goal is to minimize resource waste (CPU/Memory/GPU fragmentation) without significantly degrading user-centric metrics (waiting time, turnaround time).

## Key Features

*   **Hybrid Architecture:** Decouples *job selection* (handled by FCFS/EASY) from *resource allocation* (handled by RL), ensuring production-feasible guarantees while optimizing placement.
*   **Four Simulation Environments:**
    1.  **Eagle Base:** Standard heterogeneous CPU/GPU pools.
    2.  **Eagle Co-alloc:** Supports half-slot granularity for memory/CPU sharing.
    3.  **Kestrel Base:** Successor system with higher heterogeneity and GPU density.
    4.  **Kestrel Co-alloc:** Advanced co-allocation scenarios on Kestrel hardware.
*   **Real Workload Traces:** Uses preprocessed traces from NREL’s **Eagle** and **Kestrel** supercomputers.
*   **Baseline Comparison:** Evaluates PPO against classical heuristics: First-Fit, Worst-Fit, Load Balance, Memory Best-Fit, Greedy Co-allocation, and Random.
*   **Cross-Workload Generalization:** Tests transferability of policies trained on Kestrel when applied to Eagle workloads.

---

## Repository structure

```text
drl-hpc-scheduler/
├── ReadMe.md                    # project documentation and setup guide
├── requirements.txt             # Python dependencies
├── .gitignore
├── checkpoints/                 # saved model weights and training artifacts
├── data/                        # data prepared for training and evaluation
├── results/                     # experiment summaries, plots, and evaluation outputs
├── src/
│   ├── envs/                    # gymnasium environments (Eagle/Kestrel, Base/Co-alloc)
│   ├── models/                  # PPO architectures 
│   ├── evaluation/              # baseline evaluation and visualization tools
│   └── utils/                   # shared training and evaluation utilities
├── scripts/
│   ├── eagle/                   # Eagle split, training, analysis, and evaluation
│   ├── kestrel/                 # Kestrel split, training, analysis, and evaluation
│   └── cross_workload/          # cross-workload transfer experiment
└── workloads/                   # workload sources and workload-level analysis
    ├── Eagle/
    │   ├── data_analysis/
    │   └── preprocessing/
    └── Kestrel/
        ├── data_analysis/
        └── preprocessing/
```

---

## Installation & Setup

### 1. Clone and Virtual Environment

```bash
git clone <repository-url>
cd drl-hpc-scheduler
python -m venv venv
source venv/bin/activate  
```

### 2. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Optional GPU support for PyTorch

If you have CUDA 12.8 and want GPU acceleration:

```bash
pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
```

Otherwise, the CPU version from `requirements.txt` is usually sufficient.

---

## How to use

### Data

The preprocessed datasets and their corresponding training and test splits are available in the `data/` directory.

The repository includes datasets for the following workloads and configurations:

- Eagle Base
- Eagle Co-allocation
- Kestrel Base
- Kestrel Co-allocation

### Training (PPO Agents)

Trains the agent on the specified environment configuration. Checkpoints are saved to `checkpoints/`.

#### Eagle Base
```bash
python scripts/eagle/3_eagle_base_train.py
```

#### Eagle Co-allocation
```bash
python scripts/eagle/5_eagle_coalloc_train.py
```

#### Kestrel Base
```bash
python scripts/kestrel/11_kestrel_base_train.py
```

#### Kestrel Co-allocation
```bash
python scripts/kestrel/14_kestrel_coalloc_train.py
```

### To analyse the training

The analysis generates diagnostic plots and a CSV file containing the training metrics. It also provides a console summary of convergence and PPO training health. All analysis outputs are saved to a timestamped directory under `results/`.


Eagle: 
```bash
python scripts/eagle/2_eagle_analyse_train.py
```

Kestrel:
```bash
python scripts/kestrel/12_kestrel_analyse_train.py
```

The analysis includes episode returns and lengths, training losses, entropy, value-function explained variance, and policy stability diagnostics.

### Evaluation 

Evaluate the trained PPO agents against the baseline scheduling policies. The output are stored in the `results/` directory with all the logs produced.

#### Eagle Base
```bash
python scripts/eagle/4_eagle_base_evaluation.py
```
#### Eagle Co-allocation
```bash
python scripts/eagle/6_eagle_coalloc_evaluation.py
```

#### Kestrel Base
```bash
python scripts/kestrel/13_kestrel_base_evaluation.py
```
#### Kestrel Co-allocation
```bash
python scripts/kestrel/15_kestrel_coalloc_evaluation.py
```

To run an evaluation with custom parameters, pass the desired arguments to the corresponding script. For example, to evaluate the Eagle Base configuration using 5,000 jobs per episode and 80% warm-up:
```bash
python scripts/eagle/4_eagle_base_evaluation.py --episode-jobs 5000 --warmup 0.8
```

### Cross-workload evaluation

Evaluates the Kestrel-trained agents on the Eagle test workload without retraining. The Eagle test trace is streamed through the unchanged Kestrel environment and policy, so only the job-arrival and resource-request distribution changes, while the cluster model stays fixed. The same baselines are evaluated for comparison, and the results are saved to `results/cross_workload/`.

#### Kestrel Base on Eagle
```bash
python scripts/cross_workload/15_crossworkload_kestrel_on_eagle.py --variant base
```

#### Kestrel Co-allocation on Eagle
```bash
python scripts/cross_workload/15_crossworkload_kestrel_on_eagle.py --variant coalloc
```

By default, each run uses 25 windows (5 periods x 5 windows) of 10,000 jobs with no warm-up. These can be changed with `--episode-jobs`, `--n-periods`, `--windows-per-period` and `--warmup`. The plain Eagle test split is used by default. `--workload eagle_coalloc` streams the Eagle co-allocation split instead, whose 0.45 memory factor is calibrated for Eagle's half slots, so it should be used only as a sanity check.

---
