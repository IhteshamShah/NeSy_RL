# Neurosymbolic Masked PPO for Long-Term Care Nursing Home Allocation

A modular Python framework benchmarking a **Proactive Neurosymbolic Masked PPO** agent against Chapter 5's **Myopic Rolling-Horizon Binary Integer Program (BIP)** baseline for managing long-term care (LTC) nursing home waiting lists.

---

## 📌 Project Architecture & Module Responsibilities ("Who Does What?")

The codebase is structured into 5 decoupled Python modules:
### Module Breakdown

| Module | Responsible Class / Function | Inputs | Outputs | Description ("What It Does") |
| :--- | :--- | :--- | :--- | :--- |
| **`config.py`** | *Global Configuration Variables* | System parameters, arrival/discharge rates | Environment Tensors & Hyperparameters | Acts as the **single source of truth**. Defines queue size ($P$), nursing homes ($N$), bed capacities ($c_n$), arrival rate ($\lambda$), discharge rate ($\mu$), abandonment rate ($\theta$), penalty constants ($K, \text{Abandonment}$), and PPO hyperparameters. |
| **`symbolic_rules.py`** | `compute_symbolic_mask()` | $P, N, c_n, l_p$ | Binary Mask Tensor $(P \times (N+1))$ | **Symbolic Logic Layer.** Enforces Chapter 5 domain constraints (capacity limits and non-returnability) by constructing a $0/1$ decision mask. |
| | `apply_action_mask()` | Raw Logits, Mask | Masked Logits | Overrides invalid move logits with $-\infty$ ($-1\times 10^9$) prior to Softmax, guaranteeing zero selection probability. |
| | `calculate_chapter5_reward()` | Actions $A_t$, Wait Times $w_p$, Locations $l_p$, Preferences $g_{pn}$ | Aggregate Reward $R_t$ | Evaluates immediate step utility following Chapter 5's piecewise equations. |
| | `step_environment()` | Actions $A_t$, Wait Times $w_p$, Locations $l_p$, Capacities $c_n$ | Updated State ($w_p, l_p, c_n$), Abandonment Count & Penalties | Simulates 1-day state transitions, increments waiting times, updates available beds, and evaluates stochastic patient queue abandonments. |
| **`bip_solver.py`** | `MyopicBIPSolver.solve()` | $w_p, l_p, g_{pn}, c_n$ | Allocation Matrix $A_t^{\text{BIP}}$, Immediate Reward $R_t$ | **Chapter 5 Baseline Solver.** Formulates and solves a single-period Mixed Integer Linear Program (MILP) using SciPy to maximize immediate step utility without accounting for future arrivals or queue dynamics. |
| **`ppo_agent.py`** | `MaskedActorCritic` | Flattened State $S_t$, Action Mask | Categorical Action Distribution, State-Value $V_\phi(S_t)$ | **Neural Network Backbone.** Shared 2-layer MLP backbone feeding an Actor head mapping state to $(P \times (N+1))$ allocation logits and a Critic head estimating expected discounted future rewards. |
| | `PPOTrainer.train_episodes()` | Environment Trajectories, Rewards | Optimized Neural Weights | Runs multi-episode PPO rollouts, computes Generalized Advantage Estimation (GAE) signals, and updates policy/critic parameters using clipped surrogate loss. |
| | `PPOTester.test_horizon()` | Trained Agent, State $S_t$ | Actions $A_t^{\text{PPO}}$, Horizon Return, Abandonments | Evaluates the trained PPO agent deterministically over the 7-day operational horizon. |
| **`main.py`** | `main()` | `config.py` settings | Benchmark Comparison Table & Policy Divergence Logs | **Master Execution Pipeline.** Orchestrates model initialization, agent training via `PPOTrainer`, evaluation of both BIP and PPO solvers, patient allocation tracking, and comparative summary reporting. |

---

## ⚙️ Mathematical Overview

### 1. Symbolic Action Masking
Raw logits from the Actor head are constrained via:
$$\text{MaskedLogits}_{p,n} = \begin{cases} \text{Logits}_{p,n} & \text{if } m_{p,n} = 1 \\ -\infty & \text{if } m_{p,n} = 0 \end{cases}$$
where $m_{p,n} = 0$ if bed capacity $c_n \le 0$ (Rule 1) or if patient $p$ is already in a facility and attempts to return home ($n=0$, Rule 2).

### 2. Piecewise System Utility Reward (Chapter 5)
$$u_{pn}(l_p, w_p) = \begin{cases} 0 & \text{if } n = l_p \quad \text{(Stay put)} \\ g_{pn} + 0.1 w_p & \text{if } l_p = 0, n \neq 0 \quad \text{(Home to facility)} \\ g_{pn} - g_{p,l_p} - K & \text{if } l_p \neq 0, n \neq 0, n \neq l_p \quad \text{(Facility transfer)} \end{cases}$$

---

## 🚀 Quickstart & Execution

### 1. Prerequisites & Dependencies
Ensure Python 3.8+ is installed along with PyTorch, SciPy, and NumPy:
```bash
pip install torch scipy numpy