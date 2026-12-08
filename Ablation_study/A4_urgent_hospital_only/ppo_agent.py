import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import config
from environment import (
    WAITING, copy_state, make_world, apply_allocation, advance_day,
    sample_future_arrivals, sample_exogenous, preferred_home, capacities, expected_discharges,
    typed_capacities, compatible_capacities, expected_discharges_typed, temporary_mask, resample_hidden,
)
from symbolic_rules import (
    PATIENT_FEATS, HOME_FEATS, GLOBAL_FEATS, NUM_URGENCY,
    construct_state_tensor,
    split_state_tensor,
    apply_action_mask,
    decode_allocation,
    calculate_chapter5_reward,
    utility_function,
)

# Column layout of the patient block (see construct_state_tensor)
_P0 = 4 + NUM_URGENCY
PREF_SLICE = slice(_P0, _P0 + config.NUM_HOMES)                            # g_pn / 100
PREFERRED_SLICE = slice(_P0 + config.NUM_HOMES, _P0 + 2 * config.NUM_HOMES)  # 1{n = n*_p}
LOC_SLICE = slice(_P0 + 2 * config.NUM_HOMES + 1, _P0 + 3 * config.NUM_HOMES + 1)  # 1{n = l_p}, homes 1..N


def abandonment_cost(events):
    """Abandonment penalty, added to the reward only when config.ABANDONMENT_IN_REWARD is set."""
    return events["penalty"] if config.ABANDONMENT_IN_REWARD else 0.0


class MaskedActorCritic(nn.Module):
    """
    Pair-scoring actor-critic. Every (patient p, home n) logit is produced by the SAME small
    network from [patient embedding, home embedding, g_pn, 1{n = n*_p}, 1{n = l_p}], so the policy
    generalises across patients and homes. The "keep waiting" logit comes from the patient
    embedding alone. The critic V(S_t) has its OWN patient encoder (pooled with home and global
    features), so fitting long-run bootstrapped values does not disturb the actor's features.
    """
    def __init__(self, hidden=64):
        super().__init__()
        N = config.NUM_HOMES
        self.patient_enc = nn.Sequential(
            nn.Linear(PATIENT_FEATS + GLOBAL_FEATS, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.home_enc = nn.Sequential(nn.Linear(HOME_FEATS, 32), nn.ReLU())
        self.pair_head = nn.Sequential(nn.Linear(hidden + 32 + 3, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.wait_head = nn.Linear(hidden, 1)
        self.critic_patient_enc = nn.Sequential(
            nn.Linear(PATIENT_FEATS + GLOBAL_FEATS, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.critic = nn.Sequential(
            nn.Linear(2 * hidden + N * HOME_FEATS + GLOBAL_FEATS, 128), nn.ReLU(), nn.Linear(128, 1),
        )

    def forward(self, state, action_mask=None):
        patients, homes, glob = split_state_tensor(state)
        Bsz, P, _ = patients.shape
        N = homes.shape[1]

        patient_in = torch.cat([patients, glob[:, None, :].expand(-1, P, -1)], dim=-1)
        x = self.patient_enc(patient_in)
        h = self.home_enc(homes)
        pair_in = torch.cat([
            x[:, :, None, :].expand(-1, -1, N, -1),
            h[:, None, :, :].expand(-1, P, -1, -1),
            patients[:, :, PREF_SLICE, None],
            patients[:, :, PREFERRED_SLICE, None],
            patients[:, :, LOC_SLICE, None],
        ], dim=-1)
        home_logits = self.pair_head(pair_in).squeeze(-1)
        logits = torch.cat([self.wait_head(x), home_logits], dim=-1)

        xc = self.critic_patient_enc(patient_in)
        active = patients[:, :, :2].sum(-1, keepdim=True)
        pooled_mean = (xc * active).sum(1) / active.sum(1).clamp(min=1.0)
        pooled_sum = (xc * active).sum(1) / P
        value = self.critic(torch.cat([pooled_mean, pooled_sum, homes.flatten(1), glob], dim=-1))

        if action_mask is None:
            return logits, value
        return torch.distributions.Categorical(logits=apply_action_mask(logits, action_mask)), value


def deferral_candidate(state, bip_solver):
    """
    Symbolic proactive rule: a waiting patient whom the BIP sends to a non-preferred home n
    (a temporary placement) is instead kept waiting when a COMPATIBLE bed at the preferred home
    n* is EXPECTED soon enough:
        r_p   = patients ahead of p for a bed of p's care type at n*: temporary residents
                waiting to transfer there (they have priority) + waiting patients ranked higher
        need  = r_p + 1 - (free compatible beds at n*)
        d_hat = first day h <= H with E[compatible beds freed at n* within h days] >= need
                (planned rehabilitation ends + elapsed-stay discharge risk)
        defer if d_hat <= H  and  (c_k - 0.1 - c_temp) * d_hat < K_temp
    (K_temp = EARLY_TRANSFER_COST if d_hat <= EARLY_TRANSFER_WINDOW_DAYS, else TEMP_TRANSFER_COST:
    a temporary resident who gets the preferred bed that soon would pay the smaller transfer cost)
    i.e. waiting costs less than "temporary bed now, transfer later". The BIP is then re-solved
    with those patients forced to wait, so today's bed goes to someone else.
    """
    bip_plan, _ = bip_solver.solve(state)
    n_star_all = preferred_home(state)
    u = utility_function(state)
    typed = typed_capacities(state)
    horizon = config.LOOKAHEAD_HORIZON
    freed = np.stack([expected_discharges_typed(state, h) for h in range(1, horizon + 1)])  # (H, N, 3)
    waiting = np.flatnonzero(state["status"] == WAITING)
    temp = np.flatnonzero(temporary_mask(state))
    care_all = state["care"]

    deferred = []
    for p in waiting[bip_plan[waiting] != 0]:
        n, n_star, care = int(bip_plan[p]), int(n_star_all[p]), int(care_all[p])
        if n_star == n:
            continue
        rivals = waiting[(n_star_all[waiting] == n_star) & (care_all[waiting] == care)]
        ahead = int((u[rivals, n_star] > u[p, n_star]).sum())
        ahead += int(((n_star_all[temp] == n_star) & (care_all[temp] == care)).sum())
        need = ahead + 1 - compatible_capacities(typed, care)[n_star - 1]
        expected = freed[:, n_star - 1, care] + freed[:, n_star - 1, config.BED_FLEX]
        hit = np.flatnonzero(expected >= need)
        d_hat = 0.0 if need <= 0 else (float(hit[0] + 1) if len(hit) else np.inf)
        c_k = config.URGENCY_WAITING_COST[state["urgency"][p]]
        k_temp = config.EARLY_TRANSFER_COST if d_hat <= config.EARLY_TRANSFER_WINDOW_DAYS else config.TEMP_TRANSFER_COST
        if d_hat <= config.LOOKAHEAD_HORIZON and \
                (c_k - config.WAIT_UTILITY_WEIGHT - config.TEMPORARY_DAILY_COST_PER_URGENCY[state["urgency"][p]]) * d_hat < k_temp:
            deferred.append(p)
    if not deferred:
        return None
    plan, _ = bip_solver.solve(state, force_wait=deferred)
    return plan


def reserve_candidate(state, bip_solver):
    """
    Symbolic proactive rule: do not fill today's free beds with low-urgency patients
    who would only be placed TEMPORARILY (their preferred home is full). Those beds stay
    reserved for patients who prefer that home (arriving soon, or freed up by transfers);
    high-urgency patients may still take a temporary bed. Returns None if identical to BIP.
    """
    high = config.URGENCY_LEVELS.index("high")
    waiting = state["status"] == WAITING
    no_temp = np.flatnonzero(waiting & (state["urgency"] != high))
    plan, _ = bip_solver.solve(state, forbid_temporary=no_temp)
    return plan


def flex_reserve_candidate(state, bip_solver):
    """
    Symbolic proactive rule (bed types): somatic patients may not take FLEXIBLE beds today, so
    the flexible beds stay available for psychogeriatric patients, whose dedicated beds are
    scarcer. Returns None if the BIP plan uses no flexible bed for a somatic patient.
    """
    if not config.ENABLE_BED_TYPES:   # point 1 off: no dedicated beds, nothing to reserve
        return None
    return bip_solver.solve(state, reserve_flex=True)[0]


def hold_bed_candidate(state, bip_solver):
    """
    Symbolic proactive rule (urgent arrivals, point 4): if no high-urgency patient is left
    waiting by the BIP plan, keep one free bed empty today in the home with the most free beds,
    for a high-urgency patient who may arrive tomorrow (expected lambda * 0.2 = 0.64 per day),
    since an urgent patient waiting costs 25 per day.
    """
    high = config.URGENCY_LEVELS.index("high")
    plan, _ = bip_solver.solve(state)
    waiting = state["status"] == WAITING
    if (waiting & (state["urgency"] == high) & (plan == 0)).any():
        return None
    caps = capacities(state)
    if caps.sum() == 0:
        return None
    hold = np.zeros(config.NUM_HOMES, dtype=np.int64)
    hold[int(np.argmax(caps))] = 1
    return bip_solver.solve(state, hold=hold)[0]


class MaskedPPOAgent:
    def __init__(self, state_dim=None):
        self.policy = MaskedActorCritic()

    def act(self, state, greedy=True, rng=None):
        """One decision epoch: actor logits -> symbolic capacity-aware decoding."""
        s_t = construct_state_tensor(state)
        with torch.no_grad():
            logits, value = self.policy(s_t)
        actions, masks = decode_allocation(logits[0].numpy(), state, rng=rng, greedy=greedy)
        return actions, masks, s_t, float(value)

    def plan_horizon(self, state, rng, bip_solver=None, horizon=config.LOOKAHEAD_HORIZON):
        """
        PROACTIVE ROLLING-HORIZON LOOKAHEAD at day t:
        1. Build day-1 candidate plans x^t: the greedy actor plan, plans sampled from the
           actor, the myopic BIP plan, and two symbolic plans (defer for the preferred home;
           reserve beds instead of filling them with low-urgency temporary patients).
        2. Sample ROLLOUT_SCENARIOS futures for days t..t+H-1 purely from the KNOWN RATES:
           arrivals ~ Poisson(lambda) per day with preferred home ~ pi and urgency ~ class mix,
           each occupied bed of home n discharged with prob 1 - e^(-mu_n) per day, waiting
           patients abandon with prob 1 - e^(-theta(w)), rising with their waiting time w. No discharge is known in advance and the
           true future is never used. All candidates are scored on the same scenarios.
        3. For each candidate: execute it on day t, then follow the base policy
           (ROLLOUT_BASE_POLICY) for the remaining H-1 days; score = discounted H-day reward.
        4. Keep the BIP plan unless the best candidate's paired mean gain over it exceeds
           ROLLOUT_MIN_Z standard errors. Return ONLY the day-1 decisions; the caller executes
           them, advances the real clock by Delta, and calls plan_horizon again the next day.
        """
        candidates = {}

        def add(name, plan):
            if plan is not None and not any(np.array_equal(plan, p) for p in candidates.values()):
                candidates[name] = plan

        if bip_solver is not None and config.INCLUDE_BIP_CANDIDATE:
            add("BIP_plan", bip_solver.solve(state)[0])
        add("NeSy_greedy", self.act(state, greedy=True)[0])
        for i in range(config.ROLLOUT_SAMPLED_CANDIDATES):
            add(f"NeSy_sample{i + 1}", self.act(state, greedy=False, rng=rng)[0])
        if bip_solver is not None and config.INCLUDE_DEFERRAL_CANDIDATE:
            add("Symbolic_defer", deferral_candidate(state, bip_solver))
            add("Symbolic_reserve", reserve_candidate(state, bip_solver))
            add("Symbolic_flex", flex_reserve_candidate(state, bip_solver))
            add("Symbolic_hold", hold_bed_candidate(state, bip_solver))

        scenarios = []
        for _ in range(config.ROLLOUT_SCENARIOS):
            sim = copy_state(state)
            resample_hidden(sim, rng)   # long-term discharge days and future stay lengths are unknown
            sample_future_arrivals(sim, rng, start_day=state["day"] + 1, num_days=horizon)
            scenarios.append((sim, sample_exogenous(rng, horizon)))

        use_bip_base = config.ROLLOUT_BASE_POLICY == "bip" and bip_solver is not None
        returns = {}
        for name, plan in candidates.items():
            values = []
            for base_state, exo in scenarios:
                sim = copy_state(base_state)
                total = calculate_chapter5_reward(plan, sim)
                apply_allocation(sim, plan)
                total -= abandonment_cost(advance_day(sim, exo, 0))
                for h in range(1, horizon):
                    a = bip_solver.solve(sim)[0] if use_bip_base else self.act(sim, greedy=True)[0]
                    r = calculate_chapter5_reward(a, sim)
                    apply_allocation(sim, a)
                    r -= abandonment_cost(advance_day(sim, exo, h))
                    total += (config.GAMMA ** h) * r
                values.append(total)
            returns[name] = np.asarray(values)

        scores = {name: float(v.mean()) for name, v in returns.items()}
        best = max(scores, key=scores.get)
        if "BIP_plan" in returns and best != "BIP_plan":
            diff = returns[best] - returns["BIP_plan"]
            se = diff.std(ddof=1) / np.sqrt(len(diff)) if len(diff) > 1 else 0.0
            if diff.mean() <= config.ROLLOUT_MIN_Z * se:
                best = "BIP_plan"
        return candidates[best], {"chosen": best, "scores": scores, "candidates": candidates,
                                  "num_scenarios": len(scenarios)}


def start_state(seed, days):
    """
    A world for a training/validation rollout of `days` days. The rollout starts after
    0..TRAIN_WARMUP_MAX_DAYS warm-up days run by the BIP, so the agent also sees later-day
    situations (temporary residents, shorter queues) and not only the day-1 snapshot.
    Returns (state, exo, offset) where exo[offset + d] drives rollout day d.
    """
    warmup = int(np.random.default_rng(seed).integers(0, config.TRAIN_WARMUP_MAX_DAYS + 1))
    state, exo = make_world(seed, warmup + days)
    solver = _warmup_solver()
    for d in range(warmup):
        a = solver.solve(state)[0]
        apply_allocation(state, a)
        advance_day(state, exo, d)
    return state, exo, warmup


_SOLVER = None


def _warmup_solver():
    global _SOLVER
    if _SOLVER is None:
        from bip_solver import MyopicBIPSolver
        _SOLVER = MyopicBIPSolver()
    return _SOLVER


def run_window(policy_fn, seed, days=config.TRAIN_EPISODE_DAYS):
    """Total reward of a policy over `days` days on world `seed` (policy_fn(state) -> actions)."""
    state, exo, offset = start_state(seed, days)
    total = 0.0
    for d in range(days):
        a = policy_fn(state)
        total += calculate_chapter5_reward(a, state)
        apply_allocation(state, a)
        total -= abandonment_cost(advance_day(state, exo, offset + d))
    return total


class PPOTrainer:
    """
    Trains the NeSy_RL agent in two stages:
    1. Behaviour cloning warm start: the actor imitates the BIP allocations (under the same
       sequential symbolic masks).
    2. PPO with GAE on TRAIN_EPISODE_DAYS-day rollouts of the CONTINUING waiting-list process:
       the rollout is truncated, not terminated, so the last step bootstraps from V(s_T)
       instead of assuming the world ends. The checkpoint whose greedy policy scores best on
       held-out validation worlds is kept.
    """
    VALIDATION_SEEDS = list(range(900_000, 900_008))

    def __init__(self, agent, bip_solver, gamma=config.GAMMA, gae_lambda=config.GAE_LAMBDA):
        self.agent = agent
        self.bip_solver = bip_solver
        self.gamma = gamma
        self.gae_lambda = gae_lambda

    def validate(self):
        return float(np.mean([run_window(lambda s: self.agent.act(s, greedy=True)[0], seed)
                              for seed in self.VALIDATION_SEEDS]))

    def behaviour_cloning(self, num_episodes=config.BC_EPISODES, epochs=config.BC_EPOCHS):
        print(f"\n[WARM START]: Behaviour cloning from the BIP on {num_episodes} rollouts...")
        states, masks, actions = [], [], []
        for i in range(num_episodes):
            state, exo, offset = start_state(500_000 + i, config.TRAIN_EPISODE_DAYS)
            for d in range(config.TRAIN_EPISODE_DAYS):
                a, _ = self.bip_solver.solve(state)
                _, m = decode_allocation(None, state, forced_actions=a)
                states.append(construct_state_tensor(state))
                masks.append(torch.from_numpy(m))
                actions.append(torch.from_numpy(a))
                apply_allocation(state, a)
                advance_day(state, exo, offset + d)
        states, masks, actions = torch.cat(states), torch.stack(masks), torch.stack(actions)

        optimizer = optim.Adam(self.agent.policy.parameters(), lr=config.BC_LEARNING_RATE)
        for epoch in range(1, epochs + 1):
            perm = torch.randperm(states.shape[0])
            epoch_nll, batches = 0.0, 0
            for idx in perm.split(64):
                dist, _ = self.agent.policy(states[idx], masks[idx])
                nll = -dist.log_prob(actions[idx]).sum(-1).mean()
                optimizer.zero_grad()
                nll.backward()
                nn.utils.clip_grad_norm_(self.agent.policy.parameters(), 1.0)
                optimizer.step()
                epoch_nll += nll.item()
                batches += 1
            if epoch % 10 == 0 or epoch == epochs:
                print(f"   epoch {epoch:3d}/{epochs} | mean imitation NLL per day: {epoch_nll / batches:7.3f}"
                      f" | validation greedy: {self.validate():8.1f}")

    def collect_episode(self, seed):
        """One TRAIN_EPISODE_DAYS-day rollout, truncated with a value bootstrap."""
        days = config.TRAIN_EPISODE_DAYS
        state, exo, offset = start_state(seed, days)
        rng = np.random.default_rng(seed + 1)
        traj = {"states": [], "masks": [], "actions": [], "rewards": [], "values": [], "raw_return": 0.0}

        # BIP on the same start state and the same random events (common random numbers)
        baseline = [0.0] * days
        if config.PPO_BIP_BASELINE:
            bip_state = copy_state(state)
            for d in range(days):
                a = self.bip_solver.solve(bip_state)[0]
                r = calculate_chapter5_reward(a, bip_state)
                apply_allocation(bip_state, a)
                baseline[d] = r - abandonment_cost(advance_day(bip_state, exo, offset + d))

        for d in range(days):
            actions, masks, s_t, value = self.agent.act(state, greedy=False, rng=rng)
            reward = calculate_chapter5_reward(actions, state)
            apply_allocation(state, actions)
            reward -= abandonment_cost(advance_day(state, exo, offset + d))

            traj["states"].append(s_t)
            traj["masks"].append(torch.from_numpy(masks))
            traj["actions"].append(torch.from_numpy(actions))
            traj["raw_return"] += reward
            traj["rewards"].append((reward - baseline[d]) / config.REWARD_SCALE)
            traj["values"].append(value)

        # Truncation is not termination: the waiting list continues after day T, so the
        # tail of the return is estimated by the critic, V(s_T), rather than set to 0.
        with torch.no_grad():
            _, v_last = self.agent.policy(construct_state_tensor(state))
        values = traj["values"] + [float(v_last)]

        advantages, gae = [], 0.0
        for t in reversed(range(days)):
            delta = traj["rewards"][t] + self.gamma * values[t + 1] - values[t]
            gae = delta + self.gamma * self.gae_lambda * gae
            advantages.insert(0, gae)
        traj["advantages"] = advantages
        traj["returns"] = [a + v for a, v in zip(advantages, traj["values"])]
        return traj

    def train_episodes(self, num_episodes=config.TRAIN_EPISODES):
        days = config.TRAIN_EPISODE_DAYS
        bip_val = float(np.mean([run_window(lambda s: self.bip_solver.solve(s)[0], seed)
                                 for seed in self.VALIDATION_SEEDS]))
        self.behaviour_cloning()
        best_val = self.validate()
        best_weights = copy.deepcopy(self.agent.policy.state_dict())
        print(f"   validation {days}-day reward | BIP: {bip_val:8.1f} | NeSy greedy after warm start: {best_val:8.1f}")

        print(f"\n[TRAINING]: PPO on {days}-day rollouts (value-bootstrapped, continuing task) over {num_episodes} rollouts...")
        optimizer = optim.Adam(self.agent.policy.parameters(), lr=config.PPO_LEARNING_RATE)
        num_updates = max(1, num_episodes // config.EPISODES_PER_UPDATE)

        for update in range(1, num_updates + 1):
            batch = [self.collect_episode(seed=10_000 + update * 100 + i)
                     for i in range(config.EPISODES_PER_UPDATE)]

            states = torch.cat([s for tr in batch for s in tr["states"]])
            masks = torch.stack([m for tr in batch for m in tr["masks"]])
            actions = torch.stack([a for tr in batch for a in tr["actions"]])
            returns = torch.tensor([r for tr in batch for r in tr["returns"]], dtype=torch.float32).unsqueeze(1)
            advantages = torch.tensor([a for tr in batch for a in tr["advantages"]], dtype=torch.float32)
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

            with torch.no_grad():
                dist, _ = self.agent.policy(states, masks)
                old_log_probs = dist.log_prob(actions).sum(dim=-1)

            for _ in range(config.PPO_EPOCHS):
                dist, new_values = self.agent.policy(states, masks)
                new_log_probs = dist.log_prob(actions).sum(dim=-1)

                ratios = torch.exp(new_log_probs - old_log_probs)
                surr1 = ratios * advantages
                surr2 = torch.clamp(ratios, 1.0 - config.CLIP_EPSILON, 1.0 + config.CLIP_EPSILON) * advantages

                actor_loss = -torch.min(surr1, surr2).mean()
                critic_loss = F.mse_loss(new_values, returns)
                entropy = dist.entropy().sum(dim=-1).mean()
                total_loss = actor_loss + 0.5 * critic_loss - config.ENTROPY_COEF * entropy

                optimizer.zero_grad()
                total_loss.backward()
                nn.utils.clip_grad_norm_(self.agent.policy.parameters(), 0.5)
                optimizer.step()

            if update % config.LOG_EVERY_UPDATES == 0 or update == num_updates:
                val = self.validate()
                mean_ret = np.mean([tr["raw_return"] for tr in batch])
                mean_gap = np.mean([sum(tr["rewards"]) * config.REWARD_SCALE for tr in batch])
                marker = ""
                if val > best_val:
                    best_val, best_weights, marker = val, copy.deepcopy(self.agent.policy.state_dict()), "  *best"
                print(f"   update {update:4d}/{num_updates} | sampled episode reward: {mean_ret:8.1f}"
                      f" (vs BIP same world: {mean_gap:+7.1f})"
                      f" | validation greedy: {val:8.1f} (BIP {bip_val:8.1f}){marker}")

        self.agent.policy.load_state_dict(best_weights)
        print(f"[TRAINING COMPLETE]: kept best checkpoint (validation {best_val:.1f} vs BIP {bip_val:.1f}).")
