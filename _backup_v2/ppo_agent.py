import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import config
from environment import (
    copy_state, make_world, apply_allocation, advance_day,
    sample_future_arrivals, sample_exogenous,
)
from symbolic_rules import (
    construct_state_tensor,
    apply_action_mask,
    decode_allocation,
    calculate_chapter5_reward,
)


def abandonment_cost(events):
    """Abandonment penalty, added to the reward only when config.ABANDONMENT_IN_REWARD is set."""
    return events["penalty"] if config.ABANDONMENT_IN_REWARD else 0.0


class MaskedActorCritic(nn.Module):
    """Neural network with Actor Policy Head and Critic Value Head V(S_t)."""
    def __init__(self, state_dim, num_patients=config.MAX_PATIENTS, num_homes=config.NUM_HOMES):
        super(MaskedActorCritic, self).__init__()
        self.num_patients = num_patients
        self.num_actions_per_patient = num_homes + 1

        self.backbone = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU()
        )
        self.actor_head = nn.Linear(128, self.num_patients * self.num_actions_per_patient)
        self.critic_head = nn.Linear(128, 1)

    def forward(self, state, action_mask=None):
        features = self.backbone(state)
        value = self.critic_head(features)
        raw_logits = self.actor_head(features).view(-1, self.num_patients, self.num_actions_per_patient)
        if action_mask is None:
            return raw_logits, value
        dist = torch.distributions.Categorical(logits=apply_action_mask(raw_logits, action_mask))
        return dist, value


class MaskedPPOAgent:
    def __init__(self, state_dim):
        self.policy = MaskedActorCritic(state_dim)

    def act(self, state, step_in_window=0, greedy=True, rng=None):
        """One decision epoch: actor logits -> symbolic capacity-aware decoding."""
        s_t = construct_state_tensor(state, step_in_window)
        with torch.no_grad():
            logits, value = self.policy(s_t)
        actions, masks = decode_allocation(logits[0].numpy(), state, rng=rng, greedy=greedy)
        return actions, masks, s_t, float(value)

    def plan_horizon(self, state, rng, bip_solver=None, horizon=config.LOOKAHEAD_HORIZON):
        """
        PROACTIVE ROLLING-HORIZON LOOKAHEAD at day t:
        1. Build day-1 candidate plans x^t: the greedy actor plan, plans sampled from the
           actor, and (optionally) the myopic BIP plan.
        2. Sample ROLLOUT_SCENARIOS futures for days t..t+H-1 (Poisson arrivals with fresh
           preferences, discharges at rate mu, abandonments at rate theta). The true future
           is never used; all candidates are scored on the same scenarios.
        3. For each candidate: execute it on day t, then follow the greedy actor for the
           remaining H-1 days; score = discounted H-day utility minus abandonment penalties.
        4. Return ONLY the day-1 decisions of the best candidate. The caller executes them,
           advances the real clock by Delta, and calls plan_horizon again the next day.
        """
        candidates = {}
        greedy_plan, _, _, _ = self.act(state, 0, greedy=True)
        candidates["NeSy_greedy"] = greedy_plan
        for i in range(config.ROLLOUT_SAMPLED_CANDIDATES):
            plan, _, _, _ = self.act(state, 0, greedy=False, rng=rng)
            candidates[f"NeSy_sample{i + 1}"] = plan
        if bip_solver is not None and config.INCLUDE_BIP_CANDIDATE:
            candidates["BIP_plan"] = bip_solver.solve(state)[0]

        scenarios = []
        for _ in range(config.ROLLOUT_SCENARIOS):
            sim = copy_state(state)
            sample_future_arrivals(sim, rng, start_day=state["day"] + 1, num_days=horizon)
            scenarios.append((sim, sample_exogenous(rng, horizon)))

        scores = {}
        for name, plan in candidates.items():
            returns = []
            for base_state, exo in scenarios:
                sim = copy_state(base_state)
                total = calculate_chapter5_reward(plan, sim)
                apply_allocation(sim, plan)
                total -= abandonment_cost(advance_day(sim, exo, 0))
                for h in range(1, horizon):
                    a, _, _, _ = self.act(sim, h, greedy=True)
                    r = calculate_chapter5_reward(a, sim)
                    apply_allocation(sim, a)
                    r -= abandonment_cost(advance_day(sim, exo, h))
                    total += (config.GAMMA ** h) * r
                returns.append(total)
            scores[name] = float(np.mean(returns))

        best = max(scores, key=scores.get)
        return candidates[best], {"chosen": best, "scores": scores}


class PPOTrainer:
    """Trains NeSy_RL agent using PPO with Generalized Advantage Estimation (GAE)."""
    def __init__(self, agent, lr=config.LEARNING_RATE, gamma=config.GAMMA, gae_lambda=config.GAE_LAMBDA):
        self.agent = agent
        self.optimizer = optim.Adam(self.agent.policy.parameters(), lr=lr)
        self.gamma = gamma
        self.gae_lambda = gae_lambda

    def collect_episode(self, seed):
        """One LOOKAHEAD_HORIZON-day episode in a freshly sampled world."""
        horizon = config.LOOKAHEAD_HORIZON
        state, exo = make_world(seed, horizon)
        rng = np.random.default_rng(seed + 1)
        traj = {"states": [], "masks": [], "actions": [], "rewards": [], "values": []}

        for h in range(horizon):
            actions, masks, s_t, value = self.agent.act(state, h, greedy=False, rng=rng)
            reward = calculate_chapter5_reward(actions, state)
            apply_allocation(state, actions)
            reward -= abandonment_cost(advance_day(state, exo, h))

            traj["states"].append(s_t)
            traj["masks"].append(torch.from_numpy(masks))
            traj["actions"].append(torch.from_numpy(actions))
            traj["rewards"].append(reward / config.REWARD_SCALE)
            traj["values"].append(value)

        advantages, gae = [], 0.0
        values = traj["values"] + [0.0]
        for t in reversed(range(horizon)):
            delta = traj["rewards"][t] + self.gamma * values[t + 1] - values[t]
            gae = delta + self.gamma * self.gae_lambda * gae
            advantages.insert(0, gae)
        traj["advantages"] = advantages
        traj["returns"] = [a + v for a, v in zip(advantages, traj["values"])]
        return traj

    def train_episodes(self, num_episodes=config.TRAIN_EPISODES):
        print(f"\n[TRAINING]: Training NeSy_RL Agent on {config.LOOKAHEAD_HORIZON}-day windows over {num_episodes} episodes...")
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

                self.optimizer.zero_grad()
                total_loss.backward()
                nn.utils.clip_grad_norm_(self.agent.policy.parameters(), 0.5)
                self.optimizer.step()

            if update % config.LOG_EVERY_UPDATES == 0 or update == num_updates:
                mean_ret = np.mean([sum(tr["rewards"]) * config.REWARD_SCALE for tr in batch])
                print(f"   update {update:3d}/{num_updates} | mean {config.LOOKAHEAD_HORIZON}-day episode utility: {mean_ret:9.1f}")

        print("[TRAINING COMPLETE]: NeSy_RL Policy network successfully trained.")
