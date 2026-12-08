import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import config
from symbolic_rules import (
    construct_state_tensor,
    compute_symbolic_mask, 
    apply_action_mask, 
    calculate_chapter5_reward, 
    process_daily_discharges, 
    step_environment_after_allocation
)

class MaskedActorCritic(nn.Module):
    """Neural network with Actor Policy Head and Critic Value Head V(S_t)."""
    def __init__(self, state_dim, num_patients=config.NUM_PATIENTS, num_homes=config.NUM_HOMES):
        super(MaskedActorCritic, self).__init__()
        self.num_patients = num_patients
        self.num_homes = num_homes
        self.num_actions_per_patient = num_homes + 1

        self.backbone = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU()
        )
        self.actor_head = nn.Linear(128, self.num_patients * self.num_actions_per_patient)
        self.critic_head = nn.Linear(128, 1)

    def forward(self, state, action_mask=None):
        features = self.backbone(state)
        value = self.critic_head(features)
        
        raw_logits = self.actor_head(features).view(-1, self.num_patients, self.num_actions_per_patient)
        
        if action_mask is not None:
            masked_logits = apply_action_mask(raw_logits, action_mask)
        else:
            masked_logits = raw_logits
            
        dist = torch.distributions.Categorical(logits=masked_logits)
        return dist, value


class PPOTrainer:
    """Trains NeSy_RL agent using PPO with Generalized Advantage Estimation (GAE)."""
    def __init__(self, agent, lr=config.LEARNING_RATE, gamma=config.GAMMA, gae_lambda=config.GAE_LAMBDA):
        self.agent = agent
        self.optimizer = optim.Adam(self.agent.policy.parameters(), lr=lr)
        self.gamma = gamma
        self.gae_lambda = gae_lambda

    def train_episodes(self, num_episodes=config.TRAIN_EPISODES):
        print(f"\n[TRAINING]: Training NeSy_RL Agent with Temporal Lookahead Features over {num_episodes} episodes...")
        
        for episode in range(1, num_episodes + 1):
            wait_times = config.INIT_PATIENT_WAIT_TIMES.clone()
            locations = config.INIT_PATIENT_LOCATIONS.clone()
            capacities = config.INIT_BED_CAPACITIES.clone()
            stay_durations = config.INIT_PATIENT_STAY_DURATIONS.clone()

            states, masks, actions_list, rewards, values, log_probs = [], [], [], [], [], []

            with torch.no_grad():
                for day in range(config.SIMULATION_DAYS):
                    locations, capacities, stay_durations, _ = process_daily_discharges(
                        locations, capacities, stay_durations
                    )

                    s_t = construct_state_tensor(wait_times, locations, config.INIT_PATIENT_PREFERENCES, capacities)
                    mask = compute_symbolic_mask(config.NUM_PATIENTS, config.NUM_HOMES, capacities, locations).unsqueeze(0)

                    dist, val = self.agent.policy(s_t, mask)
                    actions = dist.sample()
                    log_prob = dist.log_prob(actions).sum(dim=-1)

                    step_reward = calculate_chapter5_reward(actions.squeeze(0), wait_times, locations, config.INIT_PATIENT_PREFERENCES)
                    
                    wait_times, locations, capacities, abandonments, penalty, stay_durations = step_environment_after_allocation(
                        actions.squeeze(0).numpy(), wait_times, locations, capacities, stay_durations
                    )
                    net_reward = step_reward - penalty

                    states.append(s_t)
                    masks.append(mask)
                    actions_list.append(actions)
                    rewards.append(net_reward)
                    values.append(val)
                    log_probs.append(log_prob)

            returns = []
            discounted_sum = 0.0
            for r in reversed(rewards):
                discounted_sum = r + self.gamma * discounted_sum
                returns.insert(0, discounted_sum)

            returns = torch.tensor(returns, dtype=torch.float32).unsqueeze(1)
            values_tensor = torch.cat(values, dim=0)
            
            advantages = returns - values_tensor
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

            states_tensor = torch.cat(states, dim=0)
            masks_tensor = torch.cat(masks, dim=0)
            actions_tensor = torch.cat(actions_list, dim=0)
            old_log_probs = torch.cat(log_probs, dim=0).detach()

            for _ in range(config.PPO_EPOCHS):
                dist, new_values = self.agent.policy(states_tensor, masks_tensor)
                new_log_probs = dist.log_prob(actions_tensor).sum(dim=-1, keepdim=True)

                ratios = torch.exp(new_log_probs - old_log_probs.unsqueeze(-1))
                surr1 = ratios * advantages
                surr2 = torch.clamp(ratios, 1.0 - config.CLIP_EPSILON, 1.0 + config.CLIP_EPSILON) * advantages

                actor_loss = -torch.min(surr1, surr2).mean()
                critic_loss = F.mse_loss(new_values, returns)
                total_loss = actor_loss + 0.5 * critic_loss

                self.optimizer.zero_grad()
                total_loss.backward()
                self.optimizer.step()

        print("[TRAINING COMPLETE]: NeSy_RL Policy network successfully trained.")


class MaskedPPOAgent:
    def __init__(self, state_dim, num_patients=config.NUM_PATIENTS, num_homes=config.NUM_HOMES):
        self.policy = MaskedActorCritic(state_dim, num_patients, num_homes)

    def plan_horizon(self, current_state_tuple, horizon=config.LOOKAHEAD_HORIZON):
        """
        PROACTIVE MPC LOOKAHEAD:
        Simulates forward 'horizon' (7) consecutive days starting from current_state_tuple,
        and returns the full sequence of proactive decisions [plan_day_0, plan_day_1, ..., plan_day_6].
        """
        wait_times, locations, capacities, stay_durations = [tensor.clone() for tensor in current_state_tuple]
        proactive_plan = []

        with torch.no_grad():
            for h in range(horizon):
                # 1. Start-of-day discharges within simulated horizon
                sim_locs, sim_caps, sim_stays, _ = process_daily_discharges(locations, capacities, stay_durations)
                
                # 2. Construct state tensor including temporal features
                s_t = construct_state_tensor(wait_times, sim_locs, config.INIT_PATIENT_PREFERENCES, sim_caps)
                mask = compute_symbolic_mask(config.NUM_PATIENTS, config.NUM_HOMES, sim_caps, sim_locs).unsqueeze(0)

                # 3. Policy decision for horizon step h
                dist, _ = self.policy(s_t, mask)
                actions = torch.argmax(dist.probs, dim=-1).squeeze(0).numpy()
                proactive_plan.append(actions.copy())

                # 4. Advance simulated state to next step in planning horizon
                wait_times, locations, capacities, _, _, stay_durations = step_environment_after_allocation(
                    actions, wait_times, sim_locs, sim_caps, sim_stays
                )

        return proactive_plan