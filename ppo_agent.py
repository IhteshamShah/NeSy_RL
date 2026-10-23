import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import config
from symbolic_rules import compute_symbolic_mask, apply_action_mask, calculate_chapter5_reward, step_environment

# =====================================================================
# 1. MASKED ACTOR-CRITIC NEURAL NETWORK
# =====================================================================
class MaskedActorCritic(nn.Module):
    """
    Neural architecture containing the Actor Head (Policy Matrix Output)
    and Critic Head (State-Value Estimate V(S_t)).
    """
    def __init__(self, state_dim, num_patients=config.NUM_PATIENTS, num_homes=config.NUM_HOMES):
        super(MaskedActorCritic, self).__init__()
        self.num_patients = num_patients
        self.num_homes = num_homes
        self.num_actions_per_patient = num_homes + 1  # Home (0) + Facilities (1..N)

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


# =====================================================================
# 2. PPO TRAINER CLASS (FIXED BACKWARD PASS COMPUTATION GRAPH)
# =====================================================================
class PPOTrainer:
    """
    Manages the training loop for the Masked PPO Agent over multiple episodes.
    Computes GAE advantage signals and updates neural weights without graph reuse errors.
    """
    def __init__(self, agent, lr=config.LEARNING_RATE, gamma=config.GAMMA, gae_lambda=config.GAE_LAMBDA):
        self.agent = agent
        self.optimizer = optim.Adam(self.agent.policy.parameters(), lr=lr)
        self.gamma = gamma
        self.gae_lambda = gae_lambda

    def train_episodes(self, num_episodes=config.TRAIN_EPISODES):
        print(f"\n[TRAINING]: Training Masked PPO Agent over {num_episodes} episodes...")
        
        for episode in range(1, num_episodes + 1):
            wait_times = config.INIT_PATIENT_WAIT_TIMES.clone()
            locations = config.INIT_PATIENT_LOCATIONS.clone()
            capacities = config.INIT_BED_CAPACITIES.clone()

            states, masks, actions_list, rewards, values, log_probs = [], [], [], [], [], []

            # 1. Episode Trajectory Rollout (No Gradients Tracked During Sampling)
            with torch.no_grad():
                for day in range(config.SIMULATION_DAYS):
                    state_comp = [wait_times, locations.float(), config.INIT_PATIENT_PREFERENCES.flatten(), capacities]
                    s_t = torch.cat(state_comp).unsqueeze(0)
                    mask = compute_symbolic_mask(config.NUM_PATIENTS, config.NUM_HOMES, capacities, locations).unsqueeze(0)

                    dist, val = self.agent.policy(s_t, mask)
                    actions = dist.sample()
                    log_prob = dist.log_prob(actions).sum(dim=-1)

                    step_reward = calculate_chapter5_reward(actions.squeeze(0), wait_times, locations, config.INIT_PATIENT_PREFERENCES)
                    
                    wait_times, locations, capacities, abandonments, penalty = step_environment(
                        actions.squeeze(0).numpy(), wait_times, locations, capacities
                    )
                    net_reward = step_reward - penalty

                    states.append(s_t)
                    masks.append(mask)
                    actions_list.append(actions)
                    rewards.append(net_reward)
                    values.append(val)
                    log_probs.append(log_prob)

            # 2. Compute Target Returns & GAE Advantages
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

            # 3. PPO Optimization Epochs (Fresh Forward Pass Each Epoch)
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
                total_loss.backward()  # Clean backward pass without graph collision
                self.optimizer.step()

        print("[TRAINING COMPLETE]: Neural network weights successfully trained.")


# =====================================================================
# 3. PPO TESTER CLASS
# =====================================================================
class PPOTester:
    """
    Evaluates a trained Masked PPO Agent over the 7-day operational horizon.
    """
    def __init__(self, agent):
        self.agent = agent

    def test_horizon(self):
        wait_times = config.INIT_PATIENT_WAIT_TIMES.clone()
        locations = config.INIT_PATIENT_LOCATIONS.clone()
        capacities = config.INIT_BED_CAPACITIES.clone()

        total_reward = 0.0
        total_abandonments = 0

        print("\n[TESTING]: Executing Trained Masked PPO Policy...")

        for day in range(1, config.SIMULATION_DAYS + 1):
            state_comp = [wait_times, locations.float(), config.INIT_PATIENT_PREFERENCES.flatten(), capacities]
            s_t = torch.cat(state_comp).unsqueeze(0)
            mask = compute_symbolic_mask(config.NUM_PATIENTS, config.NUM_HOMES, capacities, locations).unsqueeze(0)

            with torch.no_grad():
                dist, _ = self.agent.policy(s_t, mask)
                actions = torch.argmax(dist.probs, dim=-1).squeeze(0)  # Deterministic policy

            step_reward = calculate_chapter5_reward(actions, wait_times, locations, config.INIT_PATIENT_PREFERENCES)

            wait_times, locations, capacities, abandonments, penalty = step_environment(
                actions.numpy(), wait_times, locations, capacities
            )

            net_step_utility = step_reward - penalty
            total_reward += net_step_utility
            total_abandonments += abandonments

            print(f"  Day {day}: PPO Step Utility = {net_step_utility:6.1f} | Abandonments = {abandonments} | Capacities Left = {capacities.numpy()}")

        return total_reward, total_abandonments


# =====================================================================
# 4. BASE PPO AGENT CLASS
# =====================================================================
class MaskedPPOAgent:
    def __init__(self, state_dim, num_patients=config.NUM_PATIENTS, num_homes=config.NUM_HOMES):
        self.policy = MaskedActorCritic(state_dim, num_patients, num_homes)