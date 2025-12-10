import os
import gym
import torch
from torch import nn

NUM_EPOCHS = 10
NUM_STEPS = 2048


class PPOTrainer:
    def __init__(self, env_name, policy_model, value_model, optimizer_policy, optimizer_value, clip_param=0.2):
        self.env = gym.make(env_name)
        self.policy_model = policy_model
        self.value_model = value_model
        self.optimizer_policy = optimizer_policy
        self.optimizer_value = optimizer_value
        self.clip_param = clip_param

    

    def compute_advantages(self, rewards, values, dones, gamma=0.99, lam=0.95):
        advantages = []
        gae = 0
        values = values + [0]
        
        for step in reversed(range(len(rewards))):
            delta = rewards[step] + gamma * values[step + 1] * (1 - dones[step]) - values[step]
            gae = delta + gamma * lam * (1 - dones[step]) * gae
            advantages.insert(0, gae)
        
        return advantages

    def update(self, states, actions, log_probs_old, returns, advantages):
        states_tensor = torch.FloatTensor(states)
        actions_tensor = torch.LongTensor(actions)
        log_probs_old_tensor = torch.FloatTensor(log_probs_old)
        returns_tensor = torch.FloatTensor(returns)
        advantages_tensor = torch.FloatTensor(advantages)

        for _ in range(NUM_EPOCHS):
            action_dist = self.policy_model(states_tensor)
            log_probs_new = action_dist.log_prob(actions_tensor)
            ratio = torch.exp(log_probs_new - log_probs_old_tensor)

            surr1 = ratio * advantages_tensor
            surr2 = torch.clamp(ratio, 1.0 - self.clip_param, 1.0 + self.clip_param) * advantages_tensor
            policy_loss = -torch.min(surr1, surr2).mean()
            value_preds = self.value_model(states_tensor).squeeze()
            