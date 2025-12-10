import os
import gym
import torch
import numpy as np
from torch import nn
from torch.optim import Adam
from torch.distributions import Categorical, Normal

states = []
actions = []
rewards = []
dones = []
log_probs = []
batch_size = 64

class Actor(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=64):
        super(Actor, self).__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.action= nn.Linear(hidden_dim, action_dim)
        self.value = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        x = torch.tanh(self.fc1(x))
        x = torch.tanh(self.fc2(x))
        action_probs = torch.softmax(self.action(x), dim=-1)
        state_value = self.value(x)
        return action_probs, state_value

    def get_action(self, state):
        state = torch.FloatTensor(state).unsqueeze(0)
        action_probs, _ = self.forward(state)
        dist = Categorical(action_probs)
        action = dist.sample()
        return action.item(), dist.log_prob(action)

class Critic(nn.Module):
    def __init__(self, state_dim, hidden_dim=64):
        super(Critic, self).__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.value = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        x = torch.tanh(self.fc1(x))
        x = torch.tanh(self.fc2(x))
        state_value = self.value(x)
        return state_value

    


class replayBuffer:

    def __init__(self,batch_size):
        states = []
        actions = []
        rewards = []
        dones = []
        log_probs = []
        batch_size = batch_size

    def store(self,state,action,reward,done,log_prob):
        states.append(state)
        actions.append(action)
        rewards.append(reward)
        dones.append(done)
        log_probs.append(log_prob)
        
    def clear(self):
        states.clear()
        actions.clear()
        rewards.clear()
        dones.clear()
        log_probs.clear()

    def sample(self):
        num_state = len(states)
        memoryview = np.arange(0,num_state)
        for i in range(0,num_state,batch_size):
            indices = i
        np.random.shuffle(indices)
        batch = [memoryview[indices, min(indices+batch_size,num_state)]for indices in range(0,num_state,batch_size)]
        return actions,states,rewards,dones,log_probs,batch
        
    




class PPOAgent:
    def __init__(self, env_name, actor_lr=3e-4, critic_lr=1e-3, gamma=0.99, lam=0.95, clip_param=0.2):
        self.env = gym.make(env_name)
        state_dim = self.env.observation_space.shape[0]
        action_dim = self.env.action_space.n

        self.actor = Actor(state_dim, action_dim)
        self.critic = Critic(state_dim, action_dim)

        self.optimizer_actor = Adam(self.actor.parameters(), lr=actor_lr)
        self.optimizer_critic = Adam(self.critic.parameters(), lr=critic_lr)

        self.gamma = gamma
        self.lam = lam
        self.clip_param = clip_param
    
    def get_action(self, state):
       state = torch.FloatTensor(state).unsqueeze(0)
       action = self.actor.get_action(state)
       value = self.critic.forward(state)
       return action.detach().cpu().numpy()[0], value.detach().cpu().numpy()[0]
        
    
    def update(self, states, actions, log_probs_old, returns, advantages):
        self.old_actor.load_state_dict(self.actor.state_dict())
        for epoch_i in range(self.NUM_EPOCHS):
            memo_actions, memo_states, memo_rewards, memo_dones, memo_values, batches = self.memory.sample()
            T = len(memo_states) 
            memo_advantages = np.zeros(T, dtype=np.float32)
            for t in range(T):
                discount = 1
                a_t = 0
                for k in range(t, T):
                    a_t += discount * (memo_rewards[k] + self.gamma * memo_values[k + 1] * (1 - memo_dones[k]) - memo_values[k])
                    discount *= self.gamma * self.lam
                memo_advantages[t] = a_t
                memo_advantages = torch.tensor(memo_advantages, dtype=torch.float32)
            with torch.no_grad():
                memo_values_tensor = torch.tensor(memo_values, dtype=torch.float32)
                memo_advantages_tensor = torch.tensor(memo_advantages).unsqueeze(1).to(device=self.device)
            memo_states_tensor = torch.tensor(memo_states, dtype=torch.float32).to(device=self.device)
            memo_actions_tensor = torch.tensor(memo_actions, dtype=torch.int64).to(device=self.device)
            memo_log_probs_old_tensor = torch.tensor(memo_log_probs, dtype=torch.float32).to(device=self.device)
                                                     
            for batch in batches:
                with torch.no_grad():
                    old_mu,old_sigma = self.old_actor(memo_states_tensor[batch])
                    old_pi = Normal(old_mu, old_sigma)
                batch_old_probs_tensor = old_pi.log_prob(memo_actions_tensor[batch])

                mu,sigma = self.actor(memo_states_tensor[batch])
                pi = Normal(mu,sigma)
                batch_new_probs_tensor = pi.log_prob(memo_actions_tensor[batch])

                ratio = torch.exp(batch_new_probs_tensor - batch_old_probs_tensor)
                surr1 = ratio * memo_advantages_tensor[batch]
                surr2 = torch.clamp(ratio, 1.0 - self.clip_param, 1.0 + self.clip_param) * memo_advantages_tensor[batch]
                actor_loss = -torch.min(surr1, surr2).mean()
                self.optimizer_actor.zero_grad()
                actor_loss.backward()
                self.optimizer_actor.step()
                critic_value = self.critic(memo_states_tensor[batch])
                critic_loss = nn.MSELoss()(critic_value, memo_values_tensor[batch].unsqueeze(1))
                self.optimizer_critic.zero_grad()
                critic_loss.backward()
                self.optimizer_critic.step()    
            self.replay_buffer.clear()
        return actor_loss.item(), critic_loss.item()
    
    def save_models(self, path):
        if not os.path.exists(path):
            os.makedirs(path)
        torch.save(self.actor.state_dict(),f"{path}/PPO.pth")


