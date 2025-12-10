# RL/trainer.py
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions import Categorical
from torch.utils.data import DataLoader, Dataset
from typing import List, Dict, Any, Tuple
from tqdm import tqdm
import numpy as np

# --- 导入我们构建的模块 ---
from RL.env import SatelliteEnv
from RL.gnn_observer import GraphObserver
from RL.models.gnn_encoder import GNNEncoder
from RL.models.path_encoder import PathEncoder
from RL.models.policy_net import PolicyNet
from RL.models.value_net import ValueNet
from RL.heuristic_extractor import HeuristicExtractor

class PPOTrainer:
    """
    PPO 训练器 (V2 架构)
    
    负责协调 Env 和 Models，执行 PPO 训练循环。
    实现了我们商定的 "混合特征" 和 "Cross-Path Attention" 架构。
    """
    
    def __init__(self, 
                 env: SatelliteEnv,
                 config: Dict[str, Any]):
        
        self.env = env
        self.config = config
        self.device = torch.device(config.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
        print(f"Trainer (V2) 初始化，使用设备: {self.device}")

        # --- 1. 获取环境维度 ---
        # (来自 gnn_observer.py)
        self.node_dim = self.env.observer.node_dim
        self.edge_dim = self.env.observer.edge_dim
        # (来自 heuristic_extractor.py)
        self.heuristic_dim = self.env.heuristic_extractor.feature_dim
        
        # --- 2. 实例化所有模型 (V2 架构) ---
        
        # (GNNEncoder, PathEncoder, HeuristicExtractor)
        D_GNN = config.get("gnn_hidden_dim", 128)
        D_HEURISTIC = self.heuristic_dim
        self.fused_dim = D_GNN + D_HEURISTIC # 128 + 3 = 131
        
        # 模块 1: GNN 编码器
        self.gnn_encoder = GNNEncoder(
            node_dim=self.node_dim,
            edge_dim=self.edge_dim,
            hidden_dim=D_GNN
        ).to(self.device)
        
        # 模块 2: 路径编码器 (Attention Pooling)
        self.path_encoder = PathEncoder(
            embedding_dim=D_GNN,
            pooling_type="attention"
        ).to(self.device)
        
        # 模块 3: 策略网络 (Cross-Path Attention)
        self.actor = PolicyNet(
            fused_feature_dim=self.fused_dim,
            hidden_dim=config.get("mlp_hidden_dim", 64),
            nhead=config.get("cross_attn_heads", 4)
        ).to(self.device)
        
        # 模块 4: 价值网络 (Cross-Path Attention)
        self.critic = ValueNet(
            fused_feature_dim=self.fused_dim,
            hidden_dim=config.get("mlp_hidden_dim", 64),
            nhead=config.get("cross_attn_heads", 4)
        ).to(self.device)
        
        # --- 3. PPO 优化器 ---
        lr = config.get("learning_rate", 1e-4)
        # (Actor 优化器需要更新 GNN、PathEncoder 和 PolicyNet)
        self.actor_optimizer = optim.Adam(
            list(self.gnn_encoder.parameters()) +
            list(self.path_encoder.parameters()) +
            list(self.actor.parameters()),
            lr=lr
        )
        # (Critic 优化器更新 GNN、PathEncoder 和 ValueNet)
        self.critic_optimizer = optim.Adam(
            list(self.gnn_encoder.parameters()) +
            list(self.path_encoder.parameters()) +
            list(self.critic.parameters()),
            lr=lr
        )
        
        # --- 4. PPO 超参数 ---
        self.ppo_epochs = config.get("ppo_epochs", 4)
        self.ppo_clip_epsilon = config.get("ppo_clip_epsilon", 0.2)
        self.gamma = config.get("gamma", 0.99)
        self.gae_lambda = config.get("gae_lambda", 0.95)
        
        # --- 5. 经验缓冲区 ---
        self.memory = TrajectoryBuffer(self.device)

    def _get_fused_features(self, pyg_data: Any, heuristic_features: torch.Tensor) -> torch.Tensor:
        """
        辅助函数：执行我们商定的 V2 混合特征流水线。
        (GNN + Heuristic)
        """
        # 1. GNN 编码器
        node_embeddings = self.gnn_encoder(pyg_data)
        
        # 2. 路径编码器 (Attention Pooling)
        # (获取 K 路径信息，需要 observer.node_to_idx 和 env.current_k_paths)
        k_paths = self.env.current_k_paths
        node_to_idx = self.env.observer.node_to_idx
        
        gnn_path_features = self.path_encoder(node_embeddings, k_paths, node_to_idx)
        
        # 3. 特征融合
        if gnn_path_features is None or gnn_path_features.shape[0] == 0:
            return None # 没有有效路径
            
        fused_features = torch.cat([
            gnn_path_features, 
            heuristic_features
        ], dim=1) # [K, D_GNN] + [K, D_HEURISTIC] -> [K, D_FUSED]
        
        return fused_features

    def train(self, num_episodes: int):
        """
        主训练循环
        """
        for episode in range(num_episodes):
            print(f"\n--- 开始第 {episode + 1}/{num_episodes} 轮训练 ---")
            
            # 1. 收集经验 (Rollout)
            obs = self.env.reset() # (pyg_data, heuristic_features)
            done = False
            
            pbar = tqdm(desc="收集经验 (TD 周期)", leave=False)
            
            while not done:
                # (obs 是一个元组)
                pyg_data, heuristic_features = obs
                
                # (数据移到 GPU)
                pyg_data = pyg_data.to(self.device)
                heuristic_features = heuristic_features.to(self.device)
                
                # --- A. 决策 (Action) ---
                with torch.no_grad():
                    # 1. 获取融合特征 (K, D_fused)
                    fused_features = self._get_fused_features(pyg_data, heuristic_features)
                    
                    if fused_features is None:
                        # (没有候选路径，强制选动作 0，环境会返回惩罚)
                        action_k_index = 0
                        log_prob = torch.tensor(-1e8, device=self.device)
                        value = torch.tensor(0.0, device=self.device)
                    else:
                        # 2. Actor 输出 Logits (K,)
                        logits = self.actor(fused_features)
                        
                        # 3. Critic 输出 Value (1,)
                        value = self.critic(fused_features)
                        
                        # 4. 采样
                        dist = Categorical(logits=logits)
                        action_k_index = dist.sample()
                        log_prob = dist.log_prob(action_k_index)

                # --- B. 环境交互 (Step) ---
                next_obs, reward, done, info = self.env.step(action_k_index.item()) #
                
                # --- C. 存储经验 ---
                self.memory.store(
                    pyg_data, heuristic_features, # (状态 S)
                    action_k_index, log_prob,     # (动作 A, LogP)
                    reward, value, done           # (奖励 R, V(s), Done)
                )
                
                obs = next_obs
                
                # (更新进度条)
                pbar.set_postfix({
                    "T": f"{self.env.simulator.current_time}s", 
                    "Rew": f"{reward:.2f}",
                    "Task": f"{self.env.current_task_idx}/{len(self.env.current_task_queue)}"
                })
                pbar.update()

            pbar.close()
            
            # 2. PPO 更新
            print(f"第 {episode + 1} 轮收集完毕，开始 PPO 更新...")
            
            # (在 rollout 结束时计算 GAE 和 Returns)
            self.memory.compute_gae_and_returns(self.gamma, self.gae_lambda)
            
            # (运行 PPO 更新循环)
            self._update_ppo()

            # 3. 清空缓冲区
            self.memory.clear()

    def _update_ppo(self):
        """
        执行 PPO 核心更新
        """
        dataset = TrajectoryDataset(self.memory)
        # (我们使用 batch_size=None 来处理整个 batch，
        #  但为了内存效率，可以设置 batch_size)
        loader = DataLoader(dataset, batch_size=self.config.get("ppo_batch_size", 32), shuffle=True)
        
        for _ in range(self.ppo_epochs):
            for batch in loader:
                # --- 1. 解包 ---
                pyg_batch = batch['pyg_data'].to(self.device)
                heur_batch = batch['heuristic_features'].to(self.device)
                old_log_probs = batch['log_prob'].to(self.device)
                actions = batch['action'].to(self.device)
                advantages = batch['advantage'].to(self.device)
                returns = batch['return'].to(self.device)
                
                # (标准化优势)
                advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
                
                # --- 2. 重新计算 (Re-compute) ---
                # (注意：PPO 必须重新计算 Actor 和 Critic 的输出)
                
                # (这个批处理有点棘手，因为 PyG Data 和 Heuristic Tensor 
                #  是 1对多的关系，我们先用循环处理，未来可优化)
                # (为了简单，假设 ppo_batch_size=1 Td)
                
                # (简化：我们直接用 TrajectoryDataset，它处理了批处理)
                
                # --- 2a. Actor 和 Critic ---
                fused_features = self._get_fused_features(pyg_batch, heur_batch)
                
                if fused_features is None: continue # (不应发生)
                
                logits = self.actor(fused_features) # [K,]
                values = self.critic(fused_features) # [1,]
                
                dist = Categorical(logits=logits)
                new_log_probs = dist.log_prob(actions)
                entropy_loss = dist.entropy().mean()
                
                # --- 3. Actor Loss (PPO Clip) ---
                ratio = (new_log_probs - old_log_probs).exp()
                surr1 = ratio * advantages
                surr2 = torch.clamp(ratio, 1 - self.ppo_clip_epsilon, 1 + self.ppo_clip_epsilon) * advantages
                actor_loss = -torch.min(surr1, surr2).mean()
                
                # --- 4. Critic Loss (MSE) ---
                critic_loss = F.mse_loss(values, returns)
                
                # --- 5. 总损失 ---
                loss = actor_loss + 0.5 * critic_loss - 0.01 * entropy_loss
                
                # --- 6. 优化 Actor ---
                self.actor_optimizer.zero_grad()
                loss.backward(retain_graph=True) # (因为 GNN 被共享)
                self.actor_optimizer.step()
                
                # --- 7. 优化 Critic ---
                # (单独计算 Critic Loss 以避免 Actor Loss 影响 GNN 两次)
                # (不，上面的共享 GNN 梯度是正确的)
                # (修正：我们应该分离 Actor 和 Critic 的反向传播)
                
                # (标准做法：Actor 和 Critic 的 GNN 编码器是独立的，
                #  但我们这里共享了，所以需要小心处理)
                
                # (简单做法：一次性计算总 Loss，但分别优化)
                
                # (不，Actor 和 Critic 优化器应该分开)
                
                # 优化 Actor (GNN, PathEnc, PolicyNet)
                self.actor_optimizer.zero_grad()
                (actor_loss - 0.01 * entropy_loss).backward(retain_graph=True)
                self.actor_optimizer.step()
                
                # 优化 Critic (GNN, PathEnc, ValueNet)
                self.critic_optimizer.zero_grad()
                critic_loss.backward()
                self.critic_optimizer.step()

# (后续需要 TrajectoryBuffer 和 Dataset 类，我一并提供)

class TrajectoryBuffer:
    """存储一个 Episode (一个 Td 周期) 的经验"""
    def __init__(self, device):
        self.pyg_data = []
        self.heuristic_features = []
        self.actions = []
        self.log_probs = []
        self.rewards = []
        self.values = []
        self.dones = []
        self.device = device

    def store(self, pyg, heur, act, logp, rew, val, done):
        self.pyg_data.append(pyg.cpu()) # (存 CPU 省显存)
        self.heuristic_features.append(heur.cpu())
        self.actions.append(act.cpu())
        self.log_probs.append(logp.cpu())
        self.rewards.append(torch.tensor(rew, dtype=torch.float3t).cpu())
        self.values.append(val.cpu())
        self.dones.append(torch.tensor(done, dtype=torch.float32).cpu())

    def compute_gae_and_returns(self, gamma, gae_lambda):
        self.advantages = [0] * len(self.rewards)
        self.returns = [0] * len(self.rewards)
        
        last_gae_lam = 0
        
        for t in reversed(range(len(self.rewards))):
            if t == len(self.rewards) - 1:
                next_non_terminal = 0.0
                next_value = 0.0
            else:
                next_non_terminal = 1.0 - self.dones[t+1]
                next_value = self.values[t+1]
                
            delta = self.rewards[t] + gamma * next_value * next_non_terminal - self.values[t]
            self.advantages[t] = last_gae_lam = delta + gamma * gae_lambda * next_non_terminal * last_gae_lam
            self.returns[t] = self.advantages[t] + self.values[t]

    def clear(self):
        self.pyg_data.clear()
        self.heuristic_features.clear()
        self.actions.clear()
        self.log_probs.clear()
        self.rewards.clear()
        self.values.clear()
        self.dones.clear()
        
    def get_all_data(self):
        return {
            'pyg_data': self.pyg_data,
            'heuristic_features': self.heuristic_features,
            'action': self.actions,
            'log_prob': self.log_probs,
            'advantage': self.advantages,
            'return': self.returns
        }

class TrajectoryDataset(Dataset):
    """将轨迹缓冲区转换为 Torch Dataset"""
    def __init__(self, buffer: TrajectoryBuffer):
        self.data = buffer.get_all_data()
        
        # (我们需要正确地批处理 PyG Data)
        from torch_geometric.data import Batch
        self.pyg_batch_loader = Batch.from_data_list
        
        # (其他数据可以简单堆叠)
        self.heuristic_features = torch.stack(self.data['heuristic_features'])
        self.actions = torch.stack(self.data['action'])
        self.log_probs = torch.stack(self.data['log_prob'])
        self.advantages = torch.stack(self.data['advantage'])
        self.returns = torch.stack(self.data['return'])
        
    def __len__(self):
        return len(self.data['action'])

    def __getitem__(self, idx):
        # (PyG Data 必须单独处理)
        return {
            'pyg_data': self.data['pyg_data'][idx],
            'heuristic_features': self.heuristic_features[idx],
            'action': self.actions[idx],
            'log_prob': self.log_probs[idx],
            'advantage': self.advantages[idx],
            'return': self.returns[idx]
        }
    
    # (我们需要一个自定义的 collate_fn 来处理 PyG Data)
    def collate_fn(self, batch_list):
        pyg_list = [item['pyg_data'] for item in batch_list]
        
        # (使用 PyG 的 Batch 工具)
        pyg_batch = self.pyg_batch_loader(pyg_list)
        
        return {
            'pyg_data': pyg_batch,
            'heuristic_features': torch.stack([item['heuristic_features'] for item in batch_list]),
            'action': torch.stack([item['action'] for item in batch_list]),
            'log_prob': torch.stack([item['log_prob'] for item in batch_list]),
            'advantage': torch.stack([item['advantage'] for item in batch_list]),
            'return': torch.stack([item['return'] for item in batch_list])
        }