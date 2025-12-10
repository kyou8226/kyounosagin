# RL/models/policy_net.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

class PolicyNet(nn.Module):
    """
    策略网络 (Actor) - (V2 升级版)
    
    使用我们商定的 "Cross-Path Attention" (Transformer) 
    来对比 K 条路径的优劣。
    """
    def __init__(self, 
                 fused_feature_dim: int, 
                 hidden_dim: int = 64,
                 nhead: int = 4):
        """
        Args:
            fused_feature_dim (int): 融合特征的维度。
                (例如: 128 [GNN/PathEncoder] + 3 [Heuristic] = 131)
            hidden_dim (int): MLP 内部的隐藏层维度。
            nhead (int): TransformerEncoderLayer 的注意力头数。
        """
        super().__init__()
        
        self.fused_feature_dim = fused_feature_dim
        
        # --- 1. Cross-Path Attention 层 ---
        # (我们使用一个标准的 Transformer Encoder 层来实现路径间的对比)
        # (注意: Pytorch 的 Transformer 层需要 D x N x E 格式, 
        #  或者我们可以用 batch_first=True)
        # (为简单起见，我们先用一个简单的 MultiHeadAttention)
        # (不，标准的 TransformerEncoderLayer 更易用)
        
        # (D_model 必须等于 fused_feature_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=fused_feature_dim,
            nhead=nhead,
            dim_feedforward=hidden_dim,
            dropout=0.0, # (训练时可以设为 0.1)
            activation='relu',
            batch_first=True # (让输入形状为 [Batch, K, D_fused])
        )
        self.cross_path_attention = nn.TransformerEncoder(encoder_layer, num_layers=1)
        
        # --- 2. 决策头 (MLP Scorer) ---
        # (在经过注意力层“精炼”后的特征上进行打分)
        self.scorer = nn.Sequential(
            nn.Linear(fused_feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1) # 输出一个单独的分数
        )
        print(f"PolicyNet (V2, Cross-Path Attention) 已初始化 (input_dim={fused_feature_dim})")

    def forward(self, fused_path_features: torch.Tensor) -> torch.Tensor:
        """
        策略网络的前向传播。
        
        Args:
            fused_path_features (Tensor): 融合了 GNN 和启发式特征的矩阵。
                                          形状: [K, D_fused]

        Returns:
            torch.Tensor: K 条路径的 logits 分数。
                          形状: [K]
        """
        if fused_path_features is None or fused_path_features.shape[0] == 0:
            return torch.empty(0, device=fused_path_features.device)
            
        # 1. 调整形状以适应 Transformer 
        #    (batch_first=True) -> [Batch=1, K, D_fused]
        x = fused_path_features.unsqueeze(0) 
        
        # 2. 运行 Cross-Path Attention
        #    (K 条路径互相“看”对方，得到上下文感知的新特征)
        #    输出形状: [1, K, D_fused]
        context_aware_features = self.cross_path_attention(x)
        
        # 3. 移除 Batch 维度
        #    形状: [K, D_fused]
        context_aware_features = context_aware_features.squeeze(0)
        
        # 4. 运行 MLP 评分器
        #    MLP 会独立评估每条“上下文感知”后的路径
        #    输出形状: [K, 1]
        scores = self.scorer(context_aware_features)
        
        # 5. 将 [K, 1] 压缩为 [K] (Logits)
        logits = scores.squeeze(-1)
        
        return logits