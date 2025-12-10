# RL/models/value_net.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

class ValueNet(nn.Module):
    """
    价值网络 (Critic) - (V2 升级版)
    
    同样使用 "Cross-Path Attention" 来感知“状态S”（即 K 个选项）
    的整体价值。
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
        
        # --- 1. Cross-Path Attention 层 ---
        # (与 PolicyNet 共享相同的架构，但不共享权重)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=fused_feature_dim,
            nhead=nhead,
            dim_feedforward=hidden_dim,
            dropout=0.0,
            activation='relu',
            batch_first=True
        )
        self.cross_path_attention = nn.TransformerEncoder(encoder_layer, num_layers=1)

        # --- 2. 价值头 (MLP) ---
        # (输入是“池化”后的状态向量)
        self.value_head = nn.Sequential(
            nn.Linear(fused_feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1) # 输出一个单一的价值分数
        )
        print(f"ValueNet (V2, Cross-Path Attention) 已初始化 (input_dim={fused_feature_dim})")

    def forward(self, fused_path_features: torch.Tensor) -> torch.Tensor:
        """
        Critic 的前向传播。
        
        Args:
            fused_path_features (Tensor): 融合了 GNN 和启发式特征的矩阵。
                                          形状: [K, D_fused]

        Returns:
            torch.Tensor: 预测的状态价值 V(s)。
                          形状: [1]
        """
        if fused_path_features is None or fused_path_features.shape[0] == 0:
            return torch.tensor(0.0, device=fused_path_features.device)
            
        # 1. 调整形状 [K, D_fused] -> [1, K, D_fused]
        x = fused_path_features.unsqueeze(0)
        
        # 2. 运行 Cross-Path Attention
        #    输出形状: [1, K, D_fused]
        context_aware_features = self.cross_path_attention(x)
        
        # 3. 汇聚 (Pooling)
        #    (将 K 条路径的上下文特征汇聚为 1 个代表“状态S”的向量)
        #    我们使用 Mean-Pooling
        #    [1, K, D_fused] -> [1, D_fused]
        state_vector = torch.mean(context_aware_features, dim=1)
        
        # 4. 运行价值头 (MLP)
        #    [1, D_fused] -> [1, 1]
        value = self.value_head(state_vector)
        
        # 5. 返回 [1] 的标量张量
        return value.squeeze(0) # [1, 1] -> [1]