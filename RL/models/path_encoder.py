# RL/models/path_encoder.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Dict, Optional

class PathAttentionPooling(nn.Module):
    """
    一个标准的、基于 Self-Attention 的池化层。
    它将 (L, D) 转换为 (1, D)，同时关注 L 维上的重要特征。
    """
    def __init__(self, embedding_dim: int):
        super().__init__()
        self.q_proj = nn.Linear(embedding_dim, embedding_dim)
        self.k_proj = nn.Linear(embedding_dim, embedding_dim)
        self.v_proj = nn.Linear(embedding_dim, embedding_dim)
        self.out_proj = nn.Linear(embedding_dim, embedding_dim)
        # (使用一个可学习的 "CLS token" 概念来聚合)
        self.pool_query = nn.Parameter(torch.randn(1, 1, embedding_dim))
        
    def forward(self, path_node_embeddings: torch.Tensor) -> torch.Tensor:
        """
        输入: path_node_embeddings, 形状 [L, D] (L=路径长度, D=嵌入维度)
        输出: 聚合后的路径嵌入, 形状 [D]
        """
        # (批处理，假设 batch_size=1)
        # [L, D] -> [1, L, D]
        keys = self.k_proj(path_node_embeddings).unsqueeze(0)
        values = self.v_proj(path_node_embeddings).unsqueeze(0)
        
        # [1, 1, D]
        query = self.pool_query
        
        # 使用 PyTorch 内置的注意力
        # 它会计算 pool_query 与所有 path_node (keys/values) 之间的注意力
        attn_output, _ = F.multi_head_attention_forward(
            query=query,
            key=keys,
            value=values,
            embed_dim_to_check=keys.shape[-1],
            num_heads=1, # 简化为单头
            in_proj_weight=None,
            in_proj_bias=None,
            bias_k=None,
            bias_v=None,
            add_zero_attn=False,
            dropout_p=0.0,
            out_proj_weight=self.out_proj.weight,
            out_proj_bias=self.out_proj.bias,
            training=self.training
        )
        
        # [1, 1, D] -> [D]
        return attn_output.squeeze(0).squeeze(0)

class PathEncoder(nn.Module):
    """
    路径编码器 (升级版)。
    
    使用我们商定的 Attention-Pooling 来识别路径中的“瓶颈”节点。
    """
    def __init__(self, 
                 embedding_dim: int, 
                 pooling_type: str = "attention"): # 默认改为 "attention"
        super().__init__()
        
        self.embedding_dim = embedding_dim
        
        if pooling_type == "attention":
            self.pool = PathAttentionPooling(embedding_dim)
            print("PathEncoder (V2) 已初始化 (pooling_type=Attention)")
        elif pooling_type == "mean":
            self.pool = self._mean_pool
            print("PathEncoder (V1) 已初始化 (pooling_type=Mean)") #
        else:
            raise ValueError(f"不支持的 pooling_type: {pooling_type}")

    def _mean_pool(self, path_node_embeddings: torch.Tensor) -> torch.Tensor:
        """执行均值池化 (V1 方案)""" #
        return torch.mean(path_node_embeddings, dim=0)

    def forward(self, 
                node_embeddings: torch.Tensor, 
                paths: List[List[str]],
                node_to_idx: Dict[str, int]) -> Optional[torch.Tensor]:
        """
        路径编码器的前向传播。
        
        输入:
            node_embeddings (Tensor): GNNEncoder 的输出 [Num_Nodes, D]
            paths (list): K 条候选路径
            node_to_idx (dict): 节点名到索引的映射
            
        输出:
            torch.Tensor: K 条路径的嵌入矩阵 [K, D]。
        """
        if not paths:
            return None 

        path_embeddings_list = []
        device = node_embeddings.device

        for path in paths:
            if not path:
                continue
            
            try:
                # 1. 将路径 ['S1', 'S5', 'G1'] 转换为索引
                indices = [node_to_idx[node_id] for node_id in path]
                indices_tensor = torch.tensor(indices, dtype=torch.long, device=device)
            except KeyError as e:
                print(f"警告: 节点 {e} 在 node_to_idx 中未找到，跳过路径 {path}")
                continue

            # 2. 从 [Num_Nodes, D] 中取出路径上的节点嵌入
            #    得到 [L, D] (L = 路径长度)
            path_node_embs = node_embeddings[indices_tensor]
            
            if path_node_embs.shape[0] == 0:
                continue

            # 3. 汇聚 [L, D] -> [D]
            #    (调用我们新的 Attention-Pooling)
            path_embedding = self.pool(path_node_embs)
            
            path_embeddings_list.append(path_embedding)

        if not path_embeddings_list:
            return None

        # 4. 将 K 个 [D] 向量堆叠成 [K, D]
        path_embeddings = torch.stack(path_embeddings_list, dim=0)
        
        return path_embeddings