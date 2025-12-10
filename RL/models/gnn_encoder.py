# RL/models/gnn_encoder.py
import torch
import torch.nn as nn
import torch.nn.functional as F
try:
    from torch_geometric.nn import GATv2Conv
    GNN_AVAILABLE = True
except ImportError:
    GNN_AVAILABLE = False
    # (定义一个假的 GATv2Conv 以便代码能加载，但在运行时会失败)
    class GATv2Conv(nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()
            print("【严重错误】 torch_geometric 未安装，GNN 无法工作。")

class GNNEncoder(nn.Module):
    """
    GNN 编码器。
    
    负责将整个网络图的状态 (来自 Observer) 
    编码为节点嵌入矩阵。
    使用 GATv2Conv。
    """
    def __init__(self, node_dim: int, edge_dim: int, hidden_dim: int = 128, heads: int = 4):

        super().__init__()
        
        if not GNN_AVAILABLE:
            raise ImportError("torch_geometric.nn.GATv2Conv 未找到。请安装 torch_geometric。")

        self.node_dim = node_dim
        self.edge_dim = edge_dim
        self.hidden_dim = hidden_dim

        # GATv2 骨干网络
        self.gat1 = GATv2Conv(
            node_dim, 
            hidden_dim, 
            edge_dim=edge_dim, 
            heads=heads, 
            concat=True
        )
        
        self.gat2 = GATv2Conv(
            hidden_dim * heads, # 输入维度 = 上一层的 (hidden_dim * heads)
            hidden_dim,         # 输出维度 = 最终的嵌入维度
            edge_dim=edge_dim, 
            heads=1,            # 最后一层通常 heads=1
            concat=False
        )
        print(f"GNNEncoder (V2) 已初始化 (In={node_dim}, Edge={edge_dim}, Hidden={hidden_dim})")

    def forward(self, data) -> torch.Tensor:
        """
        GNN 编码器的前向传播。
        
        Args:
            data: 一个 PyTorch Geometric `Data` 对象 (来自 Observer)，
                  必须包含 data.x, data.edge_index, data.edge_attr。

        Returns:
            torch.Tensor: 节点嵌入矩阵，形状为 [Num_Nodes, hidden_dim]。
        """
        x, edge_index, edge_attr = data.x, data.edge_index, data.edge_attr

        # (检查输入维度是否匹配)
        if x.shape[1] != self.node_dim:
            raise ValueError(f"输入节点维度错误: 得到 {x.shape[1]}, 需要 {self.node_dim}")
        if edge_attr is not None and edge_attr.shape[1] != self.edge_dim:
             raise ValueError(f"输入边维度错误: 得到 {edge_attr.shape[1]}, 需要 {self.edge_dim}")

        # --- GNN 骨干计算 ---
        h = F.elu(self.gat1(x, edge_index, edge_attr=edge_attr))
        h = F.elu(self.gat2(h, edge_index, edge_attr=edge_attr))
        
        # h 的形状现在是 [Num_Nodes, hidden_dim]
        return h