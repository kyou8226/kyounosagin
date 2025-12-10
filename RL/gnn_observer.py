# RL/gnn_observer.py
import torch
import networkx as nx
from typing import Dict, List, Any

try:
    from torch_geometric.data import Data
    PYG_AVAILABLE = True
except ImportError:
    PYG_AVAILABLE = False
    # (定义一个假的 Data 类，以便在未安装 PyG 时代码能加载，但运行时会报错)
    class Data:
        def __init__(self, **kwargs):
            print("【严重警告】 torch_geometric 未安装。GNN 功能将无法使用。")
            for key, value in kwargs.items():
                setattr(self, key, value)

# 导入您的模拟器类
from topology_generation import Node, Edge
from task import Task

# --- 定义归一化用的最大值 (基于 topology_generation.py) ---
# (这些值应该大于等于您的最大值，用于归一化)
MAX_COMPUTE_POWER = 200e9 # (GND_COMPUTE)
MAX_ENERGY_CAPACITY = 1e6 # (SAT_ENERGY)
# (用于归一化队列时延，假设1个Td是合理的拥堵上限)
MAX_QUEUE_DELAY_S = 60.0 
# (用于归一化带宽和窗口)
MAX_PHYSICAL_BW = 100e9 # (INTRA_ORBIT_BW)
MAX_WINDOW_DURATION = 8000.0 # (T)

class GraphObserver:
    """
    V1 方案观测器：
    负责将 Python 仿真环境 转换为 GNN 可用的 V1 特征张量。
    实现了我们商定的 8 维节点特征和 3 维边特征。
    """
    def __init__(self, network: Dict[str, Any]):
        if not PYG_AVAILABLE:
            raise ImportError("torch_geometric.data.Data 未找到。请安装 torch_geometric。")
            
        self.network = network
        # 确保节点列表排序，以便索引 (idx) 始终唯一
        self.nodes_list = sorted(list(network['nodes'].values()), key=lambda n: n.node_id)
        self.edges_list = network['edges']
        
        # --- 关键映射表 ---
        self.node_to_idx = {node.node_id: i for i, node in enumerate(self.nodes_list)}
        self.idx_to_node = {i: node.node_id for i, node in enumerate(self.nodes_list)}
        
        self.node_dim = 8 # V1 节点特征集维度
        self.edge_dim = 3 # V1 边特征集维度
        print(f"GraphObserver (V1) 已初始化。节点维度={self.node_dim}, 边维度={self.edge_dim}")

    def _get_node_features(self, task: Task, current_time: float) -> torch.Tensor:
        """
        计算 V1 节点特征集 (Node-V1) - 8 维
        [energy_frac, compute_norm, compute_q_delay, comm_q_delay, is_ground, link_count, is_src, is_dst]
        """
        features = []
        
        # 1. (廉价) 预先计算所有节点的可用邻居数
        link_counts = {node_id: 0 for node_id in self.network['nodes']}
        for edge in self.edges_list:
            bw, _ = edge.available_window(current_time) #
            if bw is not None and bw > 0:
                if edge.src in link_counts:
                    link_counts[edge.src] += 1
        
        # 2. 遍历所有节点生成特征
        for i, node in enumerate(self.nodes_list):
            
            # 特征 1: energy_fraction (电量)
            if node.energy_capacity > 0:
                energy_frac = node.energy / node.energy_capacity
            else:
                energy_frac = 1.0 # 地面站默认为 1 (无限电)
            
            # 特征 2: compute_power_norm (算力)
            compute_norm = node.compute_power / MAX_COMPUTE_POWER
            
            # 特征 3: compute_queue_delay (计算队列时延)
            # (调用 find_compute_gap 探测最早可用时间，这是最精确的"读队列"方式)
            earliest_compute_start = node.find_compute_gap(current_time, 0.001)[0]
            compute_q_delay = max(0.0, earliest_compute_start - current_time)
            
            # 特征 4: comm_queue_delay (通信队列时延)
            earliest_comm_start = node.find_comm_gap(current_time, 0.001)[0] #
            comm_q_delay = max(0.0, earliest_comm_start - current_time)
            
            # 特征 5: is_ground_node (节点类型)
            is_ground = 1.0 if node.node_type == 'ground' else 0.0
            
            # 特征 6: current_link_count (当前可用邻居数)
            link_count = link_counts.get(node.node_id, 0)
            
            # 特征 7: is_source (动态注入)
            is_src = 1.0 if node.node_id == task.src else 0.0
            
            # 特征 8: is_destination (动态注入)
            is_dst = 1.0 if node.node_id == task.dst else 0.0
            
            features.append([
                energy_frac, 
                compute_norm, 
                min(compute_q_delay, MAX_QUEUE_DELAY_S) / MAX_QUEUE_DELAY_S, # 归一化
                min(comm_q_delay, MAX_QUEUE_DELAY_S) / MAX_QUEUE_DELAY_S,   # 归一化
                is_ground, 
                link_count / 10.0, # 假设最多10个邻居
                is_src, 
                is_dst
            ])
            
        return torch.tensor(features, dtype=torch.float32)

    def _get_edge_features_and_index(self, current_time: float):
        """
        计算 V1 边特征集 (Edge-V1) - 3 维
        [current_bw_norm, window_left_norm, edge_q_delay_norm]
        """
        edge_indices = []
        edge_features = []
        
        for edge in self.edges_list:
            # GNN 只应该看到“当前可用”的图
            bw, duration_left = edge.available_window(current_time) #
            if bw is None or bw <= 0:
                continue
                
            # --- V1 边特征 ---
            # 特征 1: current_physical_bw (归一化)
            current_bw_norm = bw / MAX_PHYSICAL_BW
            
            # 特征 2: window_duration_left (归一化)
            window_left = duration_left if duration_left is not None else 0.0
            window_left_norm = window_left / MAX_WINDOW_DURATION
            
            # 特征 3: edge_queue_delay (归一化)
            earliest_edge_start = edge.find_comm_gap(current_time, 0.001)[0] #
            edge_q_delay = max(0.0, earliest_edge_start - current_time)
            edge_q_delay_norm = min(edge_q_delay, MAX_QUEUE_DELAY_S) / MAX_QUEUE_DELAY_S
            
            # --- 边索引 (构建图) ---
            try:
                src_idx = self.node_to_idx[edge.src]
                dst_idx = self.node_to_idx[edge.dst]
            except KeyError:
                continue # 忽略不在映射表中的边
            
            edge_indices.append([src_idx, dst_idx])
            edge_features.append([current_bw_norm, window_left_norm, edge_q_delay_norm])
            
        if not edge_indices:
            # (如果网络完全断开，返回一个空图)
            return torch.empty((2, 0), dtype=torch.long), torch.empty((0, self.edge_dim), dtype=torch.float32)

        edge_index_tensor = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
        edge_features_tensor = torch.tensor(edge_features, dtype=torch.float32)
        
        return edge_index_tensor, edge_features_tensor

    def get_observation(self, task: Task, current_time: float) -> Data:
        """
        获取当前状态的 PyG Data 对象 (GNN 的最终输入)。
        """
        
        # 1. 获取 V1 节点特征
        node_features = self._get_node_features(task, current_time)
        
        # 2. 获取 V1 边特征和图结构
        edge_index, edge_features = self._get_edge_features_and_index(current_time)
        
        # 3. 封装为 PyG Data 对象
        data = Data(
            x=node_features,
            edge_index=edge_index,
            edge_attr=edge_features,
            num_nodes=len(self.nodes_list)
        )
        
        # (附加额外信息，供 Actor/Critic 使用，非 GNN 输入)
        data.task_src_idx = torch.tensor([self.node_to_idx[task.src]], dtype=torch.long)
        data.task_dst_idx = torch.tensor([self.node_to_idx[task.dst]], dtype=torch.long)
        
        return data