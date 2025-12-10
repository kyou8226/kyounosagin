# RL/heuristic_extractor.py
import torch
from typing import List, Dict, Any

# 导入您的模拟器类
from topology_generation import Node, Edge

class HeuristicExtractor:
    """
    轻量级启发式特征提取器。
    
    负责以极低的计算成本（不调用 _calculate_path_schedule）
    为 K 条路径提取“常识性”特征。
    """
    
    def __init__(self, network: Dict[str, Any]):
        self.network = network
        self.nodes_dict = network['nodes']
        
        # --- 关键优化：构建边查找字典 ---
        # network['edges'] 是一个列表，
        # 遍历它来找边 O(N^2) 太慢。
        # 我们创建一个 O(1) 查找字典。
        self.edge_lookup: Dict[tuple, Edge] = {}
        for edge in network['edges']:
            self.edge_lookup[(edge.src, edge.dst)] = edge
            
        # 我们将提取 3 个启发式特征
        self.feature_dim = 3
        print(f"HeuristicExtractor (V1) 已初始化。特征维度={self.feature_dim}")

    def get_edge(self, src_id: str, dst_id: str) -> Edge:
        """快速从查找字典中获取边对象"""
        return self.edge_lookup.get((src_id, dst_id))

    def extract_features(self, 
                         paths: List[List[str]], 
                         current_time: float) -> torch.Tensor:
        """
        为 K 条路径提取 [K, 3] 的特征矩阵。
        
        特征 [hop_count, physical_bottleneck_bw, compute_node_count]
        """
        
        # (使用 topology_generation.py 中的最大值 作为参考)
        MAX_PHYSICAL_BW = 100e9 #
        
        k_features = []
        
        for path in paths:
            if not path or len(path) < 2:
                # (如果路径无效，添加 0 特征)
                k_features.append([0.0] * self.feature_dim)
                continue

            # --- 特征 1: Hop Count (跳数) ---
            # (归一化，假设 15 跳是合理上限)
            hop_count = (len(path) - 1) / 15.0
            
            # --- 特征 2: Physical Bottleneck BW (物理瓶颈带宽) ---
            # (只检查当前时刻的物理窗口，不看队列)
            min_bw = float('inf')
            
            # --- 特征 3: Compute Node Count (路径上的计算节点数) ---
            compute_nodes = 0.0

            # 遍历节点
            for node_id in path:
                node = self.nodes_dict.get(node_id)
                if node and node.compute_power > 0: #
                    compute_nodes += 1
            
            # 遍历边
            for i in range(len(path) - 1):
                src, dst = path[i], path[i+1]
                edge = self.get_edge(src, dst)
                
                if not edge:
                    min_bw = 0.0 # 路径断开
                    break
                
                bw, _ = edge.available_window(current_time) #
                
                if bw is None or bw <= 0:
                    min_bw = 0.0 # 路径断开 (窗口关闭)
                    break
                
                if bw < min_bw:
                    min_bw = bw

            # (归一化)
            physical_bottleneck_bw = min_bw / MAX_PHYSICAL_BW
            compute_node_count_norm = compute_nodes / len(path) # (计算节点占路径的比例)
            
            k_features.append([hop_count, physical_bottleneck_bw, compute_node_count_norm])

        return torch.tensor(k_features, dtype=torch.float32)