# algorithm.py (已修复循环导入)
import torch
import numpy as np
import networkx as nx
import heapq
import itertools
import sys
import os

# --- [修复] 移除顶层的 RL 导入 ---
# (删除所有 RL.path_generator, RL.models 等导入)
# (我们稍后在需要它们的地方再导入)

# --- 1. 算法基类 ---
class RoutingAlgorithm:
    def __init__(self, network, Td):
        self.network = network
        self.Td = Td
        self._build_static_graph()
        self.G_uncompressed = nx.DiGraph()
        self.G_compressed = nx.DiGraph()
        self.gateway_satellites = set()
        for edge in self.network['edges']:
            if (edge.src in self.network['nodes'] and
                    edge.dst in self.network['nodes'] and
                    self.network['nodes'][edge.src].node_type == "satellite" and
                    self.network['nodes'][edge.dst].node_type == "ground"):
                self.gateway_satellites.add(edge.src)

    def _build_static_graph(self):
        self.G = nx.DiGraph()
        self.G.add_nodes_from(self.network['nodes'].keys())
        edges = [(e.src, e.dst) for e in self.network['edges']]
        self.G.add_edges_from(edges)

    def update_dynamic_graphs(self, current_time, task_compression_ratio=0.01):
        self.G_uncompressed.clear()
        self.G_compressed.clear()
        self.G_uncompressed.add_nodes_from(self.network['nodes'].keys())
        self.G_compressed.add_nodes_from(self.network['nodes'].keys())
        
        DATA_BENCHMARK = 1e9 
        ENERGY_PENALTY = 3600.0 
        ENERGY_THRESHOLD_RATIO = 0.2
        QUEUE_PENALTY_WEIGHT = 1.0
        HOP_BASE_COST = 5.0 

        for edge in self.network['edges']:
            bw, window_duration = edge.available_window(current_time)
            if bw is None or bw <= 0: continue

            base_latency_uncompressed = (DATA_BENCHMARK * 8.0) / bw
            base_latency_compressed = (DATA_BENCHMARK * task_compression_ratio * 8.0) / bw

            edge_start_time = edge.find_comm_gap(current_time, 0.001)[0]
            dst_node = self.network['nodes'][edge.dst]
            node_start_time = dst_node.find_comm_gap(current_time, 0.001)[0]
            earliest_arrival_at_dst = max(edge_start_time, node_start_time)

            queue_delay_penalty = max(0, earliest_arrival_at_dst - current_time)

            energy_penalty = 0.0
            if dst_node.node_type == "satellite":
                low_energy_threshold = dst_node.energy_capacity * ENERGY_THRESHOLD_RATIO
                if dst_node.energy < low_energy_threshold:
                    energy_penalty = ENERGY_PENALTY

            final_weight_uncompressed = base_latency_uncompressed + \
                                        (queue_delay_penalty * QUEUE_PENALTY_WEIGHT) + \
                                        energy_penalty + HOP_BASE_COST
            final_weight_compressed = base_latency_compressed + \
                                      (queue_delay_penalty * QUEUE_PENALTY_WEIGHT) + \
                                      energy_penalty + HOP_BASE_COST

            self.G_uncompressed.add_edge(edge.src, edge.dst, weight=final_weight_uncompressed)
            self.G_compressed.add_edge(edge.src, edge.dst, weight=final_weight_compressed)

    def find_path(self, task, current_time):
        raise NotImplementedError

    def _calculate_path_schedule(self, path, task, current_time, compute_node_id=None):
        # ... (此处省略 150 行，保持您之前的 _calculate_path_schedule 逻辑不变) ...
        # (确保您粘贴的是我们之前修正过的“遍历所有节点寻找最佳计算点”的版本)
        candidate_nodes = []
        path_nodes_refs = [self.network['nodes'][n_id] for n_id in path]
        compute_node_ids_on_path = {n.node_id for n in path_nodes_refs if n.compute_power > 0}
        if compute_node_id is not None:
            if compute_node_id in compute_node_ids_on_path:
                candidate_nodes = [compute_node_id]
        else:
            for node_id in path:
                if node_id in compute_node_ids_on_path:
                    candidate_nodes.append(node_id)
        if not candidate_nodes:
            return {}, float('inf'), 0, {}, {}, {}
        best_local_result = ( {}, float('inf'), 0, {}, {}, {} ) 
        for candidate in candidate_nodes:
            try: compute_index = path.index(candidate)
            except ValueError: continue
            min_bw_uncompressed = float('inf'); min_duration_uncompressed = float('inf'); valid_path_p1 = True
            for i in range(compute_index):
                edge, bw = self._get_edge_bandwidth(path[i], path[i+1], current_time)
                if edge is None or bw <= 0: valid_path_p1 = False; break
                _, w_dur = edge.available_window(current_time); w_dur = w_dur if w_dur is not None else 0
                dur = min(w_dur, self.Td)
                if dur < min_duration_uncompressed: min_duration_uncompressed = dur
                if bw < min_bw_uncompressed: min_bw_uncompressed = bw
            if not valid_path_p1: continue 
            min_bw_compressed = float('inf'); min_duration_compressed = float('inf'); valid_path_p2 = True
            for i in range(compute_index, len(path) - 1):
                edge, bw = self._get_edge_bandwidth(path[i], path[i+1], current_time)
                if edge is None or bw <= 0: valid_path_p2 = False; break
                _, w_dur = edge.available_window(current_time); w_dur = w_dur if w_dur is not None else 0
                dur = min(w_dur, self.Td)
                if dur < min_duration_compressed: min_duration_compressed = dur
                if bw < min_bw_compressed: min_bw_compressed = bw
            if not valid_path_p2: continue
            max_chunk_p1 = float('inf')
            if compute_index > 0: 
                if min_bw_uncompressed != float('inf'):
                     max_chunk_p1 = (min_duration_uncompressed * min_bw_uncompressed) / 8.0
            max_chunk_p2 = float('inf')
            if compute_index < len(path) - 1:
                if min_bw_compressed != float('inf'):
                    raw_capacity = (min_duration_compressed * min_bw_compressed) / 8.0
                    if task.compression_ratio > 0.0001:
                        max_chunk_p2 = raw_capacity / task.compression_ratio
            max_data_in_Td = min(max_chunk_p1, max_chunk_p2)
            if max_data_in_Td == float('inf') and compute_index != 0 and compute_index != len(path)-1: continue
            chunk_size_to_plan = min(task.remaining_data_size, max_data_in_Td)
            if chunk_size_to_plan == float('inf'): chunk_size_to_plan = task.remaining_data_size
            if chunk_size_to_plan <= 0.001: continue
            sim_comm_slots = {}; sim_comp_slots = {}; sim_energy = {}; curr_t = current_time; sim_failed = False
            for i in range(compute_index):
                src, dst = path[i], path[i+1]
                edge, bw = self._get_edge_bandwidth(src, dst, current_time)
                tx_dur = (chunk_size_to_plan * 8.0) / bw
                if tx_dur < 0.001: tx_dur = 0.001
                gap_edge = edge.find_comm_gap(curr_t, tx_dur)
                gap_node = self.network['nodes'][dst].find_comm_gap(curr_t, tx_dur)
                start_t = max(gap_edge[0], gap_node[0])
                if start_t == float('inf'): sim_failed = True; break
                sim_comm_slots[f"{src}->{dst}"] = (start_t, start_t + tx_dur)
                curr_t = start_t + tx_dur
            if sim_failed: continue
            comp_node = self.network['nodes'][candidate]
            workload = chunk_size_to_plan * task.compute_workload
            comp_dur = workload / comp_node.compute_power
            if comp_dur < 0.001: comp_dur = 0.001
            if comp_node.node_type == "satellite":
                e_cost = comp_dur * comp_node.compute_power_draw_watts
                if comp_node.energy < e_cost: sim_failed = True
            else: e_cost = 0
            if sim_failed: continue 
            sim_energy[candidate] = e_cost
            c_gap = comp_node.find_compute_gap(curr_t, comp_dur)
            if c_gap[0] == float('inf'): sim_failed = True; continue
            sim_comp_slots[candidate] = (c_gap[0], c_gap[0] + comp_dur)
            curr_t = c_gap[0] + comp_dur
            compressed_size = chunk_size_to_plan * task.compression_ratio
            for i in range(compute_index, len(path) - 1):
                src, dst = path[i], path[i+1]
                edge, bw = self._get_edge_bandwidth(src, dst, current_time)
                tx_dur = (compressed_size * 8.0) / bw
                if tx_dur < 0.001: tx_dur = 0.001
                gap_edge = edge.find_comm_gap(curr_t, tx_dur)
                gap_node = self.network['nodes'][dst].find_comm_gap(curr_t, tx_dur)
                start_t = max(gap_edge[0], gap_node[0])
                if start_t == float('inf'): sim_failed = True; break
                sim_comm_slots[f"{src}->{dst}"] = (start_t, start_t + tx_dur)
                curr_t = start_t + tx_dur
            if sim_failed: continue
            total_lat = curr_t - current_time
            if comp_node.node_type == "ground": total_lat += 1000.0 # [重要] 保留地面计算惩罚
            if total_lat < best_local_result[1]:
                best_local_result = (
                    {candidate: 1.0}, total_lat, chunk_size_to_plan,
                    sim_comp_slots, sim_comm_slots, sim_energy
                )
        return best_local_result

    def _get_edge_bandwidth(self, src_id, dst_id, current_time):
        edge = next((e for e in self.network['edges'] if e.src == src_id and e.dst == dst_id), None)
        if edge is None: return None, 0
        bw, _ = edge.available_window(current_time)
        if bw is None or bw <= 0: return None, 0
        return edge, bw

    def _schedule_task(self, task):
        for node_id, (start, end) in task.planned_compute_slots.items():
            if node_id in self.network['nodes']:
                node = self.network['nodes'][node_id]
                node.add_compute_task(start, end)
                if node_id in task.planned_energy_costs:
                    node.deduct_energy(task.planned_energy_costs[node_id])
        for edge_key, (start, end) in task.planned_comm_slots.items():
            try:
                src_id, dst_id = edge_key.split("->")
                edge = next((e for e in self.network['edges'] if e.src == src_id and e.dst == dst_id), None)
                if edge: edge.add_comm_task(start, end)
                if dst_id in self.network['nodes']:
                    self.network['nodes'][dst_id].add_comm_task(start, end)
            except ValueError: pass

class GreedyHopAlgorithm(RoutingAlgorithm):
    def find_path(self, task, current_time): pass

# --- [修改] KSP (带硬剪枝) ---
class K_ShortestPaths_SmartCompute_Algorithm(RoutingAlgorithm):
    def __init__(self, network, Td, k_paths=3):
        super().__init__(network, Td)
        self.k_paths = k_paths
        print(f"  K_ShortestPaths 算法已初始化 (K={k_paths})")

    def find_path(self, task, current_time):
        task.reset_for_new_planning()
        candidate_paths = []
        
        try:
            min_hops = nx.shortest_path_length(self.G_uncompressed, source=task.src, target=task.dst)
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            task.path = []
            return

        MAX_DETOUR_HOPS = 4
        dynamic_max_hops = min_hops + MAX_DETOUR_HOPS

        try:
            paths_generator = nx.shortest_simple_paths(
                self.G_uncompressed, source=task.src, target=task.dst, weight='weight'
            )
            search_limit = self.k_paths * 20
            searched_count = 0
            for path in paths_generator:
                searched_count += 1
                if (len(path) - 1) > dynamic_max_hops: continue 
                candidate_paths.append(path)
                if len(candidate_paths) >= self.k_paths: break
                if searched_count >= search_limit: break
        except (nx.NetworkXNoPath, nx.NodeNotFound): pass

        if not candidate_paths:
            task.path = []
            return

        best_path = []
        best_latency = float('inf')
        best_planned_chunk_size = 0.0
        best_result_tuple = None

        for path in candidate_paths:
            result = self._calculate_path_schedule(path, task, current_time, compute_node_id=None)
            (f_split, total_latency, planned_chunk, _, _, _) = result
            if planned_chunk > 0.001:
                if total_latency < best_latency:
                    best_latency = total_latency
                    best_path = path
                    best_result_tuple = result
                    best_planned_chunk_size = planned_chunk

        if best_result_tuple:
            (f_split, total_latency, planned_chunk, 
             comp_slots, comm_slots, energy_costs) = best_result_tuple
             
            task.path = best_path
            task.compute_split = f_split
            task.calculated_latency = total_latency
            task.planned_chunk_size = planned_chunk
            task.planned_compute_slots = comp_slots
            task.planned_comm_slots = comm_slots
            task.planned_energy_costs = energy_costs
            
            # --- [修复] 标签逻辑 ---
            if planned_chunk > 0.001:
                if f_split:
                    compute_node_id = list(f_split.keys())[0]
                    comp_node = self.network['nodes'][compute_node_id]
                    if comp_node.node_type == "ground":
                        task.compression_type_this_chunk = "ground"
                    else:
                        task.compression_type_this_chunk = "on_orbit"
                else:
                    task.compression_type_this_chunk = "ground"
            else:
                task.compression_type_this_chunk = "none"
        else:
             task.path = []
             task.compression_type_this_chunk = "none"

# --- [修复] 延迟导入 RL 模块 ---
try:
    # 尝试导入 torch_geometric，如果失败，则无法定义 SchemeD
    from torch_geometric.data import Data
    PYG_AVAILABLE = True
except ImportError:
    PYG_AVAILABLE = False

if PYG_AVAILABLE:
    class SchemeD_Inference_Algorithm(RoutingAlgorithm):
        """
        [新] 方案 D (GNN 路径嵌入选择器) 的推理算法。
        """
        def __init__(self, 
                     network, 
                     Td, 
                     actor_model_path: str,
                     k_paths: int = 10,
                     node_dim: int = 5,
                     edge_dim: int = 3,
                     hidden_dim: int = 128
                     ):
            
            # --- [修复] 在函数内部进行导入 ---
            from RL.path_generator import PathCandidateGenerator
            from RL.models.gnn_encoder import GNNEncoder
            from RL.models.path_encoder import PathEncoder
            from RL.models.policy_net import PolicyNet
            from RL.gnn_observer import GraphObserver
            
            super().__init__(network, Td)
            print(f"--- 初始化 方案 D (GNN 选择器) 推理算法 ---")
            
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            self.observer = GraphObserver(network)
            self.path_generator = PathCandidateGenerator(network, Td, k_paths=k_paths)
            self.gnn_encoder = GNNEncoder(node_dim=node_dim, edge_dim=edge_dim, hidden_dim=hidden_dim).to(self.device)
            self.path_encoder = PathEncoder(embedding_dim=hidden_dim, pooling_type="attention").to(self.device)
            heuristic_dim = 3 
            fused_dim = hidden_dim + heuristic_dim
            self.actor_net = PolicyNet(fused_feature_dim=fused_dim, hidden_dim=64).to(self.device)
            
            # (省略加载权重的逻辑)
            
        def find_path(self, task, current_time):
            # (推理逻辑需适配 V2 架构)
            pass