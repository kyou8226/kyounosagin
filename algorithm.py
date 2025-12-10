# LLM/algorithm.py
import numpy as np
import networkx as nx
import math
import heapq
import itertools
import sys
import os

# --- 1. 算法基类 ---
class RoutingAlgorithm:
    def __init__(self, network, Td):
        self.network = network
        self.Td = Td
        self._build_static_graph()
        self.G_uncompressed = nx.DiGraph()
        self.G_compressed = nx.DiGraph()
        
        # 识别网关节点 (S -> G 的边缘)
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

    def get_edge_capacity(self, edge, current_time, min_chunk_size=1e6):
        """
        [核心功能] 计算链路在当前时刻之后的剩余传输容量 (Bytes)。
        """
        total_capacity = 0.0
        # 遍历预计算好的窗口 [(start, end, bw), ...]
        for (start, end, bw) in edge.windows:
            # 有效区间 = [max(current, start), end]
            valid_start = max(current_time, start)
            
            if valid_start < end:
                duration = end - valid_start
                # 容量(Bytes) = 时长(s) * 带宽(bps) / 8
                capacity = (duration * bw) / 8.0
                total_capacity += capacity
        
        # 过滤掉碎渣容量
        if total_capacity < min_chunk_size:
            return 0.0
        return total_capacity

    def update_dynamic_graphs(self, current_time, task_compression_ratio=0.01):
        """
        [核心功能] 根据当前网络状态更新动态加权图。       
        权重包含：传播时延、传输时延、排队惩罚、能量惩罚。
        """
        self.G_uncompressed.clear()
        self.G_compressed.clear()
        self.G_uncompressed.add_nodes_from(self.network['nodes'].keys())
        self.G_compressed.add_nodes_from(self.network['nodes'].keys())
        
        # 常数定义
        DATA_BENCHMARK = 1e9  # 基准数据量 1GB
        ENERGY_PENALTY = 3600.0 
        ENERGY_THRESHOLD_RATIO = 0.2
        QUEUE_PENALTY_WEIGHT = 1.0
        HOP_BASE_COST = 20.0 
        SPEED_OF_LIGHT = 300000.0 # km/s

        for edge in self.network['edges']:
            # 1. 检查连通性 (通过容量判断)
            cap = self.get_edge_capacity(edge, current_time)
            if cap <= 0: continue
            
            # 为了计算传输时延，我们需要一个瞬时带宽
            bw, _ = edge.available_window(current_time)
            if bw is None or bw <= 0: 
                # 兜底：如果当前不在窗口内但未来有容量，给一个估算值避免除零
                bw = 1e9 

            # 2. 传播时延 (基于 Skyfield 实时距离)
            dist = getattr(edge, 'distance_km', 1000.0)
            if dist <= 0: dist = 1000.0
            prop_delay = dist / SPEED_OF_LIGHT

            # 3. 传输时延 (基于基准数据量)
            trans_latency_uncompressed = (DATA_BENCHMARK * 8.0) / bw
            trans_latency_compressed = (DATA_BENCHMARK * task_compression_ratio * 8.0) / bw

            # 4. 排队时延惩罚
            # 查找链路何时空闲
            edge_start_time = edge.find_comm_gap(current_time, 0.001)[0]
            # 查找目的节点何时空闲
            dst_node = self.network['nodes'][edge.dst]
            node_start_time = dst_node.find_comm_gap(current_time, 0.001)[0]
            
            earliest_arrival = max(edge_start_time, node_start_time)
            queue_delay_penalty = max(0, earliest_arrival - current_time)

            # 5. 能量状态惩罚
            energy_penalty = 0.0
            if dst_node.node_type == "satellite":
                low_energy_threshold = dst_node.energy_capacity * ENERGY_THRESHOLD_RATIO
                if dst_node.energy < low_energy_threshold:
                    energy_penalty = ENERGY_PENALTY

            # 6. 综合权重
            w_uc = (prop_delay + trans_latency_uncompressed + 
                    (queue_delay_penalty * QUEUE_PENALTY_WEIGHT) + 
                    energy_penalty + HOP_BASE_COST)
                    
            w_c = (prop_delay + trans_latency_compressed + 
                   (queue_delay_penalty * QUEUE_PENALTY_WEIGHT) + 
                   energy_penalty + HOP_BASE_COST)

            self.G_uncompressed.add_edge(edge.src, edge.dst, weight=w_uc)
            self.G_compressed.add_edge(edge.src, edge.dst, weight=w_c)

    def find_path(self, task, current_time, avoid_nodes=None):
        raise NotImplementedError

    def _calculate_path_schedule(self, path, task, current_time, compute_node_id=None):
        """
        [核心功能] 给定一条路径，计算具体的传输和计算时间表。
        """
        candidate_nodes = []
        
        # 1. 确定可能的计算节点
        path_nodes_refs = [self.network['nodes'][n_id] for n_id in path]
        compute_node_ids_on_path = {n.node_id for n in path_nodes_refs if n.compute_power > 0}
        
        if compute_node_id is not None:
            if compute_node_id in compute_node_ids_on_path:
                candidate_nodes = [compute_node_id]
        else:
            # 默认尝试路径上所有能计算的节点
            for node_id in path:
                if node_id in compute_node_ids_on_path:
                    candidate_nodes.append(node_id)
        
        if not candidate_nodes:
            # 无解
            return {}, float('inf'), 0, {}, {}, {}
        best_score = float('inf')
        best_local_result = ( {}, float('inf'), 0, {}, {}, {} ) 
        SPEED_OF_LIGHT = 300000.0

        for candidate in candidate_nodes:
            try: compute_index = path.index(candidate)
            except ValueError: continue
            
            # --- A. 链路容量检查 ---
            min_bw = float('inf')
            valid_path = True
            
            for i in range(len(path) - 1):
                edge = self._get_edge(path[i], path[i+1])
                if not edge: 
                    valid_path = False; break
                
                cap = self.get_edge_capacity(edge, current_time)
                if cap < 1e6: # 至少要有 1MB 容量 
                    valid_path = False; break
                
                bw, _ = edge.available_window(current_time)
                if bw and bw > 0:
                    min_bw = min(min_bw, bw)
                else:
                    min_bw = min(min_bw, 1e9)

            if not valid_path: continue

            # --- [修复] 时间片切分 (Time Slicing) ---
            # 限制单次最大传输时长，防止大象流独占链路
            MAX_TX_DURATION = 60.0 # 每次最多传 60秒 的数据
            
            max_chunk_by_time = (min_bw * MAX_TX_DURATION) / 8.0
            # Chunk 不能超过剩余数据量，也不能超过时间片限制
            max_chunk = min(task.remaining_data_size, max_chunk_by_time)
            
            if max_chunk <= 0.001: continue
            
            # --- B. 调度模拟 ---
            sim_comm = {}
            sim_comp = {}
            sim_eng = {}
            curr_t = current_time
            failed = False
            
            # [超时判定放宽]
            # 如果任务有 Deadline，严格遵守；否则允许较长时间排队（例如 3小时）
            TIMEOUT_LIMIT = task.deadline if task.deadline > 0 else (current_time + 10800.0)
            
            # [阶段 1: 源 -> 计算节点 (未压缩)]
            for i in range(compute_index):
                src, dst = path[i], path[i+1]
                edge = self._get_edge(src, dst)
                bw, _ = edge.available_window(curr_t)
                if not bw: bw = 1e9 # 估算
                
                dist = getattr(edge, 'distance_km', 1000.0)
                prop_delay = dist / SPEED_OF_LIGHT
                
                tx_dur = (max_chunk * 8.0) / bw
                
                # 找空隙
                gap_edge = edge.find_comm_gap(curr_t, tx_dur)
                gap_node = self.network['nodes'][dst].find_comm_gap(curr_t + prop_delay, tx_dur)
                
                start_t = max(gap_edge[0], gap_node[0] - prop_delay)
                
                # [关键] 超时检查
                if start_t > TIMEOUT_LIMIT: 
                    failed = True; break
                
                sim_comm[f"{src}->{dst}"] = (start_t, start_t + tx_dur)
                curr_t = start_t + tx_dur + prop_delay
            
            if failed: continue

            # [阶段 2: 计算]
            comp_node_obj = self.network['nodes'][candidate]
            workload = max_chunk * task.compute_workload
            comp_dur = workload / comp_node_obj.compute_power
            
            # 能量检查 (如果是卫星)
            e_cost = 0.0
            if comp_node_obj.node_type == "satellite":
                p_comp = getattr(comp_node_obj, 'compute_power_draw_watts', 100.0)
                e_cost = comp_dur * p_comp
                if comp_node_obj.energy < e_cost: 
                    failed = True
            if failed: continue
            
            sim_eng[candidate] = e_cost
            
            c_gap = comp_node_obj.find_compute_gap(curr_t, comp_dur)
            if c_gap[0] > TIMEOUT_LIMIT:
                failed = True; continue
            
            sim_comp[candidate] = (c_gap[0], c_gap[0] + comp_dur)
            curr_t = c_gap[0] + comp_dur

            # [阶段 3: 计算节点 -> 目的 (压缩后)]
            compressed_size = max_chunk * task.compression_ratio
            
            for i in range(compute_index, len(path) - 1):
                src, dst = path[i], path[i+1]
                edge = self._get_edge(src, dst)
                bw, _ = edge.available_window(curr_t)
                if not bw: bw = 1e9
                
                dist = getattr(edge, 'distance_km', 1000.0)
                prop_delay = dist / SPEED_OF_LIGHT
                
                tx_dur = (compressed_size * 8.0) / bw
                
                gap_edge = edge.find_comm_gap(curr_t, tx_dur)
                gap_node = self.network['nodes'][dst].find_comm_gap(curr_t + prop_delay, tx_dur)
                
                start_t = max(gap_edge[0], gap_node[0] - prop_delay)
                
                if start_t > TIMEOUT_LIMIT: 
                    failed = True; break
                
                sim_comm[f"{src}->{dst}"] = (start_t, start_t + tx_dur)
                curr_t = start_t + tx_dur + prop_delay
            
            if failed: continue
            
            # 比较最优解
            total_lat = curr_t - current_time
            physical_latency = curr_t - current_time
            decision_score = physical_latency
            
            # 评分偏好：优先选择地面处理（如果时间允许），避免消耗卫星能量
            # 或者反过来，为了减少下行链路拥堵，优先星上处理
            # 这里保持原逻辑：稍微惩罚地面处理，鼓励星上处理（如果能快的话）
            if comp_node_obj.node_type == "ground":
                decision_score += 10.0 # 软性惩罚，鼓励星上计算

            if decision_score < best_score:
                best_score = decision_score
                best_local_result = (
                    {candidate: 1.0}, 
                    physical_latency,
                    max_chunk,        
                    sim_comp,         
                    sim_comm,         
                    sim_eng           
                )
        return best_local_result

    def _get_edge(self, src, dst):
        for e in self.network['edges']:
            if e.src == src and e.dst == dst:
                return e
        return None

# --- KSP 算法 (带避让) ---
class K_ShortestPaths_SmartCompute_Algorithm(RoutingAlgorithm):
    def __init__(self, network, Td, k_paths=5):
        super().__init__(network, Td)
        self.k_paths = k_paths
        print(f"  K_ShortestPaths 算法已初始化 (K={k_paths})")

    def find_path(self, task, current_time, avoid_nodes=None):
        task.reset_for_new_planning()
        
        # 1. 构建搜索图 (剔除避让节点)
        if avoid_nodes:
            valid_nodes = [n for n in self.G_uncompressed.nodes if n not in avoid_nodes]
            G_search = self.G_uncompressed.subgraph(valid_nodes)
        else:
            G_search = self.G_uncompressed

        candidate_paths = []
        try:
            # 检查连通性
            if not G_search.has_node(task.src) or not G_search.has_node(task.dst):
                task.path = []; return
                
            # KSP 搜索
            paths_generator = nx.shortest_simple_paths(
                G_search, source=task.src, target=task.dst, weight='weight'
            )
            
            # 取前 K 条
            count = 0
            for path in paths_generator:
                if len(path) > 20: continue # 跳数过大丢弃
                candidate_paths.append(path)
                count += 1
                if count >= self.k_paths: break
                
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            task.path = []
            return

        if not candidate_paths:
            task.path = []
            return

        # 2. 在 K 条路径中选择最佳
        best_path = []
        best_latency = float('inf')
        best_result_tuple = None

        for path in candidate_paths:
            result = self._calculate_path_schedule(path, task, current_time)
            (_, total_latency, planned_chunk, _, _, _) = result
            
            # 只有当 planned_chunk > 0 时才认为有效
            if planned_chunk > 0.001 and total_latency < best_latency:
                best_latency = total_latency
                best_path = path
                best_result_tuple = result

        # 3. 应用最佳结果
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
            
            if planned_chunk > 0.001:
                if f_split:
                    cid = list(f_split.keys())[0]
                    cnode = self.network['nodes'][cid]
                    task.compression_type_this_chunk = "ground" if cnode.node_type=="ground" else "on_orbit"
                else:
                    task.compression_type_this_chunk = "ground" 
            else:
                task.compression_type_this_chunk = "none"
        else:
             task.path = []

# LLM/coleo_algorithm.py

