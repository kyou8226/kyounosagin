
# # # RL/path_generator.py
# # import networkx as nx

# # class PathCandidateGenerator:
# #     def __init__(self, network, Td, k_paths=10):
# #         self.network = network
# #         self.Td = Td
# #         self.k_paths = k_paths
        
# #         # 1. 构建基础静态图
# #         self.G_static = nx.DiGraph()
# #         self.G_static.add_nodes_from(network['nodes'].keys())
# #         for e in network['edges']:
# #             self.G_static.add_edge(e.src, e.dst, edge_obj=e)
            
# #         self.G_dynamic = self.G_static.copy()

# #     def update_graphs(self, current_time):
# #         """更新动态图权重"""
# #         self.G_dynamic = nx.DiGraph()
# #         self.G_dynamic.add_nodes_from(self.network['nodes'].keys())
        
# #         SPEED_OF_LIGHT = 300000.0
# #         HOP_PENALTY = 0.01     
# #         MIN_BW_THRESHOLD = 1e6 
        
# #         for edge in self.network['edges']:
# #             bw, _ = edge.available_window(current_time)
            
# #             if bw is not None and bw > MIN_BW_THRESHOLD:
# #                 dist = getattr(edge, 'distance_km', 1000.0)
# #                 if dist <= 0: dist = 1000.0
                
# #                 prop_delay = dist / SPEED_OF_LIGHT
                
# #                 # [优化] 权重公式：传播时延 + 跳数惩罚 + (1/带宽微调)
# #                 # 优先选带宽大的路
# #                 bw_factor = 1e9 / bw  # 1Gbps = 1.0, 100Mbps = 10.0
# #                 w = prop_delay + HOP_PENALTY + (bw_factor * 0.0001)
                
# #                 self.G_dynamic.add_edge(edge.src, edge.dst, weight=w)

# #     def generate_candidates(self, src, dst, avoid_nodes=None):
# #         """生成候选路径 (带熔断机制)"""
# #         if avoid_nodes is None: avoid_nodes = []
            
# #         if src not in self.G_dynamic or dst not in self.G_dynamic:
# #             return []
        
# #         valid_nodes = [n for n in self.G_dynamic.nodes if n not in avoid_nodes]
# #         subgraph = self.G_dynamic.subgraph(valid_nodes)

# #         candidates = []
# #         try:
# #             if not subgraph.has_node(src) or not subgraph.has_node(dst):
# #                 return []

# #             path_gen = nx.shortest_simple_paths(subgraph, src, dst, weight='weight')
            
# #             search_count = 0
# #             MAX_SEARCH_LIMIT = 200 
            
# #             for path in path_gen:
# #                 search_count += 1
                
# #                 if len(path) > 12: # 稍微放宽跳数限制
# #                     if search_count > MAX_SEARCH_LIMIT: break
# #                     continue
                
# #                 candidates.append(path)
                
# #                 if len(candidates) >= self.k_paths: break
# #                 if search_count > MAX_SEARCH_LIMIT: break
                    
# #         except (nx.NetworkXNoPath, nx.NodeNotFound):
# #             pass
            
# #         return candidates


# # RL/path_generator.py
# import networkx as nx
# import random

# class PathCandidateGenerator:
#     def __init__(self, network, Td, k_paths=10):
#         self.network = network
#         self.Td = Td
#         self.k_paths = k_paths # 建议设为 10 或 15
        
#         # 1. 静态图骨架
#         self.nodes = list(network['nodes'].keys())
        
#         # 维护两张图，适应不同目标
#         self.G_delay = nx.DiGraph()   # 权重 = 时延
#         self.G_capacity = nx.DiGraph() # 权重 = 1/带宽 (拥塞敏感)
        
#         self.G_delay.add_nodes_from(self.nodes)
#         self.G_capacity.add_nodes_from(self.nodes)

#     def update_graphs(self, current_time):
#         """
#         每 Td 更新一次图权重
#         """
#         SPEED_OF_LIGHT = 300000.0
#         HOP_PENALTY = 0.01     
#         MIN_BW_THRESHOLD = 1e6 
        
#         self.G_delay.clear_edges()
#         self.G_capacity.clear_edges()
        
#         for edge in self.network['edges']:
#             # 获取瞬时带宽
#             bw, _ = edge.available_window(current_time)
            
#             # 只有连通的边才加入图
#             if bw is not None and bw > MIN_BW_THRESHOLD:
#                 dist = getattr(edge, 'distance_km', 1000.0)
#                 if dist <= 0: dist = 1000.0
                
#                 # 1. 时延权重 (主要看物理距离)
#                 prop_delay = dist / SPEED_OF_LIGHT
#                 w_delay = prop_delay + HOP_PENALTY
                
#                 # 2. 容量权重 (带宽越大，权重越小，优先选宽路)
#                 # 使用倒数，加一个小常数防止除零
#                 w_cap = 1.0 / (bw / 1e9 + 0.001) 
                
#                 self.G_delay.add_edge(edge.src, edge.dst, weight=w_delay)
#                 self.G_capacity.add_edge(edge.src, edge.dst, weight=w_cap)

#     def generate_candidates(self, src, dst, avoid_nodes=None):
#         """
#         生成多样化候选路径 (组合拳策略)
#         """
#         if avoid_nodes is None: avoid_nodes = []
#         candidates = []
#         seen_paths = set() #用于去重
        
#         # 检查基本连通性
#         if src not in self.G_delay or dst not in self.G_delay:
#             return []
            
#         # 剔除避让节点
#         valid_nodes = [n for n in self.nodes if n not in avoid_nodes]
        
#         # 创建子图视图
#         sub_delay = self.G_delay.subgraph(valid_nodes)
#         sub_cap = self.G_capacity.subgraph(valid_nodes)
        
#         if not sub_delay.has_node(src) or not sub_delay.has_node(dst):
#             return []

#         # --- 策略 A: 最短时延路 (Standard KSP) ---
#         # 目标: 包含 KSP 的解空间，保证下限
#         # 数量: 30%
#         try:
#             k_delay = max(1, int(self.k_paths * 0.3))
#             gen = nx.shortest_simple_paths(sub_delay, src, dst, weight='weight')
#             count = 0
#             for path in gen:
#                 # 简单限制跳数，防止生成太离谱的长路径
#                 if len(path) > 15: continue
                
#                 t_path = tuple(path)
#                 if t_path not in seen_paths:
#                     candidates.append(path)
#                     seen_paths.add(t_path)
#                     count += 1
#                 if count >= k_delay: break
#         except: pass

#         # --- 策略 B: 最大带宽路 (Widest Path) ---
#         # 目标: 专门应对大象流，绕过低带宽瓶颈
#         # 数量: 30%
#         try:
#             k_cap = max(1, int(self.k_paths * 0.3))
#             gen = nx.shortest_simple_paths(sub_cap, src, dst, weight='weight')
#             count = 0
#             for path in gen:
#                 if len(path) > 15: continue
                
#                 t_path = tuple(path)
#                 if t_path not in seen_paths:
#                     candidates.append(path)
#                     seen_paths.add(t_path)
#                     count += 1
#                 if count >= k_cap: break
#         except: pass

#         # --- 策略 C: 随机扰动路 (Randomized Perturbation) ---
#         # 目标: 强行探索冷门路径，打破局部最优
#         # 数量: 剩余配额
#         remaining = self.k_paths - len(candidates)
#         if remaining > 0:
#             # 尝试多次扰动
#             for _ in range(remaining * 2): # 多试几次以防重复
#                 if len(candidates) >= self.k_paths: break
                
#                 # 复制一份临时的图
#                 # 注意: networkx 的 copy 是浅拷贝结构，但 edge data 是独立的字典，可以修改
#                 # 为了速度，我们只在 G_delay 上做文章
#                 temp_G = sub_delay.copy()
                
#                 # 随机选 20% 的边，把权重翻倍 (模拟拥堵)
#                 edges_to_penalize = random.sample(list(temp_G.edges()), k=int(temp_G.number_of_edges() * 0.2))
#                 for u, v in edges_to_penalize:
#                     temp_G[u][v]['weight'] *= 5.0 # 强力惩罚
                
#                 try:
#                     # 在扰动图上找最短路
#                     p = nx.shortest_path(temp_G, src, dst, weight='weight')
#                     t_path = tuple(p)
#                     if len(p) <= 16 and t_path not in seen_paths:
#                         candidates.append(p)
#                         seen_paths.add(t_path)
#                 except: pass

#         # 如果还不够，用无权重的最短路(最少跳数)补齐
#         if len(candidates) < self.k_paths:
#             try:
#                 gen_hops = nx.shortest_simple_paths(sub_delay, src, dst, weight=None)
#                 for p in gen_hops:
#                     if len(candidates) >= self.k_paths: break
#                     if len(p) > 16: continue
#                     t_path = tuple(p)
#                     if t_path not in seen_paths:
#                         candidates.append(p)
#                         seen_paths.add(t_path)
#             except: pass

#         return candidates


# RL/path_generator.py
import networkx as nx

class PathCandidateGenerator:
    def __init__(self, network, Td, k_paths=10):
        self.network = network
        self.Td = Td
        self.k_paths = k_paths
        
        # 1. 构建基础静态图
        self.G_static = nx.DiGraph()
        self.G_static.add_nodes_from(network['nodes'].keys())
        for e in network['edges']:
            self.G_static.add_edge(e.src, e.dst, edge_obj=e)
            
        self.G_dynamic = self.G_static.copy()

    def update_graphs(self, current_time):
        """更新动态图权重"""
        self.G_dynamic = nx.DiGraph()
        self.G_dynamic.add_nodes_from(self.network['nodes'].keys())
        
        SPEED_OF_LIGHT = 300000.0
        HOP_PENALTY = 0.01     
        MIN_BW_THRESHOLD = 1e6 
        
        for edge in self.network['edges']:
            bw, _ = edge.available_window(current_time)
            
            if bw is not None and bw > MIN_BW_THRESHOLD:
                dist = getattr(edge, 'distance_km', 1000.0)
                if dist <= 0: dist = 1000.0
                
                prop_delay = dist / SPEED_OF_LIGHT
                
                # [权重公式] 传播时延 + 跳数惩罚 + (1/带宽微调)
                bw_factor = 1e9 / bw 
                w = prop_delay + HOP_PENALTY + (bw_factor * 0.0001)
                
                self.G_dynamic.add_edge(edge.src, edge.dst, weight=w)

    def generate_candidates(self, src, dst, avoid_nodes=None):
        """
        生成候选路径 (增强版：惩罚互斥逻辑)
        """
        if avoid_nodes is None: avoid_nodes = []
            
        if src not in self.G_dynamic or dst not in self.G_dynamic:
            return []
        
        # 剔除避让节点
        valid_nodes = [n for n in self.G_dynamic.nodes if n not in avoid_nodes]
        subgraph = self.G_dynamic.subgraph(valid_nodes).copy() # 注意：必须 copy，因为我们要修改权重

        candidates = []
        
        try:
            if not subgraph.has_node(src) or not subgraph.has_node(dst):
                return []

            # --- [核心修改] 迭代惩罚寻路 ---
            for _ in range(self.k_paths):
                try:
                    # 1. 在当前图上找最短路
                    path = nx.shortest_path(subgraph, source=src, target=dst, weight='weight')
                    
                    if path not in candidates:
                        # 2. 只有合规的路径才加入 (简单跳数检查)
                        if len(path) <= 16:
                            candidates.append(path)
                    
                    # 3. [关键] 施加惩罚
                    # 将该路径上所有边的权重放大，迫使下一次寻找不同的路
                    # 放大系数 2.0~10.0 均可，这里选 5.0，既能避开，又不至于绕太远
                    PENALTY_FACTOR = 5.0
                    for i in range(len(path) - 1):
                        u, v = path[i], path[i+1]
                        if subgraph.has_edge(u, v):
                            old_w = subgraph[u][v]['weight']
                            # 更新权重：注意这是在 copy 的子图上改，不影响原图
                            subgraph[u][v]['weight'] = old_w * PENALTY_FACTOR
                            
                except nx.NetworkXNoPath:
                    break # 没路了，退出
                except Exception:
                    break

        except Exception as e:
            pass
            
        # 如果一条都找不到，返回空
        return candidates