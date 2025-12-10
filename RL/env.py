# RL/env.py
import torch
import networkx as nx
import numpy as np
from copy import deepcopy
from typing import List, Dict, Any, Tuple, Optional
import gym
from gym import spaces

# --- 导入您的仿真器组件 ---
from topology_generation import generate_topology, Node, Edge
from simulator import Simulator
from task import Task, load_tasks_from_csv
from utils import recharge_satellite #

# --- 导入我们新构建的 RL 模块 ---
from RL.gnn_observer import GraphObserver
from RL.heuristic_extractor import HeuristicExtractor
# (KSP 算法用于生成候选)
from algorithm_backup import K_ShortestPaths_SmartCompute_Algorithm as KSPAlgorithm
# (我们需要 KSP 的 _calculate_path_schedule 来计算奖励)
from algorithm_backup import RoutingAlgorithm as BaseAlgorithm 

# (我们需要一个路径生成器)
# (我们将 KSP 算法包装一下，使其只生成路径)
class PathCandidateGenerator:
    def __init__(self, network: Dict, Td: float, k: int):
        self.k = k
        # (我们借用 KSP 算法的图更新逻辑)
        self.ksp_instance = KSPAlgorithm(network, Td, k_paths=k) #
        
    def update_graphs(self, current_time: float, comp_ratio: float):
        #
        self.ksp_instance.update_dynamic_graphs(current_time, comp_ratio)
        
    def generate_candidates(self, src: str, dst: str) -> List[List[str]]:
        paths = []
        try:
            # (使用 KSP 算法的 G_uncompressed 图)
            graph = self.ksp_instance.G_uncompressed
            paths_gen = nx.shortest_simple_paths(graph, src, dst, weight='weight')
            
            for path in paths_gen:
                paths.append(path)
                if len(paths) >= self.k:
                    break
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            pass
        return paths

class SatelliteEnv(gym.Env):
    """
    V1 版卫星网络 Gym 封装环境
    
    它将 Simulator 包装为 PPO 可以交互的
    "事件驱动" (逐任务决策) 环境。
    """
    
    def __init__(self, 
                 all_tasks: List[Task], 
                 config: Dict[str, Any],
                 k_paths: int = 10):
        
        super(SatelliteEnv, self).__init__()
        
        # --- 1. 基础配置 ---
        self.all_tasks = all_tasks
        self.Td = config.get("Td", 60.0)
        self.total_time = config.get("total_time", 8000.0)
        self.k_paths = k_paths
        
        # --- 2. 核心组件 (占位) ---
        self.simulator: Optional[Simulator] = None
        self.observer: Optional[GraphObserver] = None
        self.path_generator: Optional[PathCandidateGenerator] = None
        self.heuristic_extractor: Optional[HeuristicExtractor] = None
        self.reward_evaluator: Optional[BaseAlgorithm] = None # (用于调用 _calculate_path_schedule)
        
        # --- 3. 运行时状态 ---
        self.current_task_queue: List[Task] = []
        self.current_task_idx: int = 0
        self.current_k_paths: List[List[str]] = []
        
        # --- 4. 定义 Gym 接口 (Action Space) ---
        # 我们的动作是：从 K 条路径中选一条 (0, 1, ..., K-1)
        self.action_space = spaces.Discrete(self.k_paths)
        
        # (Observation Space 比较复杂，我们先用 Dict 占位)
        # (它是一个 (PyG Data, Heuristic Tensor) 的元组)
        self.observation_space = spaces.Dict({})

    def reset(self) -> Tuple[Any, Any]:
        """
        重置环境：
        1. 重建拓扑
        2. 重置所有任务状态
        3. 新建仿真器和 RL 工具
        4. 运行到第一个 Td 触发点，返回第一个观察
        """
        # 1. 重置拓扑 (清除之前的占用)
        nodes, edges = generate_topology() #
        network = {'nodes': {n.node_id: n for n in nodes}, 'edges': edges}
        
        # 2. 重置 RL 工具
        self.observer = GraphObserver(network) #
        self.path_generator = PathCandidateGenerator(network, self.Td, self.k_paths)
        self.heuristic_extractor = HeuristicExtractor(network)
        self.reward_evaluator = BaseAlgorithm(network, self.Td) #

        # 3. 重置任务 (恢复出厂设置)
        self.sim_tasks = deepcopy(self.all_tasks)
        for t in self.sim_tasks:
            t.reset_for_new_planning() #
            t.remaining_data_size = t.original_data_size #
            t.completed = False

        # 4. 初始化仿真器
        # (我们传入一个虚拟算法，因为决策由 PPO 做出)
        dummy_alg = BaseAlgorithm(network, self.Td)
        self.simulator = Simulator(
            network=network,
            tasks=self.sim_tasks,
            algorithm_instance=dummy_alg,
            Td=self.Td,
            time_step=1.0, # (我们只在 Td 边界跳跃)
            total_time=self.total_time
        ) #
        
        # 5. 推进到第一个有任务的时间点
        obs, done = self._advance_to_next_decision_point()
        
        if done or obs is None:
             raise RuntimeError("环境在 reset 时未能找到任何任务。")
             
        # (obs 是一个 (pyg_data, heuristic_features) 元组)
        return obs

    def step(self, action_k_index: int) -> Tuple[Any, float, bool, Dict]:
        """
        执行 PPO 的决策（一个动作索引）
        1. 获取被选中的路径
        2. 调用 "昂贵" 的 _calculate_path_schedule 计算奖励
        3. 将资源占用应用到仿真器
        4. 返回下一个任务的观察
        """
        
        # --- 1. 获取当前上下文 ---
        current_task = self.current_task_queue[self.current_task_idx]
        current_time = self.simulator.current_time
        
        if action_k_index >= len(self.current_k_paths):
            # (PPO 选了一个无效索引，例如 K=15 但只有 3 条路)
            chosen_path = [] # 视作无效路径
        else:
            chosen_path = self.current_k_paths[action_k_index]

        # --- 2. 执行与奖励 (昂贵验证) ---
        reward = 0.0
        info = {'chunk_size': 0.0, 'latency': float('inf'), 'success': False}

        if chosen_path:
            # [关键] 调用高精度评估器
            (f_split, latency, chunk, 
             comp_slots, comm_slots, 
             energy_costs) = self.reward_evaluator._calculate_path_schedule(
                chosen_path, current_task, current_time
            ) #
            
            if chunk > 0.001:
                # --- 2a. 规划成功 ---
                info['success'] = True
                info['chunk_size'] = chunk
                info['latency'] = latency
            #     # env.py - step (修改版)
            #     (f_split, latency, chunk, ...) = self.reward_evaluator._calculate_path_schedule(...)
            #     planned_arrival = self.simulator.current_time + latency

            # if planned_arrival > self.total_time:
            #     # 方案无效，给予最大惩罚
            #     reward = -100.0 
            #     info['success'] = False
            # else:
            #     # 方案有效
            #     reward = (chunk / 1e9) - (latency / 10.0)
    # ... (应用资源)
                # (计算奖励：我们希望 Chunk 大，Latency 小)
                # (这个奖励函数是 PPO 调优的关键)
                reward = (chunk / 1e9) - (latency / 10.0) # (例如: 1GB = +1, 10s = -1)
                
                # [关键] 将决策应用到仿真器，影响后续状态
                current_task.path = chosen_path
                current_task.planned_compute_slots = comp_slots
                current_task.planned_comm_slots = comm_slots
                current_task.planned_energy_costs = energy_costs
                
                self.simulator._schedule_task(current_task) #
                
                # (更新任务状态)
                current_task.remaining_data_size -= chunk #
                if current_task.remaining_data_size <= 0.001:
                    current_task.completed = True
            else:
                # --- 2b. 规划失败 (路径不可行) ---
                reward = -5.0 # (例如: 路径无效惩罚)
        else:
            # --- 2c. 规划失败 (无路可选) ---
            reward = -10.0 # (例如: K=0 惩罚)

        # --- 3. 推进到下一个状态 (下一个任务) ---
        self.current_task_idx += 1
        
        done = False
        next_obs = None
        
        if self.current_task_idx < len(self.current_task_queue):
            # 3a. 本批次还有任务：准备下一个观察
            next_task = self.current_task_queue[self.current_task_idx]
            next_obs = self._get_observation_for_task(next_task, current_time)
        else:
            # 3b. 本批次已完成：快进到下一个 Td 周期
            next_obs, done = self._advance_to_next_decision_point()
            
        return next_obs, reward, done, info

    def _get_observation_for_task(self, task: Task, current_time: float) -> Tuple[Data, torch.Tensor]:
        """
        为单个任务生成完整的“观察”。
        (这是 PPO Actor 和 Critic 的输入)
        """
        # 1. (GNN) 生成 V1 PyG 图数据
        pyg_data = self.observer.get_observation(task, current_time)
        
        # 2. (K-Path) 生成 K 条候选路径
        # (G_uncompressed 已在 _advance_... 中被更新)
        self.current_k_paths = self.path_generator.generate_candidates(task.src, task.dst)
        
        # 3. (Heuristic) 提取 K 条路径的轻量特征
        heuristic_features = self.heuristic_extractor.extract_features(
            self.current_k_paths, current_time
        )
        
        # (返回 PPO 需要的所有信息)
        return (pyg_data, heuristic_features)

    def _advance_to_next_decision_point(self) -> Tuple[Optional[Tuple[Data, torch.Tensor]], bool]:
        """
        (内部函数) 快进仿真器。
        
        运行物理模拟（充电），直到下一个 Td 触发点，
        并返回该点第一个任务的观察。
        """
        while self.simulator.current_time < self.total_time:
            
            # --- 1. 运行 Td 期间的物理模拟 (充电) ---
            # (我们不调用 sim.step()，因为它包含算法逻辑)
            # (我们只模拟物理)
            start_t = self.simulator.current_time
            end_t = start_t + self.Td
            
            # (简化：我们不一步步模拟，我们直接跳到 Td 边界)
            # (在跳跃前，先结算这个 Td 周期的充电量)
            for node in self.simulator.nodes.values():
                if node.node_type == "satellite":
                    # 模拟 Td 秒的充电量
                    recharge_satellite(node, duration_s=self.Td) #
            
            self.simulator.current_time = end_t
            
            if self.simulator.current_time > self.total_time:
                break
            
            # --- 2. 在 Td 边界，准备新任务 ---
            
            # (关键：更新 GNN 和 KSP 所需的动态图)
            # (假设所有任务压缩率相同)
            comp_ratio = self.all_tasks[0].compression_ratio if self.all_tasks else 0.01
            self.path_generator.update_graphs(self.simulator.current_time, comp_ratio)
            self.reward_evaluator.update_dynamic_graphs(self.simulator.current_time, comp_ratio) #

            # 3. 收集需要规划的任务
            ready_tasks = []
            for t in self.simulator.tasks:
                if t.ready_to_send(self.simulator.current_time): #
                     t.reset_for_new_planning() #
                     ready_tasks.append(t)
            
            if ready_tasks:
                # --- 4. 找到任务，准备返回第一个观察 ---
                self.current_task_queue = ready_tasks
                self.current_task_idx = 0
                
                first_obs = self._get_observation_for_task(
                    ready_tasks[0], 
                    self.simulator.current_time
                )
                return first_obs, False # (Observation, Done=False)
        
        # --- 5. 循环结束，仿真时间到 ---
        return None, True # (Observation=None, Done=True)