# LLM/ga_optimizer.py
import random
import numpy as np
import csv
import os
from typing import List, Dict, Any

class GeneticBatchOptimizer:
    def __init__(self, population_size=50, generations=30, mutation_rate=0.1, elite_size=2, log_file="output/ga_evolution_log.csv"):
        self.pop_size = population_size
        self.generations = generations
        self.mutation_rate = mutation_rate
        self.elite_size = elite_size
        self.log_file = log_file
        self.evolution_history = [] 

    # [修改] 新增 tasks_obj_map 参数，用于获取优先级
    def optimize(self, task_ids: List[int], candidates_map: Dict[int, List[dict]], weights: dict, current_time_step=0, tasks_obj_map=None):
        self.task_ids = task_ids
        self.candidates_map = candidates_map
        self.weights = weights
        self.evolution_history = [] 
        
        # [新增] 构建优先级权重映射
        # 默认优先级为 1，如果有输入则使用输入值 (通常 1~5)
        # 我们可以稍微放大优先级的差异，比如 平方
        self.priority_weights = {}
        if tasks_obj_map:
            for tid in task_ids:
                if tid in tasks_obj_map:
                    # 优先级加权策略：基础值 + 平方放大
                    # 比如 Prio 1 -> 1, Prio 3 -> 9, Prio 5 -> 25
                    # 这样 GA 会极度重视 VIP 任务
                    p = tasks_obj_map[tid].priority
                    self.priority_weights[tid] = float(p ** 2) 
                else:
                    self.priority_weights[tid] = 1.0
        else:
            for tid in task_ids: self.priority_weights[tid] = 1.0

        if not self.task_ids: return {}

        self._preprocess_link_usage()

        # 1. 初始化
        population = []
        for _ in range(self.pop_size):
            ind = []
            for tid in task_ids:
                num_candidates = len(candidates_map.get(tid, []))
                if num_candidates > 0:
                    ind.append(random.randint(0, num_candidates-1))
                else:
                    ind.append(0) 
            population.append(ind)

        # 2. 进化循环
        for gen in range(self.generations):
            fitness_scores = [self._calc_fitness(ind) for ind in population]
            
            best_score = max(fitness_scores)
            
            if gen % 10 == 0:
                self.evolution_history.append({
                    "Time": current_time_step,
                    "Generation": gen,
                    "Best_Fitness": best_score,
                    "Avg_Fitness": np.mean(fitness_scores)
                })

            sorted_idx = np.argsort(fitness_scores)[::-1]
            new_pop = [population[i] for i in sorted_idx[:self.elite_size]]
            
            while len(new_pop) < self.pop_size:
                p1 = self._tournament(population, fitness_scores)
                p2 = self._tournament(population, fitness_scores)
                child = self._crossover(p1, p2)
                child = self._mutate(child)
                new_pop.append(child)
            population = new_pop

        final_scores = [self._calc_fitness(ind) for ind in population]
        best_ind = population[np.argmax(final_scores)]
        
        result = {}
        for i, tid in enumerate(task_ids):
            if tid in candidates_map and candidates_map[tid]:
                path_idx = best_ind[i]
                result[tid] = candidates_map[tid][path_idx]
            
        return result

    def _preprocess_link_usage(self):
        self.path_fingerprints = []
        for tid in self.task_ids:
            task_fps = []
            if tid in self.candidates_map:
                for path_data in self.candidates_map[tid]:
                    path_nodes = path_data['path']
                    links = set()
                    for i in range(len(path_nodes)-1):
                        links.add((path_nodes[i], path_nodes[i+1]))
                    task_fps.append(links)
            self.path_fingerprints.append(task_fps)

    def _calc_fitness(self, individual):
        total_weighted_latency = 0.0
        total_energy = 0.0
        
        link_occupancy_time = {} 
        node_usage = {} 
        
        # 第一遍：收集负载
        for i, path_idx in enumerate(individual):
            tid = self.task_ids[i]
            if tid not in self.candidates_map or not self.candidates_map[tid]: continue
            
            path_info = self.candidates_map[tid][path_idx]
            prio = self.priority_weights.get(tid, 1.0)
            
            # [修改] 物理时延加权
            total_weighted_latency += path_info.get('latency', 0.0) * prio
            
            # 能量目前不加权，因为这是全网总能耗，与任务优先级关系不大
            total_energy += path_info.get('energy_cost', 0.0)
            
            total_comm_dur = path_info.get('comm_cost', 0.0)
            links = self.path_fingerprints[i][path_idx]
            num_hops = len(links)
            per_hop_duration = (total_comm_dur / num_hops) if num_hops > 0 else 0.0
            
            for link in links:
                link_occupancy_time[link] = link_occupancy_time.get(link, 0.0) + per_hop_duration
            
            c_node = path_info.get('compute_node')
            if c_node and c_node != "None" and c_node.startswith('S'):
                node_usage[c_node] = node_usage.get(c_node, 0) + 1

        # 第二遍：计算排队惩罚 (加权)
        total_weighted_queue_penalty = 0.0
        
        for i, path_idx in enumerate(individual):
            tid = self.task_ids[i]
            if tid not in self.candidates_map or not self.candidates_map[tid]: continue
            
            prio = self.priority_weights.get(tid, 1.0)
            links = self.path_fingerprints[i][path_idx]
            task_queue_delay = 0.0
            
            for link in links:
                total_load_on_link = link_occupancy_time.get(link, 0.0)
                task_queue_delay += (total_load_on_link * 0.5)
            
            # [修改] 排队惩罚加权
            # 如果 VIP 任务排队，扣分是普通任务的 P^2 倍
            total_weighted_queue_penalty += task_queue_delay * prio

        # 3. 冲突硬惩罚
        conflict_penalty = 0.0
        LINK_SATURATION_TIME = 40.0 
        for load_time in link_occupancy_time.values():
            if load_time > LINK_SATURATION_TIME:
                conflict_penalty += (load_time - LINK_SATURATION_TIME) ** 2 * 10.0
        
        NODE_CAPACITY_THRESHOLD = 3
        for count in node_usage.values():
            if count > NODE_CAPACITY_THRESHOLD:
                conflict_penalty += (count - NODE_CAPACITY_THRESHOLD) ** 2 * 50.0

        # 4. 综合评分
        # Latency 部分包含了 物理时延 和 排队时延，且都已经乘过优先级权重
        effective_weighted_latency = total_weighted_latency + total_weighted_queue_penalty
        
        w_lat = self.weights.get('latency', 20.0)
        w_conf = self.weights.get('conflict', 50.0)
        w_eng = self.weights.get('energy', 0.1)

        score = -(
            w_lat * (effective_weighted_latency * 0.1) + 
            w_conf * conflict_penalty + 
            w_eng * (total_energy * 0.001)
        )
        return score

    def _tournament(self, pop, scores, k=3):
        idx = random.sample(range(len(pop)), k)
        best = max(idx, key=lambda i: scores[i])
        return pop[best]

    def _crossover(self, p1, p2):
        if len(p1) < 2: return p1
        pt = random.randint(1, len(p1)-1)
        return p1[:pt] + p2[pt:]

    def _mutate(self, ind):
        if random.random() < self.mutation_rate:
            idx = random.randint(0, len(ind)-1)
            tid = self.task_ids[idx]
            if tid in self.candidates_map:
                num_candidates = len(self.candidates_map[tid])
                if num_candidates > 1:
                    ind[idx] = random.randint(0, num_candidates-1)
        return ind