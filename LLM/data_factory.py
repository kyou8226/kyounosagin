# # LLM/data_factory.py
# import optuna
# import os
# import sys
# import uuid
# import random
# import logging
# from typing import List, Dict

# # --- 路径设置 ---
# current_dir = os.path.dirname(os.path.abspath(__file__))
# project_root = os.path.dirname(current_dir)
# sys.path.append(project_root)

# # --- 引入项目模块 ---
# from simulator import Simulator
# from task import Task
# from topology_generation import generate_topology_with_skyfield
# from algorithm import K_ShortestPaths_SmartCompute_Algorithm
# from RL.path_generator import PathCandidateGenerator
# from LLM.ga_optimizer import GeneticBatchOptimizer
# from LLM.rag_memory import RAGMemory

# # --- 配置 ---
# optuna.logging.set_verbosity(optuna.logging.ERROR)
# TD = 60.0 
# SIM_DURATION = 1800.0
# NUM_SAMPLES_PER_SCENARIO = 20 

# class TaskFactory:
#     def __init__(self, sat_ids, gnd_ids):
#         self.sat_ids = sat_ids
#         self.gnd_ids = gnd_ids

#     def generate_batch(self, config):
#         tasks = []
#         num_tasks = int(config['num_tasks'] * random.uniform(0.9, 1.1))
        
#         intervals = [random.expovariate(1.0) for _ in range(num_tasks)]
#         raw_times = []
#         curr = 0.0
#         for i in intervals:
#             curr += i
#             raw_times.append(curr)
#         max_raw = raw_times[-1]
        
#         valid_window = max(60.0, SIM_DURATION - 600.0)
#         arrival_times = [(t / max_raw) * valid_window for t in raw_times]
        
#         hotspot_target = random.choice(self.gnd_ids) if config['pattern'] == "HOTSPOT_G1" else None

#         for i in range(num_tasks):
#             task_id = i + 1
#             src = random.choice(self.sat_ids)
            
#             if config['pattern'] == "HOTSPOT_G1":
#                 dst = hotspot_target if random.random() < 0.8 else random.choice(self.gnd_ids)
#             else: 
#                 dst = random.choice(self.gnd_ids)

#             if config['prio_mix'] == "VIP_HEAVY":
#                 is_vip = random.random() < 0.3
#             else:
#                 is_vip = random.random() < 0.1
                
#             # 保持较大的数据量以触发拥堵
#             if is_vip:
#                 data_size = 5.0e9 # 5 GB
#                 prio = 5
#                 desc = "VIP_Flow"
#             else:
#                 data_size = 1.0e9 # 1 GB
#                 prio = 1
#                 desc = "Normal_Flow"

#             start_time = arrival_times[i]
#             deadline = min(start_time + 1000.0, SIM_DURATION)

#             t = Task(task_id, src, dst, data_size, prio, start_time, deadline, desc)
#             t.compute_workload = 20.0
#             t.compression_ratio = 0.01
#             tasks.append(t)
            
#         tasks.sort(key=lambda x: float(x.creation_time))
#         return tasks

#     def get_fault_config(self, fault_type):
#         if fault_type == "NONE":
#             return {"type": "NONE", "targets": []}, "网络健康，无节点故障。"
#         elif fault_type == "SINGLE_FAIL":
#             target = random.choice(self.sat_ids)
#             return {"type": "SINGLE_FAIL", "targets": [target]}, f"节点 {target} 发生故障。"
#         elif fault_type == "MULTI_FAIL":
#             targets = random.sample(self.sat_ids, k=3)
#             return {"type": "MULTI_FAIL", "targets": targets}, f"多节点 {','.join(targets)} 同时故障。"
#         return {}, ""

# class DataFactory:
#     def __init__(self):
#         self.memory = RAGMemory()
#         print("[Factory] 初始化物理环境 (使用当前 topology_generation.py 配置)...")
#         self.nodes, self.edges, self.ts = generate_topology_with_skyfield(use_cache=False)
#         self.network = {'nodes': {n.node_id: n for n in self.nodes}, 'edges': self.edges}
#         self.network['edges_map'] = {(e.src, e.dst): e for e in self.edges}
        
#         if self.edges:
#             print(f"[DEBUG] 图规模: Nodes={len(self.nodes)}, Edges={len(self.edges)}")
#         else:
#             print("[ERROR] 拓扑生成失败，无边！")
        
#         self.ground_ids = [n.node_id for n in self.nodes if n.node_type == 'ground']
#         self.sat_ids = [n.node_id for n in self.nodes if n.node_type == 'satellite']
        
#         self.ksp = K_ShortestPaths_SmartCompute_Algorithm(self.network, TD)
        
#         # [修改 1] 扩大寻路空间：k_paths=15 (原为5)
#         # 这增加了 GA 可选的“绕行路径”，对解决 MULTI_FAIL 至关重要
#         self.path_gen = PathCandidateGenerator(self.network, TD, k_paths=15)
#         self.task_factory = TaskFactory(self.sat_ids, self.ground_ids)

#     def _reset_network_state(self):
#         for n in self.network['nodes'].values():
#             n.compute_queue = []
#             n.comm_queue = []
#             n.energy = n.energy_capacity * 0.8
#             n.status = "Nominal"
            
#         for e in self.network['edges']:
#             e.queue = []
#             e.total_traffic_bytes = 0.0

#     def _commit_schedule_to_network(self, comm_slots, comp_slots, energy_costs):
#         for link_id, (start, end) in comm_slots.items():
#             u, v = link_id.split('->')
#             edge = self.network['edges_map'].get((u, v))
#             if edge: edge.add_comm_task(start, end)
        
#         for n_id, (start, end) in comp_slots.items():
#             node = self.network['nodes'].get(n_id)
#             if node:
#                 node.add_compute_task(start, end)
#                 node.deduct_energy(sum(energy_costs.values())) 

#     def _calculate_score(self, success_tids, all_tasks, total_lat, jfi, offload_ratio):
#         """
#         [修改 2] 重构评分公式，强制关注公平性
#         """
#         if not all_tasks: return 0
#         success_rate = len(success_tids) / len(all_tasks)
#         avg_lat = total_lat / len(success_tids) if success_tids else 10000.0
        
#         # 新公式：
#         # 1. 成功率依然是基础 (x2000)
#         # 2. JFI 引入平方项 (x2000)，非线性惩罚低公平性 (0.5^2=0.25 vs 0.9^2=0.81)
#         # 3. 时延作为软约束
#         score = (success_rate * 2000.0) + ((jfi ** 2) * 2000.0) - (avg_lat * 0.05)
        
#         return score

#     def objective(self, trial, tasks, fault_config, current_time):
#         self._reset_network_state()
        
#         w_c = trial.suggest_float("conflict", 1.0, 500.0)
#         w_l = trial.suggest_float("latency", 1.0, 200.0)
#         w_e = trial.suggest_float("energy", 0.0, 100.0)
#         weights = {'conflict': w_c, 'latency': w_l, 'energy': w_e}
        
#         if fault_config['type'] in ["SINGLE_FAIL", "MULTI_FAIL"]:
#             for t in fault_config['targets']:
#                 if t in self.network['nodes']: self.network['nodes'][t].status = "FAILED"

#         sim = Simulator(self.network, tasks, self.ksp, TD, 1.0, SIM_DURATION)
#         sim.current_time = current_time
        
#         candidates_map = {}
#         valid_tids = []
#         avoid = fault_config['targets']
        
#         tasks_map = {t.task_id: t for t in tasks}
#         for t in tasks:
#             raw = self.path_gen.generate_candidates(t.src, t.dst, avoid_nodes=avoid)
#             infos = []
#             for p in raw:
#                 res = sim.algorithm._calculate_path_schedule(p, t, current_time)
#                 if res[2] > 0.001: 
#                     infos.append({
#                         'path': p, 'latency': res[1], 
#                         'energy_cost': sum(res[5].values()), 
#                         'comm_cost': sum([e-s for s,e in res[4].values()]), 
#                         'compute_node': list(res[0].keys())[0] if res[0] else "None"
#                     })
#             if infos:
#                 candidates_map[t.task_id] = infos
#                 valid_tids.append(t.task_id)

#         if not valid_tids: 
#             trial.set_user_attr("loss_rate", 1.0)
#             trial.set_user_attr("jfi", 0.0)
#             trial.set_user_attr("offload_ratio", 0.0)
#             return -5000.0

#         # [修改 3] 加大算力投入：Population 50, Generations 40
#         # 拒绝浅尝辄止，强制 GA 深度搜索
#         ga = GeneticBatchOptimizer(generations=40, population_size=50)
#         results = ga.optimize(valid_tids, candidates_map, weights, current_time, tasks_map)
        
#         # 模拟抢占
#         real_success_tids = []
#         total_lat = 0.0
#         sorted_tasks_by_prio = sorted(valid_tids, key=lambda tid: tasks_map[tid].priority, reverse=True)
        
#         for tid in sorted_tasks_by_prio:
#             if tid not in results: continue 
#             path_info = results[tid]
#             task = tasks_map[tid]
#             path = path_info['path']
            
#             res = sim.algorithm._calculate_path_schedule(path, task, current_time) 
#             (_, new_latency, planned_chunk, comp_slots, comm_slots, energy_costs) = res
            
#             if planned_chunk > 0.001:
#                 self._commit_schedule_to_network(comm_slots, comp_slots, energy_costs)
#                 real_success_tids.append(tid)
#                 total_lat += new_latency
        
#         success_count = len(real_success_tids)
#         loss_rate = 1.0 - (success_count / len(tasks))
        
#         throughputs = []
#         for t in tasks:
#             if t.task_id in real_success_tids:
#                 lat = max(new_latency, 0.1) 
#                 throughputs.append(t.original_data_size / lat)
#             else:
#                 throughputs.append(0.0)
        
#         if sum(throughputs) > 0:
#             jfi = (sum(throughputs)**2) / (len(throughputs) * sum([x**2 for x in throughputs]))
#         else: jfi = 0.0
        
#         offload_cnt = 0
#         for tid in real_success_tids:
#             if results[tid]['compute_node'] != "None" and results[tid]['compute_node'] != tasks_map[tid].src:
#                 offload_cnt += 1
#         offload_ratio = offload_cnt / success_count if success_count else 0.0

#         score = self._calculate_score(real_success_tids, tasks, total_lat, jfi, offload_ratio)
        
#         trial.set_user_attr("loss_rate", loss_rate)
#         trial.set_user_attr("jfi", jfi)
#         trial.set_user_attr("offload_ratio", offload_ratio)
        
#         return score

#     def run_production_pipeline(self):
#         print(f"=== 启动场景矩阵遍历 (High Quality Mode) ===")
#         print(f"Target: {NUM_SAMPLES_PER_SCENARIO * 6} records | k_paths=15 | GA:40gens/50pop")
        
#         scenarios = [
#             {
#                 "name": "IDLE_RANDOM",
#                 "task_cfg": {"num_tasks": 50, "pattern": "RANDOM_GND", "burst_window": 1200.0, "prio_mix": "NORMAL"},
#                 "fault": "NONE",
#                 "desc_template": "网络处于空闲状态，任务稀疏且目标分散。"
#             },
#             {
#                 "name": "MEDIUM_RANDOM",
#                 "task_cfg": {"num_tasks": 100, "pattern": "RANDOM_GND", "burst_window": 600.0, "prio_mix": "NORMAL"},
#                 "fault": "NONE",
#                 "desc_template": "网络负载适中，任务分布均匀。"
#             },
#             {
#                 "name": "CONGESTION_HOTSPOT",
#                 "task_cfg": {"num_tasks": 300, "pattern": "HOTSPOT_G1", "burst_window": 300.0, "prio_mix": "VIP_HEAVY"},
#                 "fault": "NONE",
#                 "desc_template": "特定区域出现热点拥堵，且存在大量VIP任务竞争。"
#             },
#             {
#                 "name": "FAILURE_SINGLE",
#                 "task_cfg": {"num_tasks": 100, "pattern": "RANDOM_GND", "burst_window": 600.0, "prio_mix": "NORMAL"},
#                 "fault": "SINGLE_FAIL",
#                 "desc_template": "网络中存在单节点故障，需绕行。"
#             },
#             {
#                 "name": "FAILURE_MULTI",
#                 "task_cfg": {"num_tasks": 100, "pattern": "RANDOM_GND", "burst_window": 300.0, "prio_mix": "VIP_HEAVY"},
#                 "fault": "MULTI_FAIL",
#                 "desc_template": "发生区域性多节点故障，连通性严重受损。"
#             },
#             {
#                 "name": "EXTREME_MIX",
#                 "task_cfg": {"num_tasks": 400, "pattern": "HOTSPOT_G1", "burst_window": 400.0, "prio_mix": "VIP_HEAVY"},
#                 "fault": "SINGLE_FAIL",
#                 "desc_template": "极端场景：节点故障叠加严重热点拥堵，资源极度匮乏。"
#             }
#         ]

#         total_cnt = 0
#         saved_cnt = 0
        
#         for scen in scenarios:
#             print(f"\n>>> 正在处理场景: [{scen['name']}]")
            
#             for i in range(NUM_SAMPLES_PER_SCENARIO):
#                 tasks = self.task_factory.generate_batch(scen['task_cfg'])
#                 fault_cfg, f_desc = self.task_factory.get_fault_config(scen['fault'])
                
#                 t_snapshot = random.uniform(0, SIM_DURATION / 2) 
                
#                 self.path_gen.update_graphs(t_snapshot)
#                 self.ksp.update_dynamic_graphs(t_snapshot, 0.01)
                
#                 study = optuna.create_study(direction="maximize")
#                 # [修改 3.1] 增加 Optuna 尝试次数到 50
#                 study.optimize(
#                     lambda t: self.objective(t, tasks, fault_cfg, t_snapshot), 
#                     n_trials=50 
#                 )
                
#                 best = study.best_trial
                
#                 final_desc = f"{scen['desc_template']} {f_desc} 任务数:{len(tasks)}."
#                 sid = f"exp_{uuid.uuid4().hex[:8]}"
                
#                 loss = best.user_attrs.get("loss_rate", 1.0)
#                 jfi = best.user_attrs.get("jfi", 0.0)
#                 offload = best.user_attrs.get("offload_ratio", 0.0)
#                 if loss is None: loss = 1.0
#                 if jfi is None: jfi = 0.0
#                 if offload is None: offload = 0.0
                
#                 total_cnt += 1
                
#                 # [修改 4] 入库门槛 (Quality Gate)
                
#                 is_perfect_success = (loss < 0.001)
#                 is_good_success = (loss <= 0.15)
                
#                 # 判定标准
#                 save_record = False
                
#                 if is_perfect_success and jfi >= 0.5:
#                     # 完美完成任务，JFI>0.5 说明已经尽力克服物理差异
#                     save_record = True
#                 elif is_good_success and jfi >= 0.65:
#                     # 有少量丢包，但公平性较好，也可以接受
#                     save_record = True
                
#                 if save_record:
#                     self.memory.add_golden_record(
#                         scenario_id=sid,
#                         state_desc=final_desc,
#                         best_weights=best.params,
#                         metrics={
#                             "loss_rate": loss,
#                             "jfi": jfi,
#                             "offload_ratio": offload
#                         }
#                     )
#                     saved_cnt += 1
#                     status_marker = "[✔ Saved]"
#                 else:
#                     status_marker = "[✖ Drop ]"
                
#                 sys.stdout.write(f"\r    {status_marker} [{i+1}/{NUM_SAMPLES_PER_SCENARIO}] {scen['name']} | Loss:{loss:.1%} | JFI:{jfi:.2f}")
#                 sys.stdout.flush()

#         print(f"\n\n 专家库构建完成！共处理 {total_cnt} 条，成功入库 {saved_cnt} 条优质经验。")

# if __name__ == "__main__":
#     factory = DataFactory()
#     factory.run_production_pipeline()


# LLM/data_factory.py
import optuna
import os
import sys
import uuid
import random
import logging
from typing import List, Dict

# --- 路径设置 ---
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.append(project_root)

# --- 引入项目模块 ---
from simulator import Simulator
from task import Task
from topology_generation import generate_topology_with_skyfield
from algorithm import K_ShortestPaths_SmartCompute_Algorithm
from RL.path_generator import PathCandidateGenerator
from LLM.ga_optimizer import GeneticBatchOptimizer
from LLM.rag_memory import RAGMemory
from LLM.adapter import *
# --- 配置 ---
optuna.logging.set_verbosity(optuna.logging.ERROR)
TD = 60.0 
SIM_DURATION = 5400.0  # [修改 1] 更新为 5400s
NUM_SAMPLES_PER_SCENARIO = 20 

class TaskFactory:
    def __init__(self, sat_ids, gnd_ids):
        self.sat_ids = sat_ids
        self.gnd_ids = gnd_ids

    def generate_batch(self, config):
        tasks = []
        num_tasks = int(config['num_tasks'] * random.uniform(0.9, 1.1))
        
        # 归一化泊松分布时间生成
        intervals = [random.expovariate(1.0) for _ in range(num_tasks)]
        raw_times = []
        curr = 0.0
        for i in intervals:
            curr += i
            raw_times.append(curr)
        max_raw = raw_times[-1] if raw_times else 1.0
        
        # 确保最后一个任务留有 600s 传输时间
        valid_window = max(60.0, float(config.get('burst_window', SIM_DURATION - 600.0)))
        arrival_times = [(t / max_raw) * valid_window for t in raw_times]
        
        hotspot_target = random.choice(self.gnd_ids) if config['pattern'] == "HOTSPOT_G1" else None

        for i in range(num_tasks):
            task_id = i + 1
            src = random.choice(self.sat_ids)
            
            if config['pattern'] == "HOTSPOT_G1":
                dst = hotspot_target if random.random() < 0.8 else random.choice(self.gnd_ids)
            else: 
                dst = random.choice(self.gnd_ids)

            if config['prio_mix'] == "VIP_HEAVY":
                is_vip = random.random() < 0.3
            else:
                is_vip = random.random() < 0.1
                
            # [关键] 保持较大的数据量以触发物理拥堵
            if is_vip:
                data_size = 5.0e9 # 5 GB
                prio = 5
                desc = "VIP_Flow"
            else:
                data_size = 1.0e9 # 1 GB
                prio = 1
                desc = "Normal_Flow"

            start_time = arrival_times[i]
            # 设定截止时间，用于后续严格丢包判定
            deadline = start_time + 600.0

            t = Task(task_id, src, dst, data_size, prio, start_time, deadline, desc)
            t.compute_workload = 20.0
            t.compression_ratio = 0.01
            tasks.append(t)
            
        tasks.sort(key=lambda x: float(x.creation_time))
        return tasks

    def get_fault_config(self, fault_type):
        if fault_type == "NONE":
            return {"type": "NONE", "targets": []}, "网络健康，无节点故障。"
        elif fault_type == "SINGLE_FAIL":
            target = random.choice(self.sat_ids)
            return {"type": "SINGLE_FAIL", "targets": [target]}, f"节点 {target} 发生故障。"
        elif fault_type == "MULTI_FAIL":
            targets = random.sample(self.sat_ids, k=3)
            return {"type": "MULTI_FAIL", "targets": targets}, f"多节点 {','.join(targets)} 同时故障。"
        return {}, ""

class DataFactory:
    def __init__(self):
        self.memory = RAGMemory()
        print("[Factory] 初始化物理环境 (生成一次拓扑)...")
        # 强制重新生成以确保环境新鲜
        self.nodes, self.edges, self.ts = generate_topology_with_skyfield(use_cache=False)
        self.network = {'nodes': {n.node_id: n for n in self.nodes}, 'edges': self.edges}
        self.network['edges_map'] = {(e.src, e.dst): e for e in self.edges}
        
        self.ground_ids = [n.node_id for n in self.nodes if n.node_type == 'ground']
        self.sat_ids = [n.node_id for n in self.nodes if n.node_type == 'satellite']
        
        self.ksp = K_ShortestPaths_SmartCompute_Algorithm(self.network, TD)
        
        # [修改] 扩大寻路空间 k_paths=15
        self.path_gen = PathCandidateGenerator(self.network, TD, k_paths=15)
        self.task_factory = TaskFactory(self.sat_ids, self.ground_ids)

    def _reset_network_state(self):
        for n in self.network['nodes'].values():
            n.compute_queue = []
            n.comm_queue = []
            n.energy = n.energy_capacity * 0.8
            n.status = "Nominal"
            
        for e in self.network['edges']:
            e.queue = []
            e.total_traffic_bytes = 0.0

    def _commit_schedule_to_network(self, comm_slots, comp_slots, energy_costs):
        for link_id, (start, end) in comm_slots.items():
            u, v = link_id.split('->')
            edge = self.network['edges_map'].get((u, v))
            if edge: edge.add_comm_task(start, end)
        
        for n_id, (start, end) in comp_slots.items():
            node = self.network['nodes'].get(n_id)
            if node:
                node.add_compute_task(start, end)
                node.deduct_energy(sum(energy_costs.values())) 

    def _calculate_score(self, success_tids, all_tasks, total_lat, jfi, offload_ratio):
        if not all_tasks: return 0
        success_rate = len(success_tids) / len(all_tasks)
        avg_lat = total_lat / len(success_tids) if success_tids else 10000.0
        
        # [修改] 重构评分：重赏高 JFI，严惩丢包
        score = (success_rate * 2500.0) + (jfi  * 2000.0) - (avg_lat * 0.05)
        return score

    def objective(self, trial, tasks, fault_config, current_time):
        self._reset_network_state()
        
        w_c = trial.suggest_float("conflict", 1.0, 500.0)
        w_l = trial.suggest_float("latency", 1.0, 200.0)
        w_e = trial.suggest_float("energy", 0.0, 100.0)
        weights = {'conflict': w_c, 'latency': w_l, 'energy': w_e}
        
        if fault_config['type'] in ["SINGLE_FAIL", "MULTI_FAIL"]:
            for t in fault_config['targets']:
                if t in self.network['nodes']: self.network['nodes'][t].status = "FAILED"

        sim = Simulator(self.network, tasks, self.ksp, TD, 1.0, SIM_DURATION)
        sim.current_time = current_time
        
        candidates_map = {}
        valid_tids = []
        avoid = fault_config['targets']
        
        tasks_map = {t.task_id: t for t in tasks}
        for t in tasks:
            raw = self.path_gen.generate_candidates(t.src, t.dst, avoid_nodes=avoid)
            infos = []
            for p in raw:
                res = sim.algorithm._calculate_path_schedule(p, t, current_time)
                if res[2] > 0.001: 
                    infos.append({
                        'path': p, 'latency': res[1], 
                        'energy_cost': sum(res[5].values()), 
                        'comm_cost': sum([e-s for s,e in res[4].values()]), 
                        'compute_node': list(res[0].keys())[0] if res[0] else "None"
                    })
            if infos:
                candidates_map[t.task_id] = infos
                valid_tids.append(t.task_id)

        if not valid_tids: 
            trial.set_user_attr("loss_rate", 1.0)
            trial.set_user_attr("jfi", 0.0)
            trial.set_user_attr("offload_ratio", 0.0)
            return -5000.0

        # [修改] 加大算力：40代，50种群
        ga = GeneticBatchOptimizer(generations=40, population_size=50)
        results = ga.optimize(valid_tids, candidates_map, weights, current_time, tasks_map)
        
        # 模拟抢占
        real_success_tids = []
        total_lat = 0.0
        sorted_tasks_by_prio = sorted(valid_tids, key=lambda tid: tasks_map[tid].priority, reverse=True)
        
        for tid in sorted_tasks_by_prio:
            if tid not in results: continue 
            path_info = results[tid]
            task = tasks_map[tid]
            path = path_info['path']
            
            res = sim.algorithm._calculate_path_schedule(path, task, current_time) 
            (_, new_latency, planned_chunk, comp_slots, comm_slots, energy_costs) = res
            
            # [新增] 严格超时判定：如果预计到达时间超过 Deadline，视为失败
            expected_arrival = current_time + new_latency
            if planned_chunk > 0.001 and expected_arrival <= task.deadline:
                self._commit_schedule_to_network(comm_slots, comp_slots, energy_costs)
                real_success_tids.append(tid)
                total_lat += new_latency
        
        success_count = len(real_success_tids)
        loss_rate = 1.0 - (success_count / len(tasks))
        
        throughputs = []
        for t in tasks:
            if t.task_id in real_success_tids:
                # 只有成功任务才有吞吐量
                lat = max(results[t.task_id]['latency'], 0.1) 
                throughputs.append(t.original_data_size / lat)
            else:
                throughputs.append(0.0)
        
        if sum(throughputs) > 0:
            jfi = (sum(throughputs)**2) / (len(throughputs) * sum([x**2 for x in throughputs]))
        else: jfi = 0.0
        
        offload_cnt = 0
        for tid in real_success_tids:
            if results[tid]['compute_node'] != "None" and results[tid]['compute_node'] != tasks_map[tid].src:
                offload_cnt += 1
        offload_ratio = offload_cnt / success_count if success_count else 0.0

        score = self._calculate_score(real_success_tids, tasks, total_lat, jfi, offload_ratio)
        
        trial.set_user_attr("loss_rate", loss_rate)
        trial.set_user_attr("jfi", jfi)
        trial.set_user_attr("offload_ratio", offload_ratio)
        
        return score

    def run_production_pipeline(self):
        print(f"=== 启动场景矩阵遍历 (High Quality Mode) ===")

        print(f"Target: {NUM_SAMPLES_PER_SCENARIO * 6} records | k_paths=15 | GA:40gens/50pop")
        
        scenarios = [
            {
                "name": "IDLE_RANDOM",
                "task_cfg": {"num_tasks": 50, "pattern": "RANDOM_GND", "burst_window": 1200.0, "prio_mix": "NORMAL"},
                "fault": "NONE",
                "desc_template": "网络处于空闲状态，任务稀疏且目标分散。"
            },
            {
                "name": "MEDIUM_RANDOM",
                "task_cfg": {"num_tasks": 100, "pattern": "RANDOM_GND", "burst_window": 600.0, "prio_mix": "NORMAL"},
                "fault": "NONE",
                "desc_template": "网络负载适中，任务分布均匀。"
            },
            {
                "name": "CONGESTION_HOTSPOT",
                "task_cfg": {"num_tasks": 300, "pattern": "HOTSPOT_G1", "burst_window": 300.0, "prio_mix": "VIP_HEAVY"},
                "fault": "NONE",
                "desc_template": "特定区域出现热点拥堵，且存在大量VIP任务竞争。"
            },
            {
                "name": "FAILURE_SINGLE",
                "task_cfg": {"num_tasks": 100, "pattern": "RANDOM_GND", "burst_window": 600.0, "prio_mix": "NORMAL"},
                "fault": "SINGLE_FAIL",
                "desc_template": "网络中存在单节点故障，需绕行。"
            },
            {
                "name": "FAILURE_MULTI",
                "task_cfg": {"num_tasks": 100, "pattern": "RANDOM_GND", "burst_window": 300.0, "prio_mix": "VIP_HEAVY"},
                "fault": "MULTI_FAIL",
                "desc_template": "发生区域性多节点故障，连通性严重受损。"
            },
            {
                "name": "EXTREME_MIX",
                "task_cfg": {"num_tasks": 400, "pattern": "HOTSPOT_G1", "burst_window": 400.0, "prio_mix": "VIP_HEAVY"},
                "fault": "SINGLE_FAIL",
                "desc_template": "极端场景：节点故障叠加严重热点拥堵，资源极度匮乏。"
            }
        ]


        total_cnt = 0
        saved_cnt = 0
        
        for scen in scenarios:
            print(f"\n>>> 正在处理场景: [{scen['name']}]")
            
            for i in range(NUM_SAMPLES_PER_SCENARIO):
                # 1. 生成任务 & 时间对齐
                t_snapshot = random.uniform(0, SIM_DURATION / 2) 
                tasks = self.task_factory.generate_batch(scen['task_cfg'])
                for t in tasks:
                    t.creation_time += t_snapshot
                    t.deadline += t_snapshot
                
                fault_cfg, f_desc = self.task_factory.get_fault_config(scen['fault'])
                
                # ==============================================================================
                # [新增关键步骤] 调用 Adapter 生成“官方”状态描述
                # ==============================================================================
                # 我们需要临时创建一个环境来让 Adapter "看一眼" 这些任务长什么样
                # 这样存入 RAG 的描述就和 Agent 运行时看到的描述(Adapter生成的)完全同构了
                temp_sim = Simulator(self.network, tasks, self.ksp, TD, 1.0, SIM_DURATION)
                temp_sim.current_time = t_snapshot # 对齐时间
                # 注入故障状态供 Adapter 扫描
                if fault_cfg['type'] != "NONE":
                    for t_node in fault_cfg['targets']:
                        if t_node in temp_sim.nodes: temp_sim.nodes[t_node].status = "FAILED"
                
                temp_adapter = SimulationAdapter(temp_sim, self.path_gen)
                
                # 获取两份数据：
                # 1. 结构化元数据 (用于 Metadata 过滤)
                meta_info = temp_adapter.get_structured_metadata(tasks)
                # 2. 自然语言描述 (用于 Document 语义检索)
                trend_text = temp_adapter.analyze_traffic_trend(tasks)
                # ==============================================================================

                # 更新图权重
                self.path_gen.update_graphs(t_snapshot)
                self.ksp.update_dynamic_graphs(t_snapshot, 0.01)
                
                # 运行优化 (不变)
                study = optuna.create_study(direction="maximize")
                study.optimize(lambda t: self.objective(t, tasks, fault_cfg, t_snapshot), n_trials=50)
                best = study.best_trial
                
                # [修改] 构建包含 Adapter 视角的最终描述
                # 格式: [场景配置] + [Adapter诊断]
                final_desc = (
                    f"配置场景: {scen['desc_template']} {f_desc} "
                    f"网络状态诊断: {trend_text}"
                )
                
                sid = f"exp_{uuid.uuid4().hex[:8]}"
                loss = best.user_attrs.get("loss_rate", 1.0)
                jfi = best.user_attrs.get("jfi", 0.0)
                offload = best.user_attrs.get("offload_ratio", 0.0)
                
                total_cnt += 1
                
                # 门槛判断 (不变)
                is_perfect = (loss < 0.001)
                is_good = (loss <= 0.15)
                save_record = (is_perfect and jfi >= 0.50) or (is_good and jfi >= 0.65)
                
                if save_record:
                    self.memory.add_golden_record(
                        scenario_id=sid,
                        state_desc=final_desc, # <--- 存入的新描述
                        best_weights=best.params,
                        metrics={
                            "loss_rate": loss,
                            "jfi": jfi,
                            "offload_ratio": offload,
                            # [可选] 你也可以把 meta_info 里的字段拆开存进去，方便未来做混合检索
                            # "fault_type": meta_info.get('fault_type', 'NONE'),
                            # "traffic_pattern": meta_info.get('traffic_pattern', 'UNKNOWN')
                        }
                    )
                    saved_cnt += 1
                    status_marker = "[✔ Saved]"
                else:
                    status_marker = "[✖ Drop ]"
                
                sys.stdout.write(f"\r    {status_marker} [{i+1}/{NUM_SAMPLES_PER_SCENARIO}] {scen['name']} | Loss:{loss:.1%} | JFI:{jfi:.2f}")
                sys.stdout.flush()

        print(f"\n\n 专家库构建完成！共处理 {total_cnt} 条，成功入库 {saved_cnt} 条。")

if __name__ == "__main__":
    factory = DataFactory()
    factory.run_production_pipeline()     
                       