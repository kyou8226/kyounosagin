# LLM/run_experiment_v2_ood.py
import os
import sys
import csv
import random
import numpy as np
import time
import statistics
import traceback

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.append(project_root)

from simulator import Simulator
from task import Task
from topology_generation import generate_topology_with_skyfield
from algorithm import K_ShortestPaths_SmartCompute_Algorithm
from RL.path_generator import PathCandidateGenerator
from LLM.adapter import SimulationAdapter
from LLM.agent_core import AgentCore
from LLM.ga_optimizer import GeneticBatchOptimizer
from LLM.tools import build_prompt
from LLM.async_executor import global_executor

SEEDS = [42, 1024, 2024] # OOD 测试可以用较少的种子
API_KEY = "sk-1b80d40868fb47668c075a368d5c420e"
TD = 60.0
TOTAL_TIME = 3600.0 
TASK_WORKLOAD = 20.0
COMP_RATIO = 0.01

class AgentCoreNoRAG(AgentCore):
    def plan_batch(self, tasks, health_report, trend_report, history_feedback):
        rag_context = "" 
        prompt = build_prompt(tasks, health_report, trend_report, history_feedback, rag_context)
        async def _task(): return await self._call_llm_async(prompt)
        try:
            raw_output = self.executor.submit(_task())
            strategy = self.parse_and_map_strategy(raw_output)
            if not strategy: return {}
            mode = strategy['mode']
            weights = strategy['weights']
            avoid = strategy['avoid_nodes']
            final_plan_map = {}
            if mode == "GA_OPTIMIZATION":
                tasks_map = {t.task_id: t for t in tasks}
                ga_result = self._execute_ga(tasks, weights, avoid, self.adapter.sim.current_time)
                for tid, info in ga_result.items():
                    final_plan_map[tid] = {"task_id": tid, "strategy": "GA", "path": info['path'], "avoid_nodes": avoid}
            else:
                for t in tasks:
                    final_plan_map[t.task_id] = {"task_id": t.task_id, "strategy": "DIRECT", "path": [], "avoid_nodes": avoid}
            return final_plan_map
        except Exception: return {}

def calculate_advanced_metrics(sim, all_tasks):
    # (同 v1，略)
    total_needed = sum(t.original_data_size for t in all_tasks)
    arrived_data = 0.0
    task_throughputs = []
    latencies = []
    hop_counts = []
    for task in all_tasks:
        task_arr = 0.0
        for (arr_t, size, lat) in task.data_arrivals_log:
            if arr_t <= sim.total_time:
                arrived_data += size
                task_arr += size
                latencies.append(lat)
        task_throughputs.append(task_arr)
        if task_arr > 0 and task.path:
            hop_counts.append(len(task.path) - 1)
    loss_rate = 1.0 - (arrived_data / max(total_needed, 1.0))
    x = task_throughputs
    jfi = (sum(x)**2) / (len(x) * sum([xi**2 for xi in x])) if x and sum(x)>0 else 0
    avg_latency = statistics.mean(latencies) if latencies else 0.0
    avg_hops = statistics.mean(hop_counts) if hop_counts else 0.0
    sat_nodes = [n for n in sim.nodes.values() if n.node_type == 'satellite']
    total_capacity = sum(n.energy_capacity for n in sat_nodes)
    total_consumed = sum(n.energy_capacity - n.energy for n in sat_nodes)
    energy_rate = total_consumed / total_capacity if total_capacity > 0 else 0.0
    ee = (arrived_data * 8) / total_consumed if total_consumed > 0 else 0.0
    return {"loss": loss_rate, "jfi": jfi, "th": arrived_data / 1e9, "latency": avg_latency, "hops": avg_hops, "ee": ee, "energy_rate": energy_rate}

def run_simulation(mode, seed, tasks, fault_config):
    # (同 v1，代码完全复用，此处为节省篇幅，实际文件中需完整保留)
    random.seed(seed)
    np.random.seed(seed)
    print(f"  [Run] Mode={mode}, Tasks={len(tasks)}, Fault={fault_config.get('type','NONE')}")
    nodes, edges, ts = generate_topology_with_skyfield(use_cache=False)
    network = {'nodes': {n.node_id: n for n in nodes}, 'edges': edges}
    node_map = network['nodes']
    FAULT_TRIGGER_TIME = 600.0
    ksp_alg = K_ShortestPaths_SmartCompute_Algorithm(network, TD)
    path_gen = PathCandidateGenerator(network, TD, k_paths=5) 
    sim = Simulator(network, tasks, ksp_alg, TD, 1.0, TOTAL_TIME)
    for edge in sim.edges: edge.total_traffic_bytes = 0.0
    if not hasattr(sim, 'total_actual_traffic'): sim.total_actual_traffic = 0.0
    if not hasattr(sim, 'total_original_data_on_orbit_compressed'): sim.total_original_data_on_orbit_compressed = 0.0
    if not hasattr(sim, 'total_original_data_ground_computed'): sim.total_original_data_ground_computed = 0.0
    adapter = SimulationAdapter(sim, path_gen)
    agent = None
    ga_optimizer = None
    fixed_weights = {'conflict': 20.0, 'latency': 50.0, 'energy': 5.0}
    if mode == 'RAG': agent = AgentCore(api_key=API_KEY, adapter=adapter)
    elif mode == 'NO_RAG': agent = AgentCoreNoRAG(api_key=API_KEY, adapter=adapter)
    elif mode == 'GA': ga_optimizer = GeneticBatchOptimizer(generations=50)
    last_feedback = "无历史记录"
    while sim.current_time < sim.total_time:
        if sim.current_time >= FAULT_TRIGGER_TIME and fault_config.get('type') != "NONE":
            for target in fault_config['targets']:
                if target in sim.nodes:
                    sim.nodes[target].status = "FAILED"
                    sim.nodes[target].energy = 0.0
        t_now = ts.utc(2024, 1, 1, 0, 0, sim.current_time)
        for edge in sim.edges:
            if edge.edge_type == "inter_sat":
                u = node_map[edge.src].skyfield_obj
                v = node_map[edge.dst].skyfield_obj
                if u and v: edge.distance_km = (u - v).at(t_now).distance().km
            elif edge.edge_type in ["sat_ground", "ground_link"]:
                n1 = node_map[edge.src]
                n2 = node_map[edge.dst]
                edge.distance_km = (n1.skyfield_obj - n2.skyfield_obj).at(t_now).distance().km
        sim.step_physics_only()
        sim.current_time += sim.time_step
        if int(sim.current_time) % TD == 0 and sim.current_time > 0:
            ksp_alg.update_dynamic_graphs(sim.current_time, COMP_RATIO)
            if mode != 'KSP': path_gen.update_graphs(sim.current_time)
            batch = []
            for t in sim.tasks:
                if t.deadline > 0 and sim.current_time > t.deadline and not t.completed: continue
                if t.ready_to_send(sim.current_time): batch.append(t)
            batch.sort(key=lambda x: x.priority, reverse=True)
            if batch:
                plan_map = {}
                if mode in ['RAG', 'NO_RAG']:
                    health = adapter.get_realtime_health_report()
                    trend = adapter.analyze_traffic_trend(batch)
                    plan_map = agent.plan_batch(batch, health, trend, last_feedback)
                elif mode == 'GA':
                    candidates_map = {}
                    for t in batch:
                        avoid_nodes = []
                        if sim.current_time >= FAULT_TRIGGER_TIME: avoid_nodes = fault_config.get('targets', [])
                        raw = path_gen.generate_candidates(t.src, t.dst, avoid_nodes=avoid_nodes)
                        infos = []
                        for p in raw:
                            res = sim.algorithm._calculate_path_schedule(p, t, sim.current_time)
                            if res[2] > 0.001:
                                infos.append({'path': p, 'latency': res[1], 'energy_cost': sum(res[5].values()), 'comm_cost': sum([e-s for s,e in res[4].values()]), 'compute_node': list(res[0].keys())[0] if res[0] else "None"})
                        if infos: candidates_map[t.task_id] = infos
                    if candidates_map:
                        valid_ids = list(candidates_map.keys())
                        tasks_map = {t.task_id: t for t in batch}
                        ga_res = ga_optimizer.optimize(valid_ids, candidates_map, fixed_weights, sim.current_time, tasks_map)
                        for tid, res in ga_res.items(): plan_map[tid] = {"path": res['path']}
                fail_cnt = 0
                for task in batch:
                    task.reset_for_new_planning()
                    if mode == 'KSP': ksp_alg.find_path(task, sim.current_time)
                    else:
                        decision = plan_map.get(task.task_id)
                        if decision and decision.get('path'):
                            p = decision['path']
                            res = sim.algorithm._calculate_path_schedule(p, task, sim.current_time)
                            if res[2] > 0:
                                task.path = p
                                task.planned_chunk_size = res[2]
                                task.calculated_latency = res[1]
                                task.planned_compute_slots = res[3]
                                task.planned_comm_slots = res[4]
                                task.planned_energy_costs = res[5]
                                task.compression_type_this_chunk = "on_orbit" if res[0] else "ground"
                        else: ksp_alg.find_path(task, sim.current_time)
                    if task.path and task.planned_chunk_size > 0.001:
                        sim._schedule_task(task)
                        chunk = task.planned_chunk_size
                        task.remaining_data_size -= chunk
                        sim.total_sent += chunk
                        if task.compression_type_this_chunk == "on_orbit": sim.total_original_data_on_orbit_compressed += chunk
                        task.data_arrivals_log.append((sim.current_time + task.calculated_latency, chunk, task.calculated_latency))
                        if task.remaining_data_size <= 0.001 and not task.completed:
                            task.completed = True
                            sim.completed_tasks_count += 1
                    else:
                        fail_cnt += 1
                        sim.failed_planning_count += 1
                if mode in ['RAG', 'NO_RAG']: last_feedback = f"上轮失败 {fail_cnt} 个。"
    return calculate_advanced_metrics(sim, tasks)

# --- OOD 任务生成器 ---
def _gen_double_hotspot(seed, sat_ids, gnd_ids):
    random.seed(seed)
    tasks = []
    num_tasks = 800
    for i in range(num_tasks):
        src = random.choice(sat_ids)
        # 50% 去 G1, 50% 去 G9
        dst = "G1" if random.random() < 0.5 else "G9" 
        start = random.uniform(0, 3000)
        tasks.append(Task(i+1, src, dst, 20e9, 5, start, start+600, "OOD_Double"))
    return tasks

def _gen_sine_wave(seed, sat_ids, gnd_ids):
    random.seed(seed)
    tasks = []
    duration = 3600
    for t in range(0, duration, 10): 
        # 正弦波动流量
        prob = 0.3 + 0.3 * np.sin(2 * np.pi * t / 1800)
        if random.random() < prob:
            for _ in range(random.randint(1, 5)):
                src = random.choice(sat_ids)
                dst = random.choice(gnd_ids)
                tasks.append(Task(len(tasks)+1, src, dst, 5e9, 1, t, t+600, "OOD_Sine"))
    return tasks

def main():
    print("=== 开始 OOD (Out-of-Distribution) 泛化能力测试 ===")
    
    temp_nodes, _, _ = generate_topology_with_skyfield(use_cache=False)
    sat_ids = [n.node_id for n in temp_nodes if n.node_type == 'satellite']
    gnd_ids = [n.node_id for n in temp_nodes if n.node_type == 'ground']
    
    ood_scenarios = [
        {
            "name": "OOD_DOUBLE_HOTSPOT",
            "task_generator": lambda s: _gen_double_hotspot(s, sat_ids, gnd_ids),
            "fault": {"type": "NONE", "targets": []}
        },
        {
            "name": "OOD_SINE_WAVE",
            "task_generator": lambda s: _gen_sine_wave(s, sat_ids, gnd_ids),
            "fault": {"type": "NONE", "targets": []}
        }
    ]
    
    summary_file = "./output/experiment_v2_ood_summary.csv"
    metrics_keys = ["loss", "jfi", "th", "latency", "hops"]
    
    with open(summary_file, "w", newline="") as f:
        csv.writer(f).writerow(["Scenario", "Method", "Metric", "Mean", "Std", "Raw"])

    for scen in ood_scenarios:
        print(f"\n[OOD SCENARIO] {scen['name']}")
        scenario_results = {m: {k: [] for k in metrics_keys} for m in ["RAG", "NO_RAG", "GA", "KSP"]}
        
        for seed in SEEDS:
            print(f"  Seed {seed}...")
            tasks = scen['task_generator'](seed)
            fault = scen['fault']
            
            for method in ["RAG", "NO_RAG", "GA", "KSP"]:
                res = run_simulation(method, seed, tasks, fault)
                for k in metrics_keys:
                    scenario_results[method][k].append(res[k])
        
        with open(summary_file, "a", newline="") as f:
            writer = csv.writer(f)
            for method in ["RAG", "NO_RAG", "GA", "KSP"]:
                print(f"    Method: {method}")
                for k in metrics_keys:
                    data = scenario_results[method][k]
                    mean = statistics.mean(data)
                    std = statistics.stdev(data) if len(data) > 1 else 0.0
                    writer.writerow([scen['name'], method, k, mean, std, str(data)])
                    print(f"      {k}: {mean:.4f}")

if __name__ == "__main__":
    try:
        main()
    finally:
        global_executor.stop()