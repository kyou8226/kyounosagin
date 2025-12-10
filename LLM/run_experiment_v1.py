# LLM/run_experiment_v1.py
import os
import sys
import csv
import random
import numpy as np
import time
import statistics
import traceback
import copy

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
from LLM.data_factory import TaskFactory
from LLM.async_executor import global_executor 

# --- 全局配置 ---
SEEDS = [42, 1024, 2024, 999, 888] 
API_KEY = "sk-1b80d40868fb47668c075a368d5c420e"
TD = 60.0
TOTAL_TIME = 5400.0  # 延长仿真时间
COMP_RATIO = 0.01

class AgentCoreNoRAG(AgentCore):
    def plan_batch(self, tasks, health_report, trend_report, history_feedback):
        rag_context = "" # No RAG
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
                ga_result = self._execute_ga(tasks, weights, avoid, self.adapter.sim.current_time)
                for tid, info in ga_result.items():
                    final_plan_map[tid] = {"task_id": tid, "strategy": "GA", "path": info['path'], "avoid_nodes": avoid}
            else:
                for t in tasks:
                    final_plan_map[t.task_id] = {"task_id": t.task_id, "strategy": "DIRECT", "path": [], "avoid_nodes": avoid}
            return final_plan_map
        except Exception: 
            traceback.print_exc()
            return {}

def clone_network(original_network):
    """
    逻辑深拷贝网络，保留 Skyfield 对象引用，重置动态状态。
    """
    new_nodes = {}
    for nid, n in original_network['nodes'].items():
        new_n = copy.copy(n) 
        new_n.compute_queue = []
        new_n.comm_queue = []
        new_n.energy = n.energy_capacity * 0.8
        new_n.status = "Nominal"
        new_nodes[nid] = new_n
    
    new_edges = []
    for e in original_network['edges']:
        new_e = copy.copy(e)
        new_e.queue = []
        new_e.total_traffic_bytes = 0.0
        new_edges.append(new_e)
        
    return {'nodes': new_nodes, 'edges': new_edges}

def calculate_advanced_metrics(sim, all_tasks):
    """
    [严谨计算] 计算所有 12 个指标，包含利用率和严格丢包判定
    """
    total_needed = sum(t.original_data_size for t in all_tasks)
    arrived_data = 0.0
    task_throughputs = []
    latencies = []
    hop_counts = []
    
    # 1. 基础传输指标 (Loss, Throughput, Latency, Hops)
    for task in all_tasks:
        task_arr = 0.0
        for (arr_t, size, lat) in task.data_arrivals_log:
            # [核心逻辑] 只有在 Deadline 之前到达才算有效
            if arr_t <= task.deadline:
                arrived_data += size
                task_arr += size
                latencies.append(lat)
        task_throughputs.append(task_arr)
        
        if task_arr > 0 and task.path:
            hop_counts.append(len(task.path) - 1)

    loss_rate = 1.0 - (arrived_data / max(total_needed, 1.0))
    
    # 2. 公平性 (JFI)
    x = task_throughputs
    if x and sum(x) > 0:
        jfi = (sum(x)**2) / (len(x) * sum([xi**2 for xi in x]))
    else:
        jfi = 1.0 if not all_tasks else 0.0

    avg_latency = statistics.mean(latencies) if latencies else 0.0
    avg_hops = statistics.mean(hop_counts) if hop_counts else 0.0

    # 3. 计算与卸载 (Compute Util, Offload Ratio)
    sat_nodes = [n for n in sim.nodes.values() if n.node_type == 'satellite']
    
    # [补全] 计算资源利用率
    total_compute_busy_time = 0.0
    for n in sat_nodes:
        # 统计 compute_queue 中所有时间片的长度
        busy = sum((end - start) for start, end in n.compute_queue)
        total_compute_busy_time += busy
    # 分母：卫星数量 * 总仿真时间
    comp_util = total_compute_busy_time / (len(sat_nodes) * sim.total_time) if sat_nodes else 0.0

    # [补全] 卸载率
    success_tasks = [t for t in all_tasks if t.completed]
    offload_count = 0
    for t in success_tasks:
        c_node = list(t.compute_split.keys())[0] if t.compute_split else None
        # 如果计算节点存在且不等于源节点，视为卸载
        if c_node and c_node != t.src:
            offload_count += 1
    offload_ratio = offload_count / len(success_tasks) if success_tasks else 0.0

    # 4. 能量指标
    total_capacity = sum(n.energy_capacity for n in sat_nodes)
    total_consumed = sum(n.energy_capacity - n.energy for n in sat_nodes)
    energy_rate = total_consumed / total_capacity if total_capacity > 0 else 0.0
    ee = ((arrived_data * 8) / 1e6) / total_consumed if total_consumed > 0 else 0.0

    # 5. [补全] 链路利用率
    link_utils = []
    for edge in sim.edges:
        busy_time = sum((end - start) for start, end in edge.queue)
        # 计算有效窗口总时长
        avail_time = 0.0
        for (ws, we, _) in edge.windows:
            eff_s = max(0, ws); eff_e = min(sim.total_time, we)
            if eff_e > eff_s: avail_time += (eff_e - eff_s)
        if avail_time < 1.0: avail_time = sim.total_time
        
        link_utils.append(busy_time / avail_time)

    link_util_avg = statistics.mean(link_utils) if link_utils else 0.0
    link_util_max = max(link_utils) if link_utils else 0.0
    link_util_std = statistics.stdev(link_utils) if len(link_utils) > 1 else 0.0

    return {
        "loss": loss_rate, "th": arrived_data / 1e9, "latency": avg_latency,
        "jfi": jfi, "hops": avg_hops, "ee": ee,
        "comp_util": comp_util, "offload_ratio": offload_ratio, "energy_rate": energy_rate,
        "link_util_avg": link_util_avg, "link_util_max": link_util_max, "link_util_std": link_util_std
    }

def run_simulation(method_name, seed, tasks, fault_config, network_template, ts):
    # 看门狗打印
    total_load = sum(t.original_data_size for t in tasks) / 1e9
    print(f"  [Run] Method={method_name}, Seed={seed}, Tasks={len(tasks)}, Load={total_load:.1f}GB")
    
    network = clone_network(network_template)
    node_map = network['nodes']
    FAULT_TRIGGER_TIME = 600.0
    
    ksp_alg = K_ShortestPaths_SmartCompute_Algorithm(network, TD)
    path_gen = PathCandidateGenerator(network, TD, k_paths=5) 
    sim = Simulator(network, tasks, ksp_alg, TD, 1.0, TOTAL_TIME)
    
    if not hasattr(sim, 'total_actual_traffic'): sim.total_actual_traffic = 0.0
    if not hasattr(sim, 'total_original_data_on_orbit_compressed'): sim.total_original_data_on_orbit_compressed = 0.0
    if not hasattr(sim, 'total_original_data_ground_computed'): sim.total_original_data_ground_computed = 0.0

    adapter = SimulationAdapter(sim, path_gen)
    agent = None
    ga_optimizer = None
    fixed_weights = {'conflict': 20.0, 'latency': 50.0, 'energy': 5.0}
    
    if method_name == 'RAG': agent = AgentCore(api_key=API_KEY, adapter=adapter)
    elif method_name == 'NO_RAG': agent = AgentCoreNoRAG(api_key=API_KEY, adapter=adapter)
    elif method_name == 'GA': ga_optimizer = GeneticBatchOptimizer(generations=50)

    last_feedback = "无历史记录"
    
    try:
        while sim.current_time < sim.total_time:
            # 故障注入
            if sim.current_time >= FAULT_TRIGGER_TIME and fault_config.get('type') != "NONE":
                for target in fault_config['targets']:
                    if target in sim.nodes:
                        sim.nodes[target].status = "FAILED"
                        sim.nodes[target].energy = 0.0

            # 物理更新
            t_now = ts.utc(2024, 1, 1, 0, 0, sim.current_time)
            for edge in sim.edges:
                if edge.edge_type == "inter_sat":
                    u = node_map[edge.src].skyfield_obj
                    v = node_map[edge.dst].skyfield_obj
                    if u and v: edge.distance_km = (u - v).at(t_now).distance().km
            
            sim.step_physics_only()
            
            # 调度决策
            if int(sim.current_time) % TD == 0 and sim.current_time > 0:
                ksp_alg.update_dynamic_graphs(sim.current_time, COMP_RATIO)
                if method_name != 'KSP': path_gen.update_graphs(sim.current_time)
                
                # 筛选未超时任务
                batch = []
                for t in sim.tasks:
                    if t.deadline > 0 and sim.current_time > t.deadline and not t.completed: continue
                    if t.ready_to_send(sim.current_time): batch.append(t)
                batch.sort(key=lambda x: x.priority, reverse=True)

                if batch:
                    plan_map = {}
                    if method_name in ['RAG', 'NO_RAG']:
                        health = adapter.get_realtime_health_report()
                        trend = adapter.analyze_traffic_trend(batch)
                        plan_map = agent.plan_batch(batch, health, trend, last_feedback)
                    elif method_name == 'GA':
                        candidates_map = {}
                        for t in batch:
                            avoid = fault_config.get('targets', []) if sim.current_time >= FAULT_TRIGGER_TIME else []
                            raw = path_gen.generate_candidates(t.src, t.dst, avoid_nodes=avoid)
                            infos = []
                            for p in raw:
                                res = sim.algorithm._calculate_path_schedule(p, t, sim.current_time)
                                if res[2] > 0.001:
                                    infos.append({'path': p, 'latency': res[1], 'energy_cost': sum(res[5].values()), 
                                                  'comm_cost': sum([e-s for s,e in res[4].values()]), 
                                                  'compute_node': list(res[0].keys())[0] if res[0] else "None"})
                            if infos: candidates_map[t.task_id] = infos
                        if candidates_map:
                            valid_ids = list(candidates_map.keys())
                            tasks_map = {t.task_id: t for t in batch}
                            ga_res = ga_optimizer.optimize(valid_ids, candidates_map, fixed_weights, sim.current_time, tasks_map)
                            for tid, res in ga_res.items(): plan_map[tid] = {"path": res['path']}

                    fail_cnt = 0
                    for task in batch:
                        task.reset_for_new_planning()
                        if method_name == 'KSP':
                            avoid = fault_config.get('targets', []) if sim.current_time >= FAULT_TRIGGER_TIME else []
                            ksp_alg.find_path(task, sim.current_time, avoid_nodes=avoid)
                        else:
                            decision = plan_map.get(task.task_id)
                            if decision and decision.get('path'):
                                p = decision['path']
                                res = sim.algorithm._calculate_path_schedule(p, task, sim.current_time)
                                if res[2] > 0:
                                    task.path = p; task.planned_chunk_size = res[2]; task.calculated_latency = res[1]
                                    task.planned_compute_slots = res[3]; task.planned_comm_slots = res[4]
                                    task.planned_energy_costs = res[5]; task.compression_type_this_chunk = "on_orbit" if res[0] else "ground"
                            else:
                                avoid = decision.get('avoid_nodes', []) if decision else []
                                ksp_alg.find_path(task, sim.current_time, avoid_nodes=avoid)
                        
                        if task.path and task.planned_chunk_size > 0.001:
                            sim._schedule_task(task)
                            chunk = task.planned_chunk_size
                            task.remaining_data_size -= chunk
                            sim.total_sent += chunk
                            # [关键] 记录到达日志
                            arr_t = sim.current_time + task.calculated_latency
                            task.data_arrivals_log.append((arr_t, chunk, task.calculated_latency))
                            
                            if task.compression_type_this_chunk == "on_orbit": sim.total_original_data_on_orbit_compressed += chunk
                            if task.remaining_data_size <= 0.001 and not task.completed:
                                task.completed = True; sim.completed_tasks_count += 1
                        else:
                            fail_cnt += 1
                            sim.failed_planning_count += 1
                    
                    if method_name in ['RAG', 'NO_RAG']:
                        last_feedback = f"上轮失败 {fail_cnt} 个。"
            
            sim.current_time += sim.time_step

    except Exception as e:
        print(f"  [Error] {e}"); traceback.print_exc()
        return {k: 0.0 for k in ["loss", "th", "latency", "jfi", "hops", "ee", "comp_util", "offload_ratio", "energy_rate", "link_util_avg", "link_util_max", "link_util_std"]}

    return calculate_advanced_metrics(sim, tasks)

def main():
    print("=== 开始多轮对比实验 (Final Version) ===")
    
    print("  Initializing Topology...")
    nodes_template, edges_template, ts = generate_topology_with_skyfield(use_cache=True)
    network_template = {'nodes': {n.node_id: n for n in nodes_template}, 'edges': edges_template}
    
    sat_ids = [n.node_id for n in nodes_template if n.node_type == 'satellite']
    gnd_ids = [n.node_id for n in nodes_template if n.node_type == 'ground']
    task_factory = TaskFactory(sat_ids, gnd_ids)
    
    # 暴力压测场景配置 (300任务, 30秒窗口, VIP高)
    scenarios = [
        {"name": "IDLE_RANDOM", "task_cfg": {"num_tasks": 50, "pattern": "RANDOM_GND", "burst_window": 300.0, "prio_mix": "NORMAL"}, "fault": "NONE"},
        {"name": "MEDIUM_RANDOM", "task_cfg": {"num_tasks": 150, "pattern": "RANDOM_GND", "burst_window": 120.0, "prio_mix": "NORMAL"}, "fault": "NONE"},
        
        # [暴力参数] 300个任务，30秒爆发 -> 确保物理带宽被撑爆
        {"name": "CONGESTION_HOTSPOT", "task_cfg": {"num_tasks": 300, "pattern": "HOTSPOT_G1", "burst_window": 30.0, "prio_mix": "VIP_HEAVY"}, "fault": "NONE"},
        
        {"name": "FAILURE_SINGLE", "task_cfg": {"num_tasks": 100, "pattern": "RANDOM_GND", "burst_window": 120.0, "prio_mix": "NORMAL"}, "fault": "SINGLE_FAIL"},
        {"name": "FAILURE_MULTI", "task_cfg": {"num_tasks": 120, "pattern": "RANDOM_GND", "burst_window": 120.0, "prio_mix": "VIP_HEAVY"}, "fault": "MULTI_FAIL"},
        
        # [暴力参数] 极限场景
        {"name": "EXTREME_MIX", "task_cfg": {"num_tasks": 400, "pattern": "HOTSPOT_G1", "burst_window": 30.0, "prio_mix": "VIP_HEAVY"}, "fault": "SINGLE_FAIL"}
    ]
    
    metrics_keys = ["loss", "th", "latency", "jfi", "hops", "ee", "comp_util", "offload_ratio", "energy_rate", "link_util_avg", "link_util_max", "link_util_std"]
    methods = ["RAG", "NO_RAG", "GA", "KSP"]
    
    summary_file = "./output/experiment_v1_summary.csv"
    if not os.path.exists("./output"): os.makedirs("./output")
    
    with open(summary_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Scenario", "Method", "Metric", "Mean", "Std", "Raw"])

    for scen in scenarios:
        print(f"\n=== SCENARIO: {scen['name']} ===")
        scenario_results = {m: {k: [] for k in metrics_keys} for m in methods}
        
        for seed in SEEDS:
            print(f"  [Seed {seed}]")
            for method in methods:
                # 1. 独立对象
                random.seed(seed); np.random.seed(seed)
                tasks = task_factory.generate_batch(scen['task_cfg'])
                
                # 2. [核心] 暴力流量注入 (确保 KSP Loss > 20%)
                if "CONGESTION" in scen['name'] or "EXTREME" in scen['name']:
                    print(f"    [DEBUG] Injecting Heavy Load for {scen['name']}...")
                    for t in tasks:
                        # 缩短 Deadline 逼迫丢包
                        t.deadline = t.creation_time + 120.0 
                        # 增大 VIP 数据量
                        if t.priority >= 3: 
                            t.original_data_size = 20.0 * 1e9  # 20 GB
                            t.remaining_data_size = 20.0 * 1e9
                
                fault_cfg, _ = task_factory.get_fault_config(scen['fault'])
                
                # 3. 运行仿真
                res = run_simulation(method, seed, tasks, fault_cfg, network_template, ts)
                for k in metrics_keys: scenario_results[method][k].append(res[k])
        
        with open(summary_file, "a", newline="") as f:
            writer = csv.writer(f)
            for method in methods:
                print(f"    Result ({method}):")
                for k in metrics_keys:
                    data = scenario_results[method][k]
                    mean = statistics.mean(data); std = statistics.stdev(data) if len(data)>1 else 0
                    writer.writerow([scen['name'], method, k, mean, std, str(data)])
                    if k in ["loss", "jfi", "th"]: print(f"      {k:<12}: {mean:.4f}")

if __name__ == "__main__":
    try: main()
    finally: global_executor.stop()