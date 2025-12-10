# LLM/main_agent.py
import os
import sys
import csv
import time
import statistics
import numpy as np # 用于辅助计算

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.append(project_root)

from simulator import Simulator
from task import load_tasks_from_csv
from topology_generation import generate_topology_with_skyfield
from algorithm import K_ShortestPaths_SmartCompute_Algorithm
from RL.path_generator import PathCandidateGenerator
from LLM.adapter import SimulationAdapter
from LLM.agent_core import AgentCore 
from LLM.async_executor import global_executor 

# --- 配置 ---
API_KEY = "sk-1b80d40868fb47668c075a368d5c420e" 
TD = 60.0 
TOTAL_TIME = 5400.0 
TASK_COMPUTE_WORKLOAD = 20.0
COMPRESSION_RATIO = 0.01
TARGET_CSV = "./data/large_mixed.csv"

# 故障注入表
FAILURE_SCHEDULE = {
    2400: ["S5"],
    3000: ["S12", "S13"] 
}

# =========================================================
# [新增] 全指标计算工具函数 (只计算，不影响逻辑)
# =========================================================
def calculate_advanced_metrics(sim, all_tasks):
    """
    计算画图所需的 12 个核心指标
    """
    total_needed = sum(t.original_data_size for t in all_tasks)
    arrived_data = 0.0
    task_throughputs = []
    latencies = []
    hop_counts = []
    
    for task in all_tasks:
        task_arr = 0.0
        for (arr_t, size, lat) in task.data_arrivals_log:
            # 严格按照 Deadline 统计丢包 (即便仿真逻辑没变，统计口径要严)
            # 如果你的CSV里 deadline 为0，默认视为无穷大(不超时)
            limit = task.deadline if task.deadline > 0 else sim.total_time
            if arr_t <= limit:
                arrived_data += size
                task_arr += size
                latencies.append(lat)
        task_throughputs.append(task_arr)
        
        if task_arr > 0 and task.path:
            hop_counts.append(len(task.path) - 1)

    # 1. 核心效能
    loss_rate = 1.0 - (arrived_data / max(total_needed, 1.0))
    th_gb = arrived_data / 1e9
    avg_latency = statistics.mean(latencies) if latencies else 0.0

    # 2. 质量与效率
    x = task_throughputs
    if x and sum(x) > 0:
        jfi = (sum(x)**2) / (len(x) * sum([xi**2 for xi in x]))
    else:
        jfi = 1.0 if not all_tasks else 0.0 # 空集视为公平
    avg_hops = statistics.mean(hop_counts) if hop_counts else 0.0

    # 3. 计算与能量
    sat_nodes = [n for n in sim.nodes.values() if n.node_type == 'satellite']
    total_cap = sum(n.energy_capacity for n in sat_nodes)
    total_cons = sum(n.energy_capacity - n.energy for n in sat_nodes)
    
    energy_rate = total_cons / total_cap if total_cap > 0 else 0.0
    ee = ((arrived_data * 8) / 1e6) / total_cons if total_cons > 0 else 0.0 # Mb/J

    # 计算利用率
    total_comp_busy = sum(sum(e-s for s,e in n.compute_queue) for n in sat_nodes)
    comp_util = total_comp_busy / (len(sat_nodes) * sim.total_time) if sat_nodes else 0.0

    # 卸载率
    success_tasks = [t for t in all_tasks if t.completed]
    offload_cnt = 0
    for t in success_tasks:
        c_node = list(t.compute_split.keys())[0] if t.compute_split else None
        if c_node and c_node != t.src:
            offload_cnt += 1
    offload_ratio = offload_cnt / len(success_tasks) if success_tasks else 0.0

    # 4. 链路健康度
    link_utils = []
    for edge in sim.edges:
        busy = sum(e-s for s,e in edge.queue)
        avail = 0.0
        for (ws, we, _) in edge.windows:
            eff_s = max(0, ws); eff_e = min(sim.total_time, we)
            if eff_e > eff_s: avail += (eff_e - eff_s)
        if avail < 1.0: avail = sim.total_time
        link_utils.append(busy/avail)

    link_util_avg = statistics.mean(link_utils) if link_utils else 0.0
    link_util_max = max(link_utils) if link_utils else 0.0
    link_util_std = statistics.stdev(link_utils) if len(link_utils)>1 else 0.0

    return {
        "loss": loss_rate, "th": th_gb, "latency": avg_latency,
        "jfi": jfi, "hops": avg_hops, "ee": ee,
        "comp_util": comp_util, "offload_ratio": offload_ratio, "energy_rate": energy_rate,
        "link_util_avg": link_util_avg, "link_util_max": link_util_max, "link_util_std": link_util_std
    }

def main():
    if not os.path.exists(TARGET_CSV):
        print(f"错误: 未找到任务文件 {TARGET_CSV}")
        return

    # 1. 加载 (原有逻辑)
    print(f"正在加载任务: {TARGET_CSV} ...")
    all_tasks = load_tasks_from_csv(TARGET_CSV, TD, TASK_COMPUTE_WORKLOAD, COMPRESSION_RATIO)
    print("正在初始化 Skyfield 轨道模型...")
    nodes, edges, ts = generate_topology_with_skyfield(use_cache=True)
    network = {'nodes': {n.node_id: n for n in nodes}, 'edges': edges}
    
    # 2. 初始化模块 (原有逻辑)
    ksp_alg = K_ShortestPaths_SmartCompute_Algorithm(network, TD)
    path_gen = PathCandidateGenerator(network, TD, k_paths=15)
    sim = Simulator(network, all_tasks, ksp_alg, TD, 1.0, TOTAL_TIME)
    
    # 补全统计变量 (防止报错，不影响逻辑)
    for edge in sim.edges: edge.total_traffic_bytes = 0.0
    if not hasattr(sim, 'total_actual_traffic'): sim.total_actual_traffic = 0.0
    if not hasattr(sim, 'total_original_data_on_orbit_compressed'): sim.total_original_data_on_orbit_compressed = 0.0
    if not hasattr(sim, 'total_original_data_ground_computed'): sim.total_original_data_ground_computed = 0.0
    
    adapter = SimulationAdapter(sim, path_gen)
    agent = AgentCore(api_key=API_KEY, adapter=adapter)
    
    # 3. 日志初始化 (原有逻辑)
    if not os.path.exists("./output"): os.makedirs("./output")
    metrics_file = "./output/simulation_metrics.csv"
    trace_file = "./output/decision_trace.csv"
    path_stats_file = "./output/path_stats_RAG.csv"
    link_stats_file = "./output/link_stats_RAG.csv"
    
    # [原有逻辑：写表头]
    with open(metrics_file, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["Time", "Active_Tasks", "Is_Anomaly", "Success_GB", "Agent_Mode", "Algo_Time_s"])
    with open(trace_file, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["Time", "TaskID", "Source", "Dest", "Decision_By", "Path", "Latency", "Compression"])
    with open(path_stats_file, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["Time", "TaskID", "HopCount", "PhysicalDist_km", "TotalLatency", "PropDelay", "QueueDelay"])

    print("=== 仿真开始 (State-Triggered Agent Mode) ===")
    
    active_avoid_nodes = set()
    last_feedback = "无历史记录"
    
    # 4. 主循环 (完全保持你的原有逻辑，一行不动)
    while sim.current_time < sim.total_time:
        current_step = int(sim.current_time)
        
        # [A] 物理层故障注入
        if current_step in FAILURE_SCHEDULE:
            targets = FAILURE_SCHEDULE[current_step]
            print(f"\n!!! [事件] 故障注入: {targets} @ T={current_step}s !!!")
            active_avoid_nodes.update(targets)

        # 强制状态更新
        for t_node in active_avoid_nodes:
            if t_node in sim.nodes:
                sim.nodes[t_node].status = "FAILED"
                sim.nodes[t_node].energy = 0.0

        sim.step_physics_only()
        
        
        # [B] 决策逻辑触发 (周期性 OR 事件触发)
        is_periodic = (current_step % TD == 0 and current_step > 0)
        is_event_triggered = (current_step in FAILURE_SCHEDULE)
        
        if is_periodic or is_event_triggered:
            print(f"\n[T={sim.current_time}] 调度周期...")
            algo_start_time = time.time()
            
            # 更新图权重
            ksp_alg.update_dynamic_graphs(sim.current_time, COMPRESSION_RATIO)
            path_gen.update_graphs(sim.current_time)
            trend = adapter.analyze_traffic_trend(active_batch)
            # 1. 收集活跃任务
            active_batch = []
            for t in sim.tasks:
                if t.deadline > 0 and sim.current_time > t.deadline and not t.completed: continue
                if t.ready_to_send(sim.current_time): active_batch.append(t)
            
            active_batch.sort(key=lambda x: x.priority, reverse=True)
            
            # 2. Adapter 检测网络状态
            is_anomaly, reason = adapter.detect_anomaly(active_batch)
            
            plan_map = {}
            agent_mode = "Routine_KSP"

            if is_anomaly:
                print(f"    [触发 Agent] 原因: {reason}")
                agent_mode = "LLM_Optimized"
                
                # 只有异常时才调用 LLM + GA
                health = adapter.get_realtime_health_report()
                trend = adapter.analyze_traffic_trend(active_batch)
                plan_map = agent.plan_batch(active_batch, health, trend, last_feedback)
            else:
                print(f"    [平稳] 网络健康，使用 KSP 快速路由。")

            # 3. 统一执行调度
            success_cnt = 0
            
            for task in active_batch:
                task.reset_for_new_planning()
                decision_source = "KSP"
                
                # 优先尝试 Agent 的决策 (如果被触发且有结果)
                if task.task_id in plan_map:
                    decision = plan_map[task.task_id]
                    if decision.get('path'):
                        # GA 路径
                        p = decision['path']
                        res = sim.algorithm._calculate_path_schedule(p, task, sim.current_time)
                        if res[2] > 0:
                            task.path = p
                            task.planned_chunk_size = res[2]
                            task.calculated_latency = res[1]
                            task.planned_compute_slots = res[3]
                            task.planned_comm_slots = res[4]
                            task.planned_energy_costs = res[5]
                            task.compression_type_this_chunk = "on_orbit"
                            decision_source = "Agent(GA)"
                    else:
                        # 仅避让建议
                        avoid_list = decision.get('avoid_nodes', [])
                        final_avoid = list(set(avoid_list) | active_avoid_nodes)
                        ksp_alg.find_path(task, sim.current_time, avoid_nodes=final_avoid)
                        decision_source = "Agent(Avoid)"
                
                # 兜底 / 常规 KSP
                if not task.path:
                    ksp_alg.find_path(task, sim.current_time, avoid_nodes=list(active_avoid_nodes))
                
                # 提交调度
                if task.path and task.planned_chunk_size > 0.001:
                    sim._schedule_task(task)
                    
                    chunk_size = task.planned_chunk_size
                    task.remaining_data_size -= chunk_size
                    sim.total_sent += chunk_size
                    success_cnt += 1
                    arrival_time = sim.current_time + task.calculated_latency
                    task.data_arrivals_log.append((arrival_time, chunk_size, task.calculated_latency))
                    
                    with open(trace_file, "a", newline="", encoding="utf-8") as f:
                        csv.writer(f).writerow([sim.current_time, task.task_id, task.src, task.dst, 
                                         decision_source, "->".join(task.path), 
                                         f"{task.calculated_latency:.2f}", 
                                         task.compression_type_this_chunk])
                    
                    if task.remaining_data_size <= 0.001 and not task.completed:
                        task.completed = True
                        sim.completed_tasks_count += 1
                        sim.total_original_data_of_completed_tasks += task.original_data_size

            algo_end = time.time()
            
            # 生成反馈 (仅当 LLM 被触发时才有意义，但此处统一记录)
            fail_cnt = len(active_batch) - success_cnt
            last_feedback = f"上轮状态: {reason}。成功 {success_cnt}/{len(active_batch)}。"
            
            with open(metrics_file, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([
                    round(sim.current_time, 1), len(active_batch), 1 if is_anomaly else 0,
                    round(sim.total_sent / 1e9, 3), agent_mode, round(algo_end - algo_start_time, 4)
                ])

        sim.current_time += sim.time_step

    # 5. [原有逻辑] 统计导出
    print("\n[统计] 正在导出链路流量统计...")
    with open(link_stats_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["LinkID", "Type", "TotalTraffic_GB"])
        for e in sim.edges:
            link_id = f"{e.src}->{e.dst}"
            writer.writerow([link_id, e.edge_type, f"{e.total_traffic_bytes/1e9:.6f}"])
            
    if hasattr(sim, 'print_statistics'): sim.print_statistics()
    
    # =========================================================
    # [新增] 核心修改：仿真结束后，计算全指标并保存供画图使用
    # =========================================================
    print("\n[Plotting Data] 正在计算画图所需的 12 个指标...")
    final_metrics = calculate_advanced_metrics(sim, all_tasks)
    
    # 保存文件 result_RAG.csv
    plot_csv_file = "./output/result_RAG.csv"
    with open(plot_csv_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Scenario", "Method", "Metric", "Mean", "Std", "Raw"])
        
        # 你的CSV对应的是 "CustomCSV" 场景，方法是 "RAG"
        scenario_name = "LARGE_MIXED_CSV"
        method_name = "RAG"
        
        for key, value in final_metrics.items():
            # 单次运行 Std 为 0
            writer.writerow([scenario_name, method_name, key, value, 0.0, str([value])])
            print(f"  -> {key}: {value:.4f}")
            
    print(f"[Plotting Data] 已保存至 {plot_csv_file} (可供 merge_results.py 使用)")
    
    global_executor.stop()

if __name__ == "__main__":
    main()