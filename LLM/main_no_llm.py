# LLM/main_no_llm.py
import os
import sys
import csv
import time
import statistics # [新增] 用于计算统计指标

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.append(project_root)

from simulator import Simulator
from task import load_tasks_from_csv
from topology_generation import generate_topology_with_skyfield
from algorithm import K_ShortestPaths_SmartCompute_Algorithm
from RL.path_generator import PathCandidateGenerator
from LLM.adapter import SimulationAdapter
from LLM.ga_optimizer import GeneticBatchOptimizer

TD = 60.0
TOTAL_TIME = 5400.0 
target_csv = "./data/large_mixed.csv"
FIXED_WEIGHTS = {'conflict': 20.0, 'latency': 50.0, 'energy': 5.0}

# {时间(s): [失效节点列表]}
FAILURE_SCHEDULE = {
    2400: ["S5"],
    3600: ["S12", "S13"] 
}

# =========================================================
# [新增] 全指标计算工具函数 (复制粘贴，保证所有脚本一致)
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
            # 严格按照 Deadline 统计丢包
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
        jfi = 1.0 if not all_tasks else 0.0
    avg_hops = statistics.mean(hop_counts) if hop_counts else 0.0

    # 3. 计算与能量
    sat_nodes = [n for n in sim.nodes.values() if n.node_type == 'satellite']
    total_cap = sum(n.energy_capacity for n in sat_nodes)
    total_cons = sum(n.energy_capacity - n.energy for n in sat_nodes)
    
    energy_rate = total_cons / total_cap if total_cap > 0 else 0.0
    ee = ((arrived_data * 8) / 1e6) / total_cons if total_cons > 0 else 0.0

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

def prepare_ga_candidates(tasks, sim, path_gen, current_time, avoid_nodes=None):
    if avoid_nodes is None: avoid_nodes = []
    candidates_map = {}
    total = len(tasks)
    print(f"    ...搜索路径 (K={path_gen.k_paths})...")
    start_t = time.time()
    
    for i, t in enumerate(tasks):
        # 进度条逻辑
        elapsed = time.time() - start_t
        avg_t = elapsed / (i + 1)
        eta = avg_t * (total - i - 1)
        
        # 使用 \r 覆盖当前行
        sys.stdout.write(f"\r    >>> 任务 {i+1}/{total} | 耗时:{elapsed:.1f}s | ETA:{eta:.1f}s")
        sys.stdout.flush()
        
        raw_paths = path_gen.generate_candidates(t.src, t.dst, avoid_nodes=avoid_nodes)
        path_infos = []
        for p in raw_paths:
            res = sim.algorithm._calculate_path_schedule(p, t, current_time)
            if res[2] > 0.001:
                comp_node = list(res[0].keys())[0] if res[0] else "None"
                eng_cost = sum(res[5].values()) 
                path_infos.append({
                    'path': p, 'latency': res[1],
                    'energy_cost': eng_cost,
                    'comm_cost': sum([e-s for s,e in res[4].values()]),
                    'compute_node': comp_node
                })
        if path_infos: candidates_map[t.task_id] = path_infos
        
    print("") # 打印一个换行符，结束进度条行
    return candidates_map

def main():
    if not os.path.exists(target_csv):
        print(f" 未找到任务文件 {target_csv}")
        return

    # 1. 加载 (原有逻辑)
    all_tasks = load_tasks_from_csv(target_csv, TD, 20.0, 0.01)
    
    nodes, edges, ts = generate_topology_with_skyfield()
    network = {'nodes': {n.node_id: n for n in nodes}, 'edges': edges}
    
    ksp_alg = K_ShortestPaths_SmartCompute_Algorithm(network, TD)
    path_gen = PathCandidateGenerator(network, TD, k_paths=10) # K=10 比较均衡
    sim = Simulator(network, all_tasks, ksp_alg, TD, 1.0, TOTAL_TIME)
    
    for edge in sim.edges:
        edge.total_traffic_bytes = 0.0
    
    if not hasattr(sim, 'total_actual_traffic'): sim.total_actual_traffic = 0.0
    if not hasattr(sim, 'total_original_data_on_orbit_compressed'): sim.total_original_data_on_orbit_compressed = 0.0
    if not hasattr(sim, 'total_original_data_ground_computed'): sim.total_original_data_ground_computed = 0.0

    ga_optimizer = GeneticBatchOptimizer(generations=50, log_file="output/ga_evolution_log_pure.csv")
    
    if not os.path.exists("./output"): os.makedirs("./output")
    metrics_file = "./output/metrics_NO_LLM_PureGA.csv"
    trace_file = "./output/trace_NO_LLM_PureGA.csv"
    path_stats_file = "./output/path_stats_PureGA.csv"
    link_stats_file = "./output/link_stats_PureGA.csv"

    # 初始化所有 CSV 头
    with open(metrics_file, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["Time", "Active_Tasks", "Success_Tasks", "Failed_Tasks", 
                         "Total_Sent_GB", "Packet_Loss_Rate", "Avg_Latency", "Mode", "Algo_Time_s"])
    with open(trace_file, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["Time", "TaskID", "Source", "Dest", "Decision_By", "Path", "Latency"])
    with open(path_stats_file, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["Time", "TaskID", "HopCount", "PhysicalDist_km", "TotalLatency", "PropDelay", "QueueDelay"])

    print(f"=== 仿真开始 (NO LLM Mode) | 权重: {FIXED_WEIGHTS} ===")

    active_avoid_nodes = set() 

    # 4. 主循环 (原有逻辑，完全不动)
    while sim.current_time < sim.total_time:
        avoid_list = list(active_avoid_nodes)
        
        # [故障注入逻辑]
        current_step = int(sim.current_time)
        if current_step in FAILURE_SCHEDULE:
            targets = FAILURE_SCHEDULE[current_step]
            for t_node in targets:
                if t_node in sim.nodes:
                    print(f"\n!!! [事件] {t_node} 发生故障 @ T={current_step}s !!!")
                    sim.nodes[t_node].status = "FAILED"
                    sim.nodes[t_node].energy = 0.0 
                    active_avoid_nodes.add(t_node) 

        # [维持失效]
        for t_node in active_avoid_nodes:
            if t_node in sim.nodes:
                sim.nodes[t_node].status = "FAILED"
                sim.nodes[t_node].energy = 0.0

        # [物理层更新]
        t_now = ts.utc(2024, 1, 1, 0, 0, sim.current_time)
        for edge in sim.edges:
            if edge.edge_type == "inter_sat":
                u = network['nodes'][edge.src].skyfield_obj
                v = network['nodes'][edge.dst].skyfield_obj
                if u and v: edge.distance_km = (u - v).at(t_now).distance().km
            elif edge.edge_type in ["sat_ground", "ground_link"]:
                n1 = network['nodes'][edge.src]
                n2 = network['nodes'][edge.dst]
                edge.distance_km = (n1.skyfield_obj - n2.skyfield_obj).at(t_now).distance().km

        sim.step_physics_only()
        sim.current_time += sim.time_step
        
        # [调度层]
        if int(sim.current_time) % TD == 0 and sim.current_time > 0:
            print(f"\n[T={sim.current_time}] 周期调度 (Pure GA)...")
            algo_start_time = time.time()
            
            ksp_alg.update_dynamic_graphs(sim.current_time, 0.01)
            path_gen.update_graphs(sim.current_time)
            
            batch = []
            for t in sim.tasks:
                if t.deadline > 0 and sim.current_time > t.deadline and not t.completed: continue 
                if t.ready_to_send(sim.current_time): batch.append(t)
            batch.sort(key=lambda x: x.priority, reverse=True)
            
            success_cnt = 0
            fail_cnt = 0
            batch_latencies = []

            if batch:
                print(f"    活跃任务数: {len(batch)}")

                # [关键] 传入故障列表给候选生成器
                candidates = prepare_ga_candidates(batch, sim, path_gen, sim.current_time, avoid_nodes=avoid_list)
                
                plan_map = {}
                if candidates:
                    valid_task_ids = list(candidates.keys())
                    tasks_map = {t.task_id: t for t in batch}
                    ga_results = ga_optimizer.optimize(valid_task_ids, candidates, FIXED_WEIGHTS, sim.current_time, tasks_map)
                    for tid, res in ga_results.items():
                        plan_map[tid] = {"path": res['path']}

                for task in batch:
                    task.reset_for_new_planning()
                    decision = plan_map.get(task.task_id)
                    decision_source = "PureGA"
                    
                    if decision and decision['path']:
                        res = sim.algorithm._calculate_path_schedule(decision['path'], task, sim.current_time)
                        if res[2] > 0:
                            task.path = decision['path']
                            task.planned_chunk_size = res[2]
                            task.calculated_latency = res[1]
                            task.planned_compute_slots = res[3]
                            task.planned_comm_slots = res[4]
                            task.planned_energy_costs = res[5]
                            task.compression_type_this_chunk = "on_orbit" if res[0] else "ground"
                    
                    if not task.path:
                        decision_source = "Fallback(KSP)"
                        ksp_alg.find_path(task, sim.current_time, avoid_nodes=avoid_list)
                    
                    if task.path and task.planned_chunk_size > 0.001:
                        sim._schedule_task(task)
                        
                        chunk_size = task.planned_chunk_size
                        # 流量统计
                        for i in range(len(task.path) - 1):
                            src, dst = task.path[i], task.path[i+1]
                            for e in sim.edges:
                                if e.src == src and e.dst == dst:
                                    e.total_traffic_bytes += chunk_size
                                    break
                        
                        # 路径特征统计
                        hop_count = len(task.path) - 1
                        phys_dist = 0.0
                        prop_delay = 0.0
                        SPEED_OF_LIGHT = 300000.0
                        for i in range(len(task.path) - 1):
                            src, dst = task.path[i], task.path[i+1]
                            for e in sim.edges:
                                if e.src == src and e.dst == dst:
                                    d = getattr(e, 'distance_km', 1000.0)
                                    phys_dist += d
                                    prop_delay += d / SPEED_OF_LIGHT
                                    break
                        total_lat = task.calculated_latency
                        queue_delay = max(0.0, total_lat - prop_delay)
                        
                        with open(path_stats_file, "a", newline="", encoding="utf-8") as f:
                            csv.writer(f).writerow([
                                sim.current_time, task.task_id, hop_count, 
                                f"{phys_dist:.2f}", f"{total_lat:.4f}", 
                                f"{prop_delay:.4f}", f"{queue_delay:.4f}"
                            ])

                        print(f"    [Task {task.task_id}] {decision_source} | Path: {'->'.join(task.path)} | Lat: {task.calculated_latency:.2f}s")
                        
                        with open(trace_file, "a", newline="", encoding="utf-8") as f:
                            csv.writer(f).writerow([sim.current_time, task.task_id, task.src, task.dst, 
                                             decision_source, "->".join(task.path), f"{task.calculated_latency:.2f}"])
                        
                        task.remaining_data_size -= chunk_size
                        sim.total_sent += chunk_size
                        if task.compression_type_this_chunk == "on_orbit":
                            sim.total_actual_traffic += chunk_size * task.compression_ratio
                            sim.total_original_data_on_orbit_compressed += chunk_size
                        else:
                            sim.total_actual_traffic += chunk_size
                            sim.total_original_data_ground_computed += chunk_size
                        task.data_arrivals_log.append((sim.current_time + task.calculated_latency, chunk_size, task.calculated_latency))
                        batch_latencies.append(task.calculated_latency)

                        if task.remaining_data_size <= 0.001 and not task.completed:
                            task.completed = True
                            sim.completed_tasks_count += 1
                            sim.total_original_data_of_completed_tasks += task.original_data_size
                        success_cnt += 1
                    else:
                        print(f"    [Task {task.task_id}] Failed")
                        fail_cnt += 1
                        sim.failed_planning_count += 1

            algo_end = time.time()
            avg_lat = sum(batch_latencies) / len(batch_latencies) if batch_latencies else 0.0
            print(f"   算法耗时: {algo_end - algo_start_time:.4f} s | Avg Lat: {avg_lat:.2f}s")
            
            with open(metrics_file, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([
                    round(sim.current_time, 1), len(batch) if batch else 0, success_cnt, fail_cnt,
                    round(sim.total_sent / 1e9, 3), round(fail_cnt/len(batch) if batch else 0, 4),
                    round(avg_lat, 4), "PureGA", round(algo_end - algo_start_time, 4)
                ])

    print("\n[统计] 正在导出链路流量统计...")
    with open(link_stats_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["LinkID", "Type", "TotalTraffic_GB"])
        for e in sim.edges:
            link_id = f"{e.src}->{e.dst}"
            writer.writerow([link_id, e.edge_type, f"{e.total_traffic_bytes/1e9:.6f}"])
    print(f"链路统计已保存至 {link_stats_file}")

    if hasattr(sim, 'print_statistics'): sim.print_statistics()
    
    # =========================================================
    # [新增] 核心修改：仿真结束后，计算全指标并保存
    # =========================================================
    print("\n[Plotting Data] 正在计算画图所需的 12 个指标...")
    final_metrics = calculate_advanced_metrics(sim, all_tasks)
    
    # 保存文件 result_GA.csv
    plot_csv_file = "./output/result_GA.csv"
    with open(plot_csv_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Scenario", "Method", "Metric", "Mean", "Std", "Raw"])
        
        scenario_name = "LARGE_MIXED_CSV"
        method_name = "GA"
        
        for key, value in final_metrics.items():
            writer.writerow([scenario_name, method_name, key, value, 0.0, str([value])])
            print(f"  -> {key}: {value:.4f}")
            
    print(f"[Plotting Data] 已保存至 {plot_csv_file}")

if __name__ == "__main__":
    main()