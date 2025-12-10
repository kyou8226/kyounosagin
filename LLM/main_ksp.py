# main_ksp.py
import os
import sys
import csv
import time
import statistics # [新增] 用于计算统计指标

# --- 路径设置 ---
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = current_dir 
sys.path.append(project_root)

# --- 导入模块 ---
from simulator import Simulator
from task import load_tasks_from_csv
from topology_generation import generate_topology_with_skyfield
from algorithm import K_ShortestPaths_SmartCompute_Algorithm

# --- 配置 ---
TD = 60.0 
TOTAL_TIME = 5400.0 
TASK_COMPUTE_WORKLOAD = 20.0
COMPRESSION_RATIO = 0.01
TARGET_CSV = "./data/large_mixed.csv" 
# {时间(s): [失效节点列表]}
FAILURE_SCHEDULE = {
    2400: ["S5"],
    3600: ["S12", "S13"] # 支持多点故障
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

def main():
    if not os.path.exists(TARGET_CSV):
        print(f"错误: 未找到任务文件 {TARGET_CSV}")
        return

    # 1. 加载 (原有逻辑)
    print(f"正在加载任务: {TARGET_CSV} ...")
    all_tasks = load_tasks_from_csv(TARGET_CSV, TD, TASK_COMPUTE_WORKLOAD, COMPRESSION_RATIO)
    
    print("正在初始化 Skyfield 轨道模型...")
    nodes, edges, ts = generate_topology_with_skyfield()
    network = {'nodes': {n.node_id: n for n in nodes}, 'edges': edges}
    node_map = network['nodes']
    
    # 2. 初始化 (原有逻辑)
    ksp_alg = K_ShortestPaths_SmartCompute_Algorithm(network, TD, k_paths=5)
    sim = Simulator(network, all_tasks, ksp_alg, TD, 1.0, TOTAL_TIME)
    
    # 补全统计变量
    for edge in sim.edges: edge.total_traffic_bytes = 0.0
    if not hasattr(sim, 'total_actual_traffic'): sim.total_actual_traffic = 0.0
    if not hasattr(sim, 'total_original_data_on_orbit_compressed'): sim.total_original_data_on_orbit_compressed = 0.0
    if not hasattr(sim, 'total_original_data_ground_computed'): sim.total_original_data_ground_computed = 0.0
    
    if not os.path.exists("./output"): os.makedirs("./output")
    
    # 原有的 Trace 文件
    metrics_file = "./output/simulation_metrics_KSP.csv"
    trace_file = "./output/decision_trace_KSP.csv"
    path_stats_file = "./output/path_stats_KSP.csv"
    link_stats_file = "./output/link_stats_KSP.csv"
    
    with open(metrics_file, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["Time", "Active_Tasks", "Success_Tasks", "Failed_Tasks", 
                                "Total_Sent_GB", "Packet_Loss_Rate", "Avg_Latency", "Mode", "Algo_Time_s"])
    with open(trace_file, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["Time", "TaskID", "Source", "Dest", "Decision_By", "Path", "Latency", "Compression"])
    with open(path_stats_file, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["Time", "TaskID", "HopCount", "PhysicalDist_km", "TotalLatency", "PropDelay", "QueueDelay"])

    print("=== 仿真开始 (Pure KSP Baseline) ===")
    active_avoid_nodes = set() 

    # 4. 主循环 (原有逻辑，完全不动)
    while sim.current_time < sim.total_time:
        current_step = int(sim.current_time)
        
        # 故障注入
        if current_step in FAILURE_SCHEDULE:
            targets = FAILURE_SCHEDULE[current_step]
            for t_node in targets:
                if t_node in sim.nodes:
                    print(f"\n!!! [事件] {t_node} 发生故障 @ T={current_step}s !!!")
                    sim.nodes[t_node].status = "FAILED"
                    sim.nodes[t_node].energy = 0.0 
                    active_avoid_nodes.add(t_node) 
        
        # 状态维护
        for t_node in active_avoid_nodes:
            if t_node in sim.nodes:
                sim.nodes[t_node].status = "FAILED"
                sim.nodes[t_node].energy = 0.0
        
        # 物理更新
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
        
        # 调度
        if int(sim.current_time) % TD == 0 and sim.current_time > 0:
            print(f"\n[T={sim.current_time}] 周期调度 (KSP)...")
            algo_start_time = time.time()
            
            ksp_alg.update_dynamic_graphs(sim.current_time, COMPRESSION_RATIO)
            avoid_list = list(active_avoid_nodes)
            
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
                for task in batch:
                    task.reset_for_new_planning()
                    decision_source = "KSP"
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
                        
                        # 路径特征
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
                            csv.writer(f).writerow([
                                sim.current_time, task.task_id, task.src, task.dst,
                                decision_source, "->".join(task.path), 
                                f"{task.calculated_latency:.2f}", task.compression_type_this_chunk
                            ])

                        # 状态更新
                        task.remaining_data_size -= chunk_size
                        sim.total_sent += chunk_size
                        if task.compression_type_this_chunk == "on_orbit":
                            sim.total_actual_traffic += chunk_size * task.compression_ratio
                            sim.total_original_data_on_orbit_compressed += chunk_size
                        else:
                            sim.total_actual_traffic += chunk_size
                            sim.total_original_data_ground_computed += chunk_size

                        # [关键] 记录到达日志，保证后续计算指标时有数据
                        arrival_time = sim.current_time + task.calculated_latency
                        task.data_arrivals_log.append((arrival_time, chunk_size, task.calculated_latency))
                        batch_latencies.append(task.calculated_latency)
                        
                        if task.remaining_data_size <= 0.001 and not task.completed:
                            task.completed = True
                            sim.completed_tasks_count += 1
                            sim.total_original_data_of_completed_tasks += task.original_data_size
                        success_cnt += 1
                    else:
                        print(f"    [Task {task.task_id}] Failed")
                        sim.failed_planning_count += 1
                        fail_cnt += 1
            
            algo_end = time.time()
            avg_lat = sum(batch_latencies) / len(batch_latencies) if batch_latencies else 0.0
            
            with open(metrics_file, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([
                    round(sim.current_time, 1), len(batch) if batch else 0, success_cnt, fail_cnt,
                    round(sim.total_sent / 1e9, 3), round(fail_cnt/len(batch) if batch else 0, 4),
                    round(avg_lat, 4), "KSP", round(algo_end - algo_start_time, 4)
                ])

    # 5. 结束与导出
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
    
    # 保存文件 result_KSP.csv (供 merge_results.py 使用)
    plot_csv_file = "./output/result_KSP.csv"
    with open(plot_csv_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Scenario", "Method", "Metric", "Mean", "Std", "Raw"])
        
        scenario_name = "LARGE_MIXED_CSV"
        method_name = "KSP"
        
        for key, value in final_metrics.items():
            # 单次运行 Std 为 0
            writer.writerow([scenario_name, method_name, key, value, 0.0, str([value])])
            print(f"  -> {key}: {value:.4f}")
            
    print(f"[Plotting Data] 已保存至 {plot_csv_file}")

if __name__ == "__main__":
    main()