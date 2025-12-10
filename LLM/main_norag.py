# LLM/main_agent_no_rag.py
import os
import sys
import json
import csv
import time
import traceback

# --- 1. 路径设置 ---
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.append(project_root)

# --- 2. 导入模块 ---
from simulator import Simulator
from task import load_tasks_from_csv
from topology_generation import generate_topology_with_skyfield
from algorithm import K_ShortestPaths_SmartCompute_Algorithm
from RL.path_generator import PathCandidateGenerator
from LLM.adapter import SimulationAdapter
from LLM.async_executor import global_executor 

# 导入基类和工具
from LLM.agent_core import AgentCore
from LLM.tools import build_prompt
from LLM.validator import PlanValidator

# --- 3. 配置 ---
API_KEY = "sk-1b80d40868fb47668c075a368d5c420e" 
TD = 60.0 
TOTAL_TIME = 5400.0 
TASK_COMPUTE_WORKLOAD = 20.0
COMPRESSION_RATIO = 0.01

try:
    from openai import AsyncOpenAI
except ImportError:
    print("错误: 缺少 'openai' 库。")
    sys.exit(1)

# ==============================================================================
# [核心修改] 定义一个“失忆”的 Agent 类 (No RAG)
# ==============================================================================
class AgentCoreNoRAG(AgentCore):
    def __init__(self, api_key: str, adapter, model_name="deepseek-chat"):
        # 完全复刻父类初始化，但【不加载 RAGMemory】
        self.model_name = model_name
        self.adapter = adapter
        self.validator = PlanValidator(adapter.graph)
        self.executor = global_executor 
        
        # [修改点] 显式置空 Memory，不仅省内存，也防止误用
        self.memory = None 
        
        self.client = AsyncOpenAI(
             api_key=api_key, 
             base_url="https://api.deepseek.com/v1" 
        )
        if not os.path.exists("output"): os.makedirs("output")

    def plan_batch(self, tasks, health_report, trend_report, history_feedback):
        """
        重写规划方法：跳过检索步骤，直接构建空上下文
        """
        print(f"    >>> 呼叫 Agent (NO RAG): {len(tasks)} 任务...")
        
        # [修改点] 强制 RAG 上下文为空
        rag_context = ""
        print("    纯LLM")

        # 构建 Prompt (传入空 context)
        prompt = build_prompt(tasks, health_report, trend_report, history_feedback, rag_context)

        async def _task():
            return await self._call_llm_async(prompt)
        
        try:
            raw_output = self.executor.submit(_task())
            
            # 记录日志 (文件名区分开)
            with open("llm_raw_response_log_NO_RAG.txt", "a", encoding="utf-8") as f:
                f.write("\n" + "="*60 + "\n")
                f.write(f"--- Time: {self.adapter.sim.current_time}s ---\n")
                f.write(f"[Mode]: NO RAG (Pure LLM)\n")
                f.write(f"[Prompt Head]: ...{health_report}...\n")
                f.write(f"[LLM Response]:\n{raw_output}\n")

            strategy = self.parse_and_map_strategy(raw_output)
            if not strategy:
                print("JSON 解析失败，降级。")
                return {}
            
            mode = strategy['mode']
            weights = strategy['weights']
            avoid = strategy['avoid_nodes']
            
            print(f"    最终策略: {mode} | 权重: {weights}")
            
            final_plan_map = {}
            
            if mode == "GA_OPTIMIZATION":
                # 复用父类的执行逻辑
                ga_result = self._execute_ga(tasks, weights, avoid, self.adapter.sim.current_time)
                for tid, info in ga_result.items():
                    final_plan_map[tid] = {
                        "task_id": tid,
                        "strategy": "GA",
                        "path": info['path'], 
                        "avoid_nodes": avoid
                    }
            else:
                for t in tasks:
                    final_plan_map[t.task_id] = {
                        "task_id": t.task_id,
                        "strategy": "DIRECT",
                        "path": [], 
                        "avoid_nodes": avoid
                    }

            return final_plan_map

        except Exception as e:
            print(f"运行时错误: {e}")
            traceback.print_exc()
            return {}

# ==============================================================================
# 主函数 (逻辑与 main_agent.py 完全一致，仅替换类和输出文件名)
# ==============================================================================
def main():
    target_csv = "./data/large_mixed.csv" 
    if not os.path.exists(target_csv):
        print(f" 未找到任务文件 {target_csv}")
        return

    print(f"正在加载任务: {target_csv} ...")
    all_tasks = load_tasks_from_csv(target_csv, TD, TASK_COMPUTE_WORKLOAD, COMPRESSION_RATIO)
    
    print("正在初始化 Skyfield 轨道模型...")
    nodes, edges, ts = generate_topology_with_skyfield()
    network = {'nodes': {n.node_id: n for n in nodes}, 'edges': edges}
    node_map = network['nodes']
    
    ksp_alg = K_ShortestPaths_SmartCompute_Algorithm(network, TD)
    path_gen = PathCandidateGenerator(network, TD, k_paths=5) 
    sim = Simulator(network, all_tasks, ksp_alg, TD, 1.0, TOTAL_TIME)
    
    if not hasattr(sim, 'total_actual_traffic'): sim.total_actual_traffic = 0.0
    if not hasattr(sim, 'total_original_data_on_orbit_compressed'): sim.total_original_data_on_orbit_compressed = 0.0
    if not hasattr(sim, 'total_original_data_ground_computed'): sim.total_original_data_ground_computed = 0.0
    
    adapter = SimulationAdapter(sim, path_gen)
    
    
    agent = AgentCoreNoRAG(api_key=API_KEY, adapter=adapter)
    
    
    if not os.path.exists("./output"): os.makedirs("./output")
    
    # [核心修改] 输出文件加后缀，防止覆盖
    metrics_file = "./output/simulation_metrics_NO_RAG.csv"
    trace_file = "./output/decision_trace_NO_RAG.csv"
    
    with open(metrics_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Time", "Active_Tasks", "Success_Tasks", "Failed_Tasks", 
                         "Total_Sent_GB", "Packet_Loss_Rate", "Avg_Latency", "LLM_Mode",
                         "Algo_Time_s"])

    with open(trace_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Time", "TaskID", "Source", "Dest", "Decision_By", "Path", "Latency", "Compression"])

    print("=== 仿真开始 (NO RAG Comparison Mode) ===")
    last_feedback = "无历史记录"
    
    while sim.current_time < sim.total_time:
        
        if sim.current_time == 2400 and "S5" in sim.nodes:
            print("\n!!! [事件] S5 卫星发生故障 !!!")
            sim.nodes["S5"].status = "FAILED"

        t_now = ts.utc(2024, 1, 1, 0, 0, sim.current_time)
        for edge in sim.edges:
            if edge.edge_type == "inter_sat":
                u = node_map[edge.src].skyfield_obj
                v = node_map[edge.dst].skyfield_obj
                if u and v: edge.distance_km = (u - v).at(t_now).distance().km
            elif edge.edge_type == "sat_ground" or edge.edge_type == "ground_link":
                n1 = node_map[edge.src]
                n2 = node_map[edge.dst]
                edge.distance_km = (n1.skyfield_obj - n2.skyfield_obj).at(t_now).distance().km

        sim.step_physics_only()
        sim.current_time += sim.time_step
        
        if int(sim.current_time) % TD == 0 and sim.current_time > 0:
            print(f"\n[T={sim.current_time}] 周期调度中...")
            
            algo_start_time = time.time()
            
            ksp_alg.update_dynamic_graphs(sim.current_time, COMPRESSION_RATIO)
            path_gen.update_graphs(sim.current_time)
            
            batch = []
            for t in sim.tasks:
                if t.deadline > 0 and sim.current_time > t.deadline and not t.completed:
                    continue 
                if t.ready_to_send(sim.current_time):
                    batch.append(t)
            
            llm_mode = "N/A"
            success_cnt = 0
            fail_cnt = 0

            if batch:
                health = adapter.get_realtime_health_report()
                trend = adapter.analyze_traffic_trend(batch)
                
                # 调用 No-RAG Agent
                plan_map = agent.plan_batch(batch, health, trend, last_feedback)
                
                llm_mode = "GA" if plan_map else "DIRECT"
                
                for task in batch:
                    task.reset_for_new_planning()
                    decision = plan_map.get(task.task_id)
                    decision_source = "未知"
                    
                    if decision:
                        if decision.get('path'):
                            decision_source = "Agent(GA)"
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
                        else:
                            decision_source = "Agent(Direct)"
                            adapter.execute_strategy(task, "shortest", decision.get('avoid_nodes', []))
                    else:
                        decision_source = "Fallback(KSP)"
                        ksp_alg.find_path(task, sim.current_time)
                    
                    if task.path and task.planned_chunk_size > 0.001:
                        sim._schedule_task(task)
                        
                        with open(trace_file, "a", newline="", encoding="utf-8") as f:
                            writer = csv.writer(f)
                            path_str = "->".join(task.path)
                            writer.writerow([
                                sim.current_time, task.task_id, task.src, task.dst,
                                decision_source, path_str, 
                                f"{task.calculated_latency:.2f}", 
                                task.compression_type_this_chunk
                            ])

                        print(f"    [Task {task.task_id}] {decision_source} | 路径: {'->'.join(task.path)} | 压缩: {task.compression_type_this_chunk} | 延迟: {task.calculated_latency:.2f}s")

                        chunk = task.planned_chunk_size
                        task.remaining_data_size -= chunk
                        sim.total_sent += chunk
                        
                        if task.compression_type_this_chunk == "on_orbit":
                            sim.total_actual_traffic += chunk * task.compression_ratio
                            sim.total_original_data_on_orbit_compressed += chunk
                        else:
                            sim.total_actual_traffic += chunk
                            sim.total_original_data_ground_computed += chunk

                        task.data_arrivals_log.append((sim.current_time + task.calculated_latency, chunk, task.calculated_latency))
                        
                        if task.remaining_data_size <= 0.001 and not task.completed:
                            task.completed = True
                            sim.completed_tasks_count += 1
                            sim.total_original_data_of_completed_tasks += task.original_data_size
                        
                        success_cnt += 1
                    else:
                        sim.failed_planning_count += 1
                        fail_cnt += 1
                
                if fail_cnt > 0:
                    last_feedback = f"上轮失败 {fail_cnt} 个。需优化。"
                else:
                    last_feedback = "执行完美。"

            algo_end_time = time.time()
            algo_duration = algo_end_time - algo_start_time
            print(f"    决策耗时 (含API): {algo_duration:.4f} s")

            current_loss = fail_cnt / len(batch) if batch else 0
            with open(metrics_file, "a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow([
                    round(sim.current_time, 1),
                    len(batch) if batch else 0,
                    success_cnt if batch else 0,
                    fail_cnt if batch else 0,
                    round(sim.total_sent / 1e9, 3),
                    round(current_loss, 4),
                    0, 
                    llm_mode,
                    round(algo_duration, 4)
                ])

    print("\n=== 仿真结束 ===")
    if hasattr(sim, 'print_statistics'): sim.print_statistics()

if __name__ == "__main__":
    try:
        main()
    finally:
        global_executor.stop()