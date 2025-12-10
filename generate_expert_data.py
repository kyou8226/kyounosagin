# generate_expert_data.py
import optuna
import json
import random
import os
import numpy as np
from copy import deepcopy

# 导入现有核心模块
from simulator import Simulator
from task import Task 
from topology_generation import generate_topology_with_skyfield
from algorithm import K_ShortestPaths_SmartCompute_Algorithm
from RL.path_generator import PathCandidateGenerator
from LLM.adapter import SimulationAdapter
from LLM.ga_optimizer import GeneticBatchOptimizer

# --- 配置 ---
OUTPUT_FILE = "expert_knowledge_base.jsonl"
NUM_SCENARIOS = 50       # 生成多少个场景
TRIALS_PER_SCENARIO = 30 # 每个场景尝试多少次寻优 (Optuna 迭代次数)
TD_SNAPSHOT = 600.0      # 针对 T=600 这个典型时刻进行快照测试

# 1. 预加载拓扑 (只加载一次，节省 Skyfield 计算时间)
print(">>> 正在初始化全网拓扑 (Skyfield)...")
nodes_base, edges_base, ts = generate_topology_with_skyfield()

# 建立基础对象
network_base = {'nodes': {n.node_id: n for n in nodes_base}, 'edges': edges_base}
# 预计算 T=600 时刻的图权重，供所有场景复用
ksp_base = K_ShortestPaths_SmartCompute_Algorithm(network_base, 60.0)
ksp_base.update_dynamic_graphs(TD_SNAPSHOT, 0.01)

path_gen_base = PathCandidateGenerator(network_base, 60.0, k_paths=15)
path_gen_base.update_graphs(TD_SNAPSHOT)


# -------------------------------------------------------------
# 核心函数：评估一组参数的表现 (Loss Function)
# -------------------------------------------------------------
def evaluate_params(tasks, weights, avoid_nodes, adapter, sim):
    """
    给定一组参数，跑一次 GA，返回 Loss (越小越好)
    """
    # 1. 准备 GA 候选路径
    candidates_map = {}
    
    for t in tasks:
        t.reset_for_new_planning()
        raw_paths = adapter.path_gen.generate_candidates(t.src, t.dst, avoid_nodes=avoid_nodes)
        path_infos = []
        
        for p in raw_paths:
            # 计算物理指标
            (f_split, lat, chunk, _, sim_comm_slots, _) = sim.algorithm._calculate_path_schedule(
                p, t, TD_SNAPSHOT
            )
            if chunk > 0.001:
                comm_cost = sum([end-start for start, end in sim_comm_slots.values()])
                
                # 估算能耗 (引入 SoC 惩罚)
                eng_cost = 0.0
                comp_node = list(f_split.keys())[0] if f_split else "None"
                for nid in p:
                    node = sim.nodes[nid]
                    if node.node_type == 'satellite':
                        soc = max(node.energy / node.energy_capacity, 0.001)
                        base = 10.0
                        if nid == comp_node: base += 50.0
                        eng_cost += base / (soc ** 2)

                path_infos.append({
                    'path': p, 'latency': lat,
                    'energy_cost': eng_cost, 'comm_cost': comm_cost,
                    'compute_node': comp_node
                })
        
        if path_infos:
            candidates_map[t.task_id] = path_infos

    if not candidates_map:
        return 1e9 # 极差

    # 2. 运行 GA
    ga = GeneticBatchOptimizer(generations=10, population_size=20)
    best_plan = ga.optimize(list(candidates_map.keys()), candidates_map, weights)
    
    # 3. 计算最终得分 (Ground Truth Loss)
    fail_count = 0
    total_latency = 0
    
    # 这里的 Loss 必须反映真实的业务目标：不丢包 > 低时延 > 低能耗
    for t in tasks:
        decision = best_plan.get(t.task_id)
        if decision:
            # 简单验证：如果 GA 选出了路径，就算成功
            total_latency += decision['latency']
        else:
            fail_count += 1
            
    fail_count += (len(tasks) - len(best_plan))

    # Loss 公式：失败极其昂贵，其次是时延
    loss = (fail_count * 100000) + total_latency
    return loss

# -------------------------------------------------------------
# 场景生成与寻优逻辑
# -------------------------------------------------------------
def generate_one_scenario(scenario_id):
    # --- A. 构造随机场景 (重置状态) ---
    for n in network_base['nodes'].values():
        if n.node_type == 'satellite':
            n.status = 'Nominal'
            n.energy = n.energy_capacity * 0.8 
    
    # 1. 随机故障 (30% 概率)
    failed_nodes = []
    if random.random() < 0.3:
        fid = f"S{random.randint(1, 36)}"
        network_base['nodes'][fid].status = 'FAILED'
        failed_nodes.append(fid)
        
    # 2. 随机低电量 (30% 概率)
    if random.random() < 0.3:
        count = random.randint(1, 3)
        for _ in range(count):
            bid = f"S{random.randint(1, 36)}"
            network_base['nodes'][bid].energy = 5000 # 5%

    # 3. 随机流量 (拥堵模拟)
    is_surge = random.random() < 0.4
    task_count = random.randint(20, 30) if is_surge else random.randint(5, 10)
    
    mock_tasks = []
    for i in range(task_count):
        # 让源节点集中，制造拥堵
        src_orbit = random.randint(1, 3)
        src_id = (src_orbit - 1) * 12 + random.randint(1, 6) # 集中在半个轨道
        t = Task(i, f"S{src_id}", f"G{random.randint(1, 3)}", 0, 1.0, 0, 0)
        t.remaining_data_size = random.uniform(1e9, 3e9)
        t.priority = 3 if random.random() < 0.2 else 1
        t.compute_workload = 20
        t.compression_ratio = 0.01
        # Mock 方法
        t.reset_for_new_planning = lambda: None
        mock_tasks.append(t)

    # --- B. 准备环境 ---
    # 实例化临时 Adapter
    sim_mock = Simulator(network_base, [], ksp_base, 60.0, 1.0, 5400.0)
    adapter = SimulationAdapter(sim_mock, path_gen_base)
    
    # 获取场景描述 (作为 RAG Key)
    health_report = adapter.get_realtime_health_report()
    trend_report = f"[趋势预警] 流量激增: {task_count} (均值8)" if is_surge else "流量平稳"
    scenario_key = f"{health_report} | {trend_report} | 任务数:{task_count}"
    
    print(f"\n--- 场景 {scenario_id}: {scenario_key[:60]}... ---")

    # --- C. Optuna 寻找最优参数 ---
    def objective(trial):
        w_conf = trial.suggest_float("conflict", 1.0, 100.0)
        w_lat = trial.suggest_float("latency", 1.0, 50.0)
        w_eng = trial.suggest_float("energy", 0.1, 100.0)
        
        # 假设故障必须避让
        avoid = failed_nodes.copy()
        weights = {'conflict': w_conf, 'latency': w_lat, 'energy': w_eng}
        
        return evaluate_params(mock_tasks, weights, avoid, adapter, sim_mock)

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=TRIALS_PER_SCENARIO)
    
    best_p = study.best_params
    
    # --- D. 映射回语义标签 ---
    def map_val(val, tiers):
        for tag, th in tiers.items():
            if val <= th: return tag
        return list(tiers.keys())[-1]

    # 必须与 agent_core.py 的映射一致
    final_data = {
        "scenario_description": scenario_key,
        "optimal_solution": {
            "mode": "GA_OPTIMIZATION",
            "ga_params": {
                "conflict_priority": map_val(best_p['conflict'], {"LOW": 5, "MEDIUM": 20, "HIGH": 80, "EXTREME": 999}),
                "latency_priority": map_val(best_p['latency'], {"LOW": 2, "MEDIUM": 10, "HIGH": 999}),
                "energy_protection_level": map_val(best_p['energy'], {"NONE": 1, "CONSERVATIVE": 20, "STRICT": 999})
            },
            "avoid_nodes": failed_nodes
        }
    }
    
    # 写入文件
    with open(OUTPUT_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(final_data, ensure_ascii=False) + "\n")
    
    # 恢复状态
    if failed_nodes: sim_mock.nodes[failed_nodes[0]].status = 'Nominal'

if __name__ == "__main__":
    if os.path.exists(OUTPUT_FILE): os.remove(OUTPUT_FILE)
    print(f"开始生成 {NUM_SCENARIOS} 条专家经验...")
    for i in range(NUM_SCENARIOS):
        generate_one_scenario(i+1)
    print(f"\n 完成,数据已存入 {OUTPUT_FILE}")