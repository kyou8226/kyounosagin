# # LLM/task_generation.py
import csv
import random
import os
import numpy as np

DATA_DIR = "./data"
if not os.path.exists(DATA_DIR): os.makedirs(DATA_DIR)

# 假设卫星算力为 100 GFLOPS
# Workload 单位: GFLOPs / GB

TASK_PROFILES = {
    "L0": {
        "desc": "L0级原始数据",
        "size_min": 30e9, "size_max": 32e9,  # 20GB - 40GB 
        "workload": 5.0,                     # 极低算力 (仅存储转发)
        "ratio": 0.5,                        # 无压缩
        "prio": 1
    },
    "L2": {
        "desc": "L2级标准产品",
        "size_min": 20e9, "size_max": 25e9,  # 20GB - 25GB
        "workload": 30.0,                   # [算力独占] 20GB * 300 = 6000 GFLOPs (占满100GFLOPS卫星 60秒)
        "ratio": 0.05,                        # 压缩率 0.1
        "prio": 2
    },
    "L4": {
        "desc": "L4级加急情报",
        "size_min": 2e9, "size_max": 3e9,  # 10GB - 20GB
        "workload": 50.0,                   # [高算力密度] 10GB * 500 = 5000 GFLOPs (占满50秒)
        "ratio": 0.01,                       # 极高压缩 (情报结果)
        "prio": 3                            # VIP
    }
}

def get_satellite_id(orbit, index):
    sat_num = (orbit - 1) * 12 + index
    return f"S{sat_num}"

def generate_task(tid, src, dst, start_time, level):
    """
    根据配置生成单个任务
    """
    # 从配置中读取参数
    profile = TASK_PROFILES.get(level, TASK_PROFILES["L0"])
    
    t = {
        "task_id": tid,
        "src": src,
        "dst": dst,
        "start_time": start_time,
        # 截止时间设宽松点，因为大文件传输慢
        "deadline": min(start_time + 1800, 5400.0), 
        
        # 核心参数
        "data_size": random.uniform(profile["size_min"], profile["size_max"]),
        "priority": profile["prio"],
        "compute_workload": profile["workload"],
        "compression_ratio": profile["ratio"],
        "description": profile["desc"]
    }
    return t

def generate_large_scale_scenario(filename, mode="MIXED"):
    """
    生成大规模测试集 (5400秒)
    """
    tasks = []
    current_id = 1
    
    print(f"正在生成场景: {filename} (模式: {mode})...")
    
    # 1. 背景流量 (Background Traffic)
    # 持续不断的低密度任务，模拟日常运营
    t = 0
    while t < 5000:
        # 平均每 20-40 秒一个背景任务
        interval = random.expovariate(1.0 / 10.0) 
        t += interval
        if t > 5000: break
        
        src = get_satellite_id(random.randint(1,3), random.randint(1,12))
        dst = f"G{random.randint(1,9)}"
        # 背景流量主要是 L0 和 L2
        level = random.choice(["L4", "L2"])
        tasks.append(generate_task(current_id, src, dst, t, level))
        current_id += 1

    # 2. 突发脉冲 (Burst Traffic)s
    # 既然单个任务变成了几十GB的大象流，任务数量不能像之前(500个)那么多，
    # 否则瞬间数据量达到 PB 级，仿真器会跑不动。
    # 这里调整为更合理的"大象流"突发数量 (例如 30-50 个并发)
    burst_times = [20, 1200, 2400, 3600]
    
    for burst_t in burst_times:
        # 每次爆发生成 30-50 个任务 (每个20GB+，瞬时压力已经极大)
        num_burst = random.randint(600, 800)
        print(f"  - [突发] T={burst_t}s, 任务数={num_burst} (预计流量: {num_burst*20/1024:.1f} TB)")
        
        # 受害者地面站 (用于制造拥堵)
        victim_gnd = ["G2", "G6",  "G8", "G9"]
        
        for _ in range(num_burst):
            # 集中在 60s 内爆发
            start_t = burst_t + random.uniform(0, 180) 
            
            if mode == "CONGESTION":
                # 拥堵模式: 全发往 ，主要是 L0 大文件
                src = get_satellite_id(random.randint(1,3), random.randint(1,12))
                dst = random.choice(victim_gnd)
                level = "L0"
                
            elif mode == "VIP_RUSH":
                # VIP模式: 全是 L4 情报任务，抢算力
                src = get_satellite_id(random.randint(1,3), random.randint(1,12))
                dst = f"G{random.randint(1,9)}"
                level = "L4"
                
            else: # MIXED
                src = get_satellite_id(random.randint(1,3), random.randint(1,12))
                dst = f"G{random.randint(1,9)}"
                # 混合比例: 20% L4, 30% L2, 50% L0
                rand = random.random()
                if rand < 0.2: level = "L4"
                elif rand < 0.5: level = "L2"
                else: level = "L0"
                
            tasks.append(generate_task(current_id, src, dst, start_t, level))
            current_id += 1

    # 按时间排序
    tasks.sort(key=lambda x: x['start_time'])
    
    # 重新连续编号 ID
    for i, t in enumerate(tasks):
        t['task_id'] = i + 1

    # 写入 CSV
    fieldnames = ["task_id", "src", "dst", "data_size", "priority", "start_time", "deadline", "description", "compute_workload", "compression_ratio"]
    path = os.path.join(DATA_DIR, filename)
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(tasks)
    print(f"文件已保存: {path}\n")

if __name__ == "__main__":
    # 生成三种典型场景
    generate_large_scale_scenario("large_mixed.csv", "MIXED")
    # generate_large_scale_scenario("large_congestion.csv", "CONGESTION")
    # generate_large_scale_scenario("large_vip.csv", "VIP_RUSH")


# LLM/task_generation.py
# import csv
# import random
# import os

# OUTPUT_DIR = "./data"
# if not os.path.exists(OUTPUT_DIR): os.makedirs(OUTPUT_DIR)

# SAT_IDS = [f"S{i}" for i in range(1, 37)]
# GND_IDS = [f"G{i}" for i in range(1, 10)]

# # S1-S12 是低带宽区域
# CONGESTED_GROUP = [f"S{i}" for i in range(1, 13)] 
# NORMAL_GROUP = [f"S{i}" for i in range(13, 37)]

# def generate_tasks(filename, num_tasks=300, mode="MIXED"):
#     print(f"生成任务: {filename} (Mode={mode}, Count={num_tasks})...")
#     tasks = []

#     for i in range(num_tasks):
#         task_id = i + 1
        
#         # 1. 源宿选择：制造穿越拥塞区的需求
#         if random.random() < 0.6:
#             # 60% 的任务不得不跟拥塞节点打交道
#             src = random.choice(CONGESTED_GROUP)
#             dst = random.choice(NORMAL_GROUP + GND_IDS)
#         else:
#             src = random.choice(SAT_IDS)
#             dst = random.choice(GND_IDS)

#         # 2. 流量混合 (包含优先级设置)
#         if random.random() < 0.2:
#             data_size = 50e9 # 50GB 大象流
#             prio = 5         # [关键] VIP 优先级
#             desc = "VIP_Big"
#         else:
#             data_size = 2e9  # 2GB 老鼠流
#             prio = 1         # 普通优先级
#             desc = "Normal"
            
#         start_time = random.uniform(0, 60.0)
#         deadline = start_time + 600.0 # 10分钟

#         tasks.append({
#             "task_id": task_id,
#             "src": src,
#             "dst": dst,
#             "data_size": data_size,
#             "priority": prio, # [关键] 写入 CSV
#             "start_time": f"{start_time:.2f}",
#             "deadline": f"{deadline:.2f}",
#             "description": desc,
#             "compute_workload": 20.0,
#             "compression_ratio": 0.01
#         })

#     filepath = os.path.join(OUTPUT_DIR, filename)
#     with open(filepath, 'w', newline='', encoding='utf-8') as f:
#         writer = csv.DictWriter(f, fieldnames=tasks[0].keys())
#         writer.writeheader()
#         writer.writerows(tasks)
#     print(f"任务集已保存至: {filepath}")

# if __name__ == "__main__":
#     generate_tasks("large_mixed.csv", num_tasks=500)