# RL/train_main.py
import torch
import json
import sys
import os

# --- 1. 将主目录添加到 sys.path ---
# (这允许我们导入主目录下的 'task', 'topology_generation' 等)
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# --- 2. 导入我们的 RL 组件和仿真组件 ---
from task import load_tasks_from_csv, Task
from RL.env import SatelliteEnv
from RL.trainer import PPOTrainer

def load_config(config_path: str) -> dict:
    """加载 JSON 配置文件"""
    try:
        with open(config_path, 'r') as f:
            config = json.load(f)
        print(f"成功从 {config_path} 加载配置。")
        return config
    except FileNotFoundError:
        print(f"警告: {config_path} 未找到。使用默认 RL 配置。")
        return {
            # (如果 config.json 不在 RL 目录下)
            "T_period_s": 8000.0,
            "T_period_d": 60.0
        }

def main():
    """
    V2 架构的主训练入口点
    """
    
    # --- 1. 加载仿真配置 ---
    # (确保路径指向您 data/config.json 的正确位置)
    SIM_CONFIG = load_config(os.path.join(PROJECT_ROOT, "data", "config.json"))

    # --- 2. 定义 RL 训练配置 ---
    # (这些是 PPO 和模型的超参数)
    RL_CONFIG = {
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "k_paths": 10,
        "learning_rate": 1e-4,
        "gnn_hidden_dim": 128,      # (GNNEncoder, PathEncoder)
        "mlp_hidden_dim": 64,       # (PolicyNet, ValueNet)
        "cross_attn_heads": 4,      # (PolicyNet, ValueNet)
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "ppo_epochs": 4,
        "ppo_clip_epsilon": 0.2,
        "ppo_batch_size": 32        # (PPO 更新时的批次大小)
    }
    
    # (合并配置)
    config = {
        "Td": SIM_CONFIG["T_period_d"],
        "total_time": SIM_CONFIG["T_period_s"],
        **RL_CONFIG
    }

    # --- 3. 加载所有任务 (与 main.py 相同) ---
    all_tasks = []
    task_files = [
        "./data/task1.csv", "./data/task2.csv", "./data/task4.csv",
        "./data/task5.csv", "./data/task6.csv", "./data/task8.csv",
        "./data/task9.csv", "./data/task10.csv", "./data/task12.csv"
    ]
    print(f"开始加载 {len(task_files)} 个任务文件...")

    for filename in task_files:
        tasks_from_file = load_tasks_from_csv(
            filename=os.path.join(PROJECT_ROOT, filename),
            Td=config["Td"],
            compute_workload=20.0, # (来自 main.py)
            compression_ratio=0.01 # (来自 main.py)
        )
        if tasks_from_file:
            all_tasks.extend(tasks_from_file)

    if not all_tasks:
        print("错误: 未能加载任何任务，训练中止。")
        return

    print(f"--- 所有任务加载完毕。总任务数: {len(all_tasks)} ---")

    # --- 4. 实例化环境 (Env) ---
    print("正在创建 SatelliteEnv (V2)...")
    env = SatelliteEnv(
        all_tasks=all_tasks,
        config=config,
        k_paths=config["k_paths"]
    )
    
    # --- 5. 实例化训练器 (Trainer) ---
    print("正在创建 PPOTrainer (V2)...")
    trainer = PPOTrainer(
        env=env,
        config=config
    )

    # --- 6. 开始训练 ---
    print("=== 开始 PPO 训练 (V2 架构) ===")
    trainer.train(num_episodes=500) # (例如: 训练 500 个完整的仿真周期)

if __name__ == "__main__":
    main()