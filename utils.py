# utils.py
import json
import pandas as pd
import numpy as np
import math
import networkx as nx
from collections import deque, defaultdict
import os
import sys
import random
import bisect
from topology_generation import *
"""==========我写的========"""
def calculate_distance(x1, y1, x2, y2):
    """计算两个节点间的欧几里得距离"""
    # 检查输入是否有效
    coords = [x1, y1, x2, y2]
    if any(v is None or not isinstance(v, (int, float, np.number)) for v in coords):
        # print(f"警告: 计算距离时遇到无效坐标类型: ({x1},{y1}) -> ({x2},{y2})")
        return float('inf')  # 如果坐标无效，返回无穷大距离
    try:
        # 转换为浮点数以防万一
        dist = math.sqrt((float(x1) - float(x2)) ** 2 + (float(y1) - float(y2)) ** 2)
        return dist
    except (TypeError, ValueError):
        # 如果转换失败
        print(f"警告: 计算距离时转换坐标失败: ({x1},{y1}) -> ({x2},{y2})")
        return float('inf')


# utils.py

def recharge_satellite(node):
    """
    简单的线性充电逻辑。
    在实际 Skyfield 版本中，可以加入"是否在日照区"的判断。
    这里简化为：只要没满就充。
    """
    if node.node_type == "satellite":
        # 假设充电速率：每秒充 0.% 的容量 (约600分钟充满)
        # 您可以根据需要调整这个速率
        charge_rate = node.energy_capacity * 0.00001 
        
        if node.energy < node.energy_capacity:
            node.energy = min(node.energy + charge_rate, node.energy_capacity)

def packet_loss_rate(total_sent, total_received):
    """计算丢包率"""
    if total_sent == 0: return 0.0
    return 1.0 - (total_received / total_sent)

def calculate_jains_fairness(throughputs):
    """
    计算 Jain's Fairness Index (JFI)
    JFI = (Sum x_i)^2 / (n * Sum x_i^2)
    """
    n = len(throughputs)
    if n == 0: return 1.0
    
    sum_x = sum(throughputs)
    sum_x_sq = sum([x**2 for x in throughputs])
    
    if sum_x_sq == 0: return 1.0
    
    return (sum_x ** 2) / (n * sum_x_sq)

# --- (NEW) 新增函数 ---
def calculate_jains_fairness(throughputs):
    """
    计算 Jain's Fairness Index (JFI).
    throughputs: 一个包含每个流/任务吞吐量的列表 (e.g., [100, 200, 0, 150])
                 一个包含 0 吞吐量的任务会严重降低公平性指数 (这是符合预期的)。
    """
    num_flows = len(throughputs)
    if num_flows == 0:
        return 1.0  # (没有流, 认为是公平的)

    sum_of_throughputs = sum(throughputs)
    sum_of_squares = sum(x**2 for x in throughputs)

    if sum_of_squares == 0:
        # 这种情况只在所有吞吐量都为 0 时发生
        return 1.0  # (所有人都得到了 0, 完美 "公平")

    # JFI 公式: (sum(x_i))^2 / (n * sum(x_i^2))
    jfi = (sum_of_throughputs ** 2) / (num_flows * sum_of_squares)
    return jfi
# --- (NEW) 函数结束 ---