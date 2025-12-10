import pandas as pd
import numpy as np


def calculate_orbital_windows(sat1_coords, sat2_coords, time_step_s, connection_radius):
    """
    根据坐标时间序列计算相对速度和通信窗口。

    参数:
        sat1_coords (np.ndarray): 卫星1的 (N, 3) 数组 (x, y, z) 坐标。
        sat2_coords (np.ndarray): 卫星2的 (N, 3) 数组 (x, y, z) 坐标。
        time_step_s (float): 每个时间步的持续时间（秒）。
        connection_radius (float): 最大通信半径（与坐标单位相同）。

    返回:
        (list, pd.DataFrame): 一个元组，包含：
            1. (start_time, end_time) 窗口的列表。
            2. 包含 [time, distance, relative_velocity] 列的 DataFrame。
    """

    # 1. 确保是 numpy 数组
    sat1_coords = np.array(sat1_coords)
    sat2_coords = np.array(sat2_coords)

    num_steps = len(sat1_coords)
    if len(sat2_coords) != num_steps:
        raise ValueError("卫星坐标列表必须具有相同的长度。")

    # 2. 计算每个时间步的距离 (3D 欧几里得距离)
    # np.linalg.norm 执行 sqrt( (x1-x2)^2 + (y1-y2)^2 + (z1-z2)^2 )
    distances = np.linalg.norm(sat1_coords - sat2_coords, axis=1)

    # 3. 计算速度
    # 使用 np.diff 获取位置变化 (delta_x, delta_y, delta_z)
    # 然后除以 time_step 得到速度 (dx/dt)
    # 注意: 速度数组会比位置数组短一个元素
    vel1 = np.diff(sat1_coords, axis=0) / time_step_s
    vel2 = np.diff(sat2_coords, axis=0) / time_step_s

    # 4. 计算相对速度
    relative_velocity = vel1 - vel2
    relative_velocity_magnitude = np.linalg.norm(relative_velocity, axis=1)

    # 5. 创建 DataFrame 以保存结果
    times = np.arange(num_steps) * time_step_s
    df = pd.DataFrame({
        'time_s': times,
        'distance': distances
    })

    # 添加相对速度，并用 NaN 填充最后一个值以匹配长度
    df['relative_velocity'] = np.append(relative_velocity_magnitude, np.nan)

    # 6. 计算通信窗口
    # 查找所有距离在范围内的T时间步
    in_range = df['distance'] <= connection_radius
    windows = []
    start_time = None

    for i, in_range_now in enumerate(in_range):
        current_time = df['time_s'][i]
        if in_range_now and start_time is None:
            # 新窗口的开始
            start_time = current_time
        elif not in_range_now and start_time is not None:
            # 当前窗口的结束
            # 窗口在此“超出范围”步骤的*开始*时结束
            end_time = current_time
            windows.append((start_time, end_time))
            start_time = None

    # 检查模拟结束时是否仍在窗口内
    if start_time is not None:
        # 如果最后一步仍在范围内，窗口在模拟*结束*时结束
        windows.append((start_time, df['time_s'].iloc[-1] + time_step_s))

    return windows, df


# --- 演示数据 (请用您自己的数据替换) ---
# (单位: km 和 km/s)
T = 3600  # 1 小时的模拟
time_step_s = 1.0
times = np.arange(0, T, time_step_s)

# 卫星1: 较低轨道 (r=7000km) 在 X-Y 平面
r1 = 7000
omega1 = 2 * np.pi / 5400  # 90 分钟周期
sat1_coords = np.array([
    r1 * np.cos(omega1 * times),
    r1 * np.sin(omega1 * times),
    np.zeros_like(times)
]).T  # 转置为 (N, 3)

# 卫星2: 较高轨道 (r=8000km), 在不同平面 (有Z轴偏移)
r2 = 8000
omega2 = 2 * np.pi / 7200  # 120 分钟周期
sat2_coords = np.array([
    r2 * np.cos(omega2 * times),
    r2 * np.sin(omega2 * times),
    np.ones_like(times) * 1000  # 1000km Z轴偏移
]).T

# 设置连接半径
connection_radius = 1500  # 1500 km
# --- 演示数据结束 ---


# --- 运行计算 ---
print("--- 正在计算... ---")
windows, results_df = calculate_orbital_windows(
    sat1_coords,
    sat2_coords,
    time_step_s,
    connection_radius
)

print("\n--- 计算得到的通信窗口 (start_s, end_s) ---")
print(f"连接半径: {connection_radius} km")
if windows:
    for w in windows:
        print(f"({w[0]:.1f}, {w[1]:.1f})")
else:
    print("在给定的连接半径内未找到通信窗口。")

print("\n--- 结果数据 (DataFrame Head) ---")
print(results_df.head())

# (可选) 保存结果到 CSV 文件
# results_df.to_csv("orbital_calculations.csv", index=False)
# print("\n已将详细结果保存到 orbital_calculations.csv")