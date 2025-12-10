# # LLM/topology_generation.py
import json
import os
import math
import pickle
import hashlib
from typing import List, Tuple
from skyfield.api import load, EarthSatellite, wgs84
from skyfield.searchlib import find_discrete

# --- 0. 配置加载 ---
try:
    config_path = "./data/config.json"
    if os.path.exists(config_path):
        T_config = json.load(open(config_path))
        T = T_config.get("T_period_s", 5400.0)
        Td = T_config.get("T_period_d", 60.0)
    else:
        T = 5400.0
        Td = 60.0
except Exception:
    T = 5400.0
    Td = 60.0

# ------------------------------------------------------------------------
# [配置区] 核心网络参数
# ------------------------------------------------------------------------
# [调整提示] 如果 Loss 一直为 0，请继续减小这里的带宽
TOPO_CONFIG = {
    "T": T,
    # 带宽配置 (单位: bps)
    "ISL_INTRA_DIST": 5000, "ISL_INTRA_BW": 60e9,  # 500 Mbps
    "ISL_INTER_DIST": 4500, "ISL_INTER_BW": 20e9,  # 200 Mbps
    "SGL_DIST": 3000,       "SGL_BW": 3e9,        # 100 Mbps (下行瓶颈)
    "GGL_BW": 100e9,
    "SATS_CONFIG": "Walker_36_3_1_86.4deg"
}

CACHE_DIR = "./data/cache"
if not os.path.exists(CACHE_DIR): os.makedirs(CACHE_DIR)

# --- 1. 核心算法: 生成完美的 Walker 星座 TLE ---
def generate_perfect_walker_tles():
    tles = []
    TOTAL_SATS = 36
    PLANES = 3
    SATS_PER_PLANE = 12
    ALTITUDE_KM = 780.0
    INCLINATION = 86.4
    ECCENTRICITY = 0.0001
    MU = 398600.4418
    R_EARTH = 6378.137
    
    semimajor_axis = R_EARTH + ALTITUDE_KM
    mean_motion_rad_s = math.sqrt(MU / pow(semimajor_axis, 3))
    mean_motion_rev_day = mean_motion_rad_s * (86400.0 / (2 * math.pi))
    
    sat_global_idx = 1
    for p in range(PLANES):
        raan = p * (360.0 / PLANES)
        plane_phase_offset = p * (360.0 / TOTAL_SATS)
        for s in range(SATS_PER_PLANE):
            mean_anomaly = (s * (360.0 / SATS_PER_PLANE) + plane_phase_offset) % 360.0
            line1 = f"1 {sat_global_idx:05d}U 24001A   24001.00000000  .00000000  00000-0  00000-0 0  9991"
            line2 = (f"2 {sat_global_idx:05d} {INCLINATION:8.4f} {raan:8.4f} "
                     f"{int(ECCENTRICITY*1e7):07d} 000.0000 {mean_anomaly:8.4f} "
                     f"{mean_motion_rev_day:11.8f} 00001")
            tles.append((f"S{sat_global_idx}", line1, line2))
            sat_global_idx += 1
    return tles

# --- 辅助函数：区间合并与空隙查找 ---
def _merge_intervals_and_find_gap(busy_slots, arrival_time, duration):
    if duration <= 0: return (arrival_time, arrival_time)
    
    busy_slots.sort(key=lambda x: x[0])
    
    merged = []
    if busy_slots:
        curr_start, curr_end = busy_slots[0]
        for i in range(1, len(busy_slots)):
            next_start, next_end = busy_slots[i]
            if next_start < curr_end: 
                curr_end = max(curr_end, next_end)
            else:
                merged.append((curr_start, curr_end))
                curr_start, curr_end = next_start, next_end
        merged.append((curr_start, curr_end))
    
    if not merged:
        return (arrival_time, arrival_time + duration)
        
    if merged[0][0] - arrival_time >= duration:
        return (arrival_time, arrival_time + duration)
        
    search_start = max(arrival_time, merged[0][1])
    
    for i in range(len(merged) - 1):
        gap_start = merged[i][1]
        gap_end = merged[i+1][0]
        eff_start = max(search_start, gap_start)
        
        if gap_end - eff_start >= duration:
            return (eff_start, eff_start + duration)
            
    last_end = merged[-1][1]
    if last_end != float('inf'):
        start = max(arrival_time, last_end)
        return (start, start + duration)
        
    return (float('inf'), float('inf'))

# --- 2. 基础类定义 ---
class Node:
    def __init__(self, node_id, node_type, orbit=None, compute_power=0, energy_capacity=100, 
                 compute_power_draw_watts=0, comm_power_watts=0, 
                 tle_data=None, pos_data=None):
        self.node_id = node_id
        self.node_type = node_type
        self.orbit = orbit
        self.compute_power = compute_power
        self.energy_capacity = energy_capacity
        self.energy = energy_capacity * 0.8
        self.compute_power_draw_watts = compute_power_draw_watts
        self.comm_power_watts = comm_power_watts
        
        self.compute_queue = []
        self.comm_queue = []
        
        self.skyfield_obj = None 
        self.tle_data = tle_data 
        self.pos_data = pos_data 

    def find_compute_gap(self, arrival_time, duration):
        slots = list(self.compute_queue)
        return _merge_intervals_and_find_gap(slots, arrival_time, duration)

    def find_comm_gap(self, arrival_time, duration):
        slots = list(self.comm_queue)
        return _merge_intervals_and_find_gap(slots, arrival_time, duration)

    def add_compute_task(self, start, end):
        if end > start: self.compute_queue.append((start, end))
        
    def add_comm_task(self, start, end):
        if end > start: self.comm_queue.append((start, end))
        
    def deduct_energy(self, joules):
        self.energy = max(0, self.energy - joules)

class Edge:
    def __init__(self, src, dst, edge_type, windows: List[Tuple[float, float, float]], distance_km=0):
        self.src = src
        self.dst = dst
        self.edge_type = edge_type
        self.windows = windows 
        self.queue = [] 
        self.distance_km = distance_km 

    def available_window(self, current_time):
        for (s, e, bw) in self.windows:
            if s <= current_time <= e: return bw, (e - current_time)
        return None, None

    def find_comm_gap(self, arrival_time, duration):
        if duration <= 0: return (arrival_time, arrival_time)
        
        busy_slots = list(self.queue)
        sorted_windows = sorted(self.windows, key=lambda x: x[0])
        
        if not sorted_windows: 
            return (float('inf'), float('inf')) 
            
        if sorted_windows[0][0] > 0:
            busy_slots.append((0, sorted_windows[0][0]))
            
        for i in range(len(sorted_windows) - 1):
            w_end = sorted_windows[i][1]
            w_start = sorted_windows[i+1][0]
            if w_start > w_end:
                busy_slots.append((w_end, w_start))
                
        busy_slots.append((sorted_windows[-1][1], float('inf')))
        return _merge_intervals_and_find_gap(busy_slots, arrival_time, duration)

    def add_comm_task(self, start, end):
        if end > start: self.queue.append((start, end))

# --- 缓存工具函数 (已修改：强制重算) ---
def get_cache_filename():
    config_str = json.dumps(TOPO_CONFIG, sort_keys=True)
    hash_obj = hashlib.md5(config_str.encode())
    return os.path.join(CACHE_DIR, f"topo_cache_{hash_obj.hexdigest()}.pkl")

def save_cache(nodes, edges):
    cache_path = get_cache_filename()
    # 强制清理旧缓存，防止堆积
    for f in os.listdir(CACHE_DIR):
        if f.endswith(".pkl"):
            try: os.remove(os.path.join(CACHE_DIR, f))
            except: pass
            
    print(f"[Topology] 正在保存新拓扑缓存至: {cache_path} ...")
    try:
        with open(cache_path, 'wb') as f:
            pickle.dump((nodes, edges), f)
        print("[Topology] 保存成功。")
    except Exception as e:
        print(f"[Topology] 保存失败: {e}")

# --- 3. 主生成流程 ---
def generate_topology_with_skyfield(use_cache=False): # [修改] 默认为 False，强制重算
    
    
    print("[Topology] 正在使用 Skyfield 计算全新的网络拓扑 (这可能需要几分钟)...")
    print(f"[Topology] 当前带宽配置: ISL={TOPO_CONFIG['ISL_INTRA_BW']/1e9}G, SGL={TOPO_CONFIG['SGL_BW']/1e9}G")

    ts = load.timescale()
    t_start = ts.utc(2024, 1, 1, 0, 0, 0)
    t_end = ts.utc(2024, 1, 1, 0, 0, T)

    nodes = []
    sats_obj = []
    
    SAT_COMPUTE = 200e9 
    SAT_ENERGY = 800000.0 
    SAT_COMP_POWER = 200.0 
    SAT_COMM_POWER = 20.0 

    sats_data = generate_perfect_walker_tles()

    for idx, (real_name, l1, l2) in enumerate(sats_data):
        sat = EarthSatellite(l1, l2, real_name, ts)
        sats_obj.append(sat)
        sim_id = f"S{idx+1}"
        orbit_id = str((idx // 12) + 1) 
        node = Node(sim_id, "satellite", orbit_id, SAT_COMPUTE, SAT_ENERGY, 
                    compute_power_draw_watts=SAT_COMP_POWER, comm_power_watts=SAT_COMM_POWER,
                    tle_data=(real_name, l1, l2))
        node.skyfield_obj = sat
        node.real_name = real_name 
        nodes.append(node)

    stations_locs = [
        (78.22, 15.65), (64.84, -147.72), (39.04, -77.48), (51.50, -0.12), (35.68, 139.76),
        (1.35, 103.82), (-33.86, 151.21), (-33.44, -70.66), (-33.92, 18.42)
    ]
    for i, (lat, lon) in enumerate(stations_locs):
        name = f"G{i+1}"
        stn = wgs84.latlon(lat, lon)
        node = Node(name, "ground", compute_power=200e9, pos_data=(lat, lon))
        node.skyfield_obj = stn
        nodes.append(node)

    edges = []
    
    def calculate_windows(obj1, obj2, link_type, max_dist, default_bw):
        windows = []
        def is_connected(t):
            dist = (obj1 - obj2).at(t).distance().km
            return dist < max_dist
        
        is_connected.step_days = 0.0005 
        #is_connected.step_days = 0.0001
        initial_state = is_connected(t_start) 
        start_sec = 0.0 if initial_state else None
        
        times, events = find_discrete(t_start, t_end, is_connected)
        for t, event in zip(times, events):
            sec = (t - t_start) * 86400.0
            if event == 1: start_sec = sec
            elif event == 0 and start_sec is not None:
                windows.append((start_sec, sec, default_bw))
                start_sec = None
        if start_sec is not None: windows.append((start_sec, T, default_bw))
        return windows

    print(f"正在生成 ISL 连接...")
    for i in range(len(sats_obj)):
        for j in range(i+1, len(sats_obj)):
            u_obj, v_obj = sats_obj[i], sats_obj[j]
            u_node, v_node = nodes[i], nodes[j]
            if u_node.orbit == v_node.orbit:
                limit, bw = TOPO_CONFIG['ISL_INTRA_DIST'], TOPO_CONFIG['ISL_INTRA_BW']
            else:
                limit, bw = TOPO_CONFIG['ISL_INTER_DIST'], TOPO_CONFIG['ISL_INTER_BW']
            wins = calculate_windows(u_obj, v_obj, "inter_sat", limit, bw)
            if wins:
                edges.append(Edge(u_node.node_id, v_node.node_id, "inter_sat", wins, distance_km=0))
                edges.append(Edge(v_node.node_id, u_node.node_id, "inter_sat", wins, distance_km=0))

    print(f"正在生成 SGL 连接...")
    sat_nodes = [n for n in nodes if n.node_type == 'satellite']
    gnd_nodes = [n for n in nodes if n.node_type == 'ground']
    for s in sat_nodes:
        for g in gnd_nodes:
            wins = calculate_windows(s.skyfield_obj, g.skyfield_obj, "sat_ground", TOPO_CONFIG['SGL_DIST'], TOPO_CONFIG['SGL_BW'])
            if wins:
                edges.append(Edge(s.node_id, g.node_id, "sat_ground", wins, distance_km=0))
                edges.append(Edge(g.node_id, s.node_id, "sat_ground", wins, distance_km=0))

    print("正在生成 GGL 连接...")
    for i in range(len(gnd_nodes)):
        for j in range(i + 1, len(gnd_nodes)):
            u, v = gnd_nodes[i], gnd_nodes[j]
            wins = [(0.0, T, TOPO_CONFIG['GGL_BW'])] 
            dist = (u.skyfield_obj - v.skyfield_obj).at(t_start).distance().km
            edges.append(Edge(u.node_id, v.node_id, "ground_link", wins, distance_km=dist))
            edges.append(Edge(v.node_id, u.node_id, "ground_link", wins, distance_km=dist))
    # for n in nodes:
    #     n.skyfield_obj = None
    # 计算完成后保存一份新的，以防下次手动开启 cache
    save_cache(nodes, edges)
    return nodes, edges, ts
# LLM/topology_generation.py
# import json
# import os
# import math
# import pickle
# import hashlib
# from typing import List, Tuple
# from skyfield.api import load, EarthSatellite, wgs84
# from skyfield.searchlib import find_discrete

# # --- 0. 配置加载 ---
# try:
#     config_path = "./data/config.json"
#     if os.path.exists(config_path):
#         T_config = json.load(open(config_path))
#         T = T_config.get("T_period_s", 3600.0)
#         Td = T_config.get("T_period_d", 60.0)
#     else:
#         T = 3600.0
#         Td = 60.0
# except Exception:
#     T = 3600.0
#     Td = 60.0

# # ------------------------------------------------------------------------
# # [配置区]
# # ------------------------------------------------------------------------
# TOPO_CONFIG = {
#     "T": T,
#     "ISL_INTRA_DIST": 5000, "ISL_INTRA_BW": 20.0e9,  # 2.0 Gbps
#     "ISL_INTER_DIST": 4000, "ISL_INTER_BW": 10.0e9,  # 1.0 Gbps
#     "SGL_DIST": 3000,       "SGL_BW": 2.0e9,        # 1.0 Gbps
#     "GGL_BW": 200e9,
#     "SATS_CONFIG": "Walker_36_3_1_86.4deg",
    
#     # [瓶颈配置] 随机选定 S1-S36 为拥塞节点，带宽衰减到 10%
#     "CONGESTED_SATS": [f"S{i}" for i in range(1, 7)], 
#     "CONGESTION_FACTOR": 0.2 
# }

# CACHE_DIR = "./data/cache"
# if not os.path.exists(CACHE_DIR): os.makedirs(CACHE_DIR)

# # --- 1. 核心算法 ---
# def generate_perfect_walker_tles():
#     tles = []
#     TOTAL_SATS = 36
#     PLANES = 3
#     SATS_PER_PLANE = 12
#     ALTITUDE_KM = 780.0
#     INCLINATION = 86.4
#     ECCENTRICITY = 0.0001
#     MU = 398600.4418
#     R_EARTH = 6378.137
    
#     semimajor_axis = R_EARTH + ALTITUDE_KM
#     mean_motion_rad_s = math.sqrt(MU / pow(semimajor_axis, 3))
#     mean_motion_rev_day = mean_motion_rad_s * (86400.0 / (2 * math.pi))
    
#     sat_global_idx = 1
#     for p in range(PLANES):
#         raan = p * (360.0 / PLANES)
#         plane_phase_offset = p * (360.0 / TOTAL_SATS)
#         for s in range(SATS_PER_PLANE):
#             mean_anomaly = (s * (360.0 / SATS_PER_PLANE) + plane_phase_offset) % 360.0
#             line1 = f"1 {sat_global_idx:05d}U 24001A   24001.00000000  .00000000  00000-0  00000-0 0  9991"
#             line2 = (f"2 {sat_global_idx:05d} {INCLINATION:8.4f} {raan:8.4f} "
#                      f"{int(ECCENTRICITY*1e7):07d} 000.0000 {mean_anomaly:8.4f} "
#                      f"{mean_motion_rev_day:11.8f} 00001")
#             tles.append((f"S{sat_global_idx}", line1, line2))
#             sat_global_idx += 1
#     return tles

# def _merge_intervals_and_find_gap(busy_slots, arrival_time, duration):
#     if duration <= 0: return (arrival_time, arrival_time)
#     busy_slots.sort(key=lambda x: x[0])
#     merged = []
#     if busy_slots:
#         curr_start, curr_end = busy_slots[0]
#         for i in range(1, len(busy_slots)):
#             next_start, next_end = busy_slots[i]
#             if next_start < curr_end: curr_end = max(curr_end, next_end)
#             else:
#                 merged.append((curr_start, curr_end))
#                 curr_start, curr_end = next_start, next_end
#         merged.append((curr_start, curr_end))
    
#     if not merged: return (arrival_time, arrival_time + duration)
#     if merged[0][0] - arrival_time >= duration: return (arrival_time, arrival_time + duration)
    
#     search_start = max(arrival_time, merged[0][1])
#     for i in range(len(merged) - 1):
#         gap_start, gap_end = merged[i][1], merged[i+1][0]
#         eff_start = max(search_start, gap_start)
#         if gap_end - eff_start >= duration: return (eff_start, eff_start + duration)
            
#     last_end = merged[-1][1]
#     if last_end != float('inf'):
#         start = max(arrival_time, last_end)
#         return (start, start + duration)
#     return (float('inf'), float('inf'))

# # --- 2. 基础类定义 ---
# class Node:
#     def __init__(self, node_id, node_type, orbit=None, compute_power=0, energy_capacity=100, 
#                  compute_power_draw_watts=0, comm_power_watts=0, tle_data=None, pos_data=None):
#         self.node_id = node_id
#         self.node_type = node_type
#         self.orbit = orbit
#         self.compute_power = compute_power
#         self.energy_capacity = energy_capacity
#         self.energy = energy_capacity * 0.
#         self.compute_power_draw_watts = compute_power_draw_watts
#         self.comm_power_watts = comm_power_watts
#         self.compute_queue = []
#         self.comm_queue = []
#         self.skyfield_obj = None 
#         self.tle_data = tle_data 
#         self.pos_data = pos_data 

#     def find_compute_gap(self, arrival_time, duration):
#         return _merge_intervals_and_find_gap(list(self.compute_queue), arrival_time, duration)
#     def find_comm_gap(self, arrival_time, duration):
#         return _merge_intervals_and_find_gap(list(self.comm_queue), arrival_time, duration)
#     def add_compute_task(self, start, end):
#         if end > start: self.compute_queue.append((start, end))
#     def add_comm_task(self, start, end):
#         if end > start: self.comm_queue.append((start, end))
#     def deduct_energy(self, joules):
#         self.energy = max(0, self.energy - joules)

# class Edge:
#     def __init__(self, src, dst, edge_type, windows: List[Tuple[float, float, float]], distance_km=0):
#         self.src = src
#         self.dst = dst
#         self.edge_type = edge_type
#         self.windows = windows 
#         self.queue = [] 
#         self.distance_km = distance_km
#         self.total_traffic_bytes = 0.0

#     def available_window(self, current_time):
#         for (s, e, bw) in self.windows:
#             if s <= current_time <= e: return bw, (e - current_time)
#         return None, None

#     def find_comm_gap(self, arrival_time, duration):
#         if duration <= 0: return (arrival_time, arrival_time)
#         busy_slots = list(self.queue)
#         sorted_windows = sorted(self.windows, key=lambda x: x[0])
#         if not sorted_windows: return (float('inf'), float('inf')) 
        
#         if sorted_windows[0][0] > 0: busy_slots.append((0, sorted_windows[0][0]))
#         for i in range(len(sorted_windows) - 1):
#             w_end = sorted_windows[i][1]
#             w_start = sorted_windows[i+1][0]
#             if w_start > w_end: busy_slots.append((w_end, w_start))
#         busy_slots.append((sorted_windows[-1][1], float('inf')))
#         return _merge_intervals_and_find_gap(busy_slots, arrival_time, duration)

#     def add_comm_task(self, start, end):
#         if end > start: self.queue.append((start, end))

# def get_cache_filename():
#     config_str = json.dumps(TOPO_CONFIG, sort_keys=True)
#     hash_obj = hashlib.md5(config_str.encode())
#     return os.path.join(CACHE_DIR, f"topo_cache_{hash_obj.hexdigest()}.pkl")

# def save_cache(nodes, edges):
#     cache_path = get_cache_filename()
#     for f in os.listdir(CACHE_DIR):
#         if f.endswith(".pkl"):
#             try: os.remove(os.path.join(CACHE_DIR, f))
#             except: pass
#     try:
#         with open(cache_path, 'wb') as f: pickle.dump((nodes, edges), f)
#         print("[Topology] 缓存已更新。")
#     except Exception as e: print(f"[Topology] 缓存失败: {e}")

# # --- 3. 主生成流程 ---
# def generate_topology_with_skyfield(use_cache=False): 
#     print("[Topology] 正在计算网络拓扑 (含拥塞瓶颈)...")
    
#     ts = load.timescale()
#     t_start = ts.utc(2024, 1, 1, 0, 0, 0)
#     t_end = ts.utc(2024, 1, 1, 0, 0, T)

#     nodes = []
#     sats_obj = []
#     sats_data = generate_perfect_walker_tles()

#     for idx, (real_name, l1, l2) in enumerate(sats_data):
#         sat = EarthSatellite(l1, l2, real_name, ts)
#         sats_obj.append(sat)
#         sim_id = f"S{idx+1}"
#         orbit_id = str((idx // 12) + 1) 
#         node = Node(sim_id, "satellite", orbit_id, 100e9, 800000.0, 
#                     compute_power_draw_watts=200.0, comm_power_watts=20.0,
#                     tle_data=(real_name, l1, l2))
#         node.skyfield_obj = sat
#         node.real_name = real_name
#         nodes.append(node)

#     stations_locs = [
#         (78.22, 15.65), (64.84, -147.72), (39.04, -77.48), (51.50, -0.12), (35.68, 139.76),
#         (1.35, 103.82), (-33.86, 151.21), (-33.44, -70.66), (-33.92, 18.42)
#     ]
#     for i, (lat, lon) in enumerate(stations_locs):
#         name = f"G{i+1}"
#         stn = wgs84.latlon(lat, lon)
#         node = Node(name, "ground", compute_power=200e9, pos_data=(lat, lon))
#         node.skyfield_obj = stn
#         nodes.append(node)

#     edges = []
    
#     # [核心修改] 完整的闭包函数，确保正确捕获对象和带宽
#     def calculate_windows_impl(obj1, obj2, max_dist, default_bw, u_id, v_id):
#         windows = []
        
#         # 1. 判断是否涉及拥塞节点
#         factor = 1.0
#         if u_id in TOPO_CONFIG["CONGESTED_SATS"] or v_id in TOPO_CONFIG["CONGESTED_SATS"]:
#             factor = TOPO_CONFIG["CONGESTION_FACTOR"]
#         final_bw = default_bw * factor
        
#         # 2. 定义连通性函数 (必须在内部定义以捕获 obj1, obj2)
#         def is_connected(t):
#             dist = (obj1 - obj2).at(t).distance().km
#             return dist < max_dist
        
#         # 3. 设定步长
#         is_connected.step_days = 0.0005 
        
#         # 4. 执行搜索
#         times, events = find_discrete(t_start, t_end, is_connected)
        
#         if is_connected(t_start): start_sec = 0.0
#         else: start_sec = None
            
#         for t, event in zip(times, events):
#             sec = (t - t_start) * 86400.0
#             if event == 1: start_sec = sec
#             elif event == 0 and start_sec is not None:
#                 windows.append((start_sec, sec, final_bw))
#                 start_sec = None
                
#         if start_sec is not None: windows.append((start_sec, T, final_bw))
#         return windows

#     print(f"正在生成 ISL (拥塞节点: S1-S6, 衰减: {TOPO_CONFIG['CONGESTION_FACTOR']})...")
#     for i in range(len(sats_obj)):
#         for j in range(i+1, len(sats_obj)):
#             u_obj, v_obj = sats_obj[i], sats_obj[j]
#             u_node, v_node = nodes[i], nodes[j]
            
#             if u_node.orbit == v_node.orbit:
#                 limit, bw = TOPO_CONFIG['ISL_INTRA_DIST'], TOPO_CONFIG['ISL_INTRA_BW']
#             else:
#                 limit, bw = TOPO_CONFIG['ISL_INTER_DIST'], TOPO_CONFIG['ISL_INTER_BW']
            
#             wins = calculate_windows_impl(u_obj, v_obj, limit, bw, u_node.node_id, v_node.node_id)
#             if wins:
#                 edges.append(Edge(u_node.node_id, v_node.node_id, "inter_sat", wins, distance_km=0))
#                 edges.append(Edge(v_node.node_id, u_node.node_id, "inter_sat", wins, distance_km=0))

#     print(f"正在生成 SGL...")
#     sat_nodes = [n for n in nodes if n.node_type == 'satellite']
#     gnd_nodes = [n for n in nodes if n.node_type == 'ground']
#     for s in sat_nodes:
#         for g in gnd_nodes:
#             wins = calculate_windows_impl(s.skyfield_obj, g.skyfield_obj, 
#                                           TOPO_CONFIG['SGL_DIST'], TOPO_CONFIG['SGL_BW'],
#                                           s.node_id, g.node_id)
#             if wins:
#                 edges.append(Edge(s.node_id, g.node_id, "sat_ground", wins, distance_km=0))
#                 edges.append(Edge(g.node_id, s.node_id, "sat_ground", wins, distance_km=0))

#     print("正在生成 GGL...")
#     for i in range(len(gnd_nodes)):
#         for j in range(i + 1, len(gnd_nodes)):
#             u, v = gnd_nodes[i], gnd_nodes[j]
#             # 地面站之间假设总是通的且带宽极高
#             wins = [(0.0, T, TOPO_CONFIG['GGL_BW'])] 
#             dist = (u.skyfield_obj - v.skyfield_obj).at(t_start).distance().km
#             edges.append(Edge(u.node_id, v.node_id, "ground_link", wins, distance_km=dist))
#             edges.append(Edge(v.node_id, u.node_id, "ground_link", wins, distance_km=dist))

#     save_cache(nodes, edges)
#     return nodes, edges, ts