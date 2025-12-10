# topology_generation.py
from typing import List, Tuple
import json


try:
    T_config = json.load(open("./data/config.json"))
    T = T_config.get("T_period_s", 5400.0)
    Td = T_config.get("T_period_d", 60.0)
except FileNotFoundError:
    print("警告: /data/config.json 未找到。使用默认值 T=3600, Td=60")
    T = 5400.0
    Td = 60.0


class Node:
    def __init__(self, node_id, node_type, orbit=None, compute_power=0, energy_capacity=100,
                 compute_power_draw_watts=0):
        self.node_id = node_id
        self.node_type = node_type  # "satellite" / "ground"
        self.orbit = orbit
        self.compute_power = compute_power  # (单位: cycles/sec)
        self.energy_capacity = energy_capacity  # (单位: Joules)
        self.energy = energy_capacity * 0.8  # (单位: Joules)
        self.compute_power_draw_watts = compute_power_draw_watts  # (NEW) (单位: Watts, 即 Joules/sec)

        # 队列存储 (start_time, end_time) 元组，代表“忙碌时隙”
        self.compute_queue = []
        self.comm_queue = []

        # 统计累加器
        self.total_compute_busy_time = 0.0

    def find_compute_gap(self, arrival_time, duration):
        """
        使用 "空隙搜索" 算法，在计算队列中找到最早的可插入时隙。
        """
        if duration <= 0:
            return (arrival_time, arrival_time)

        sorted_queue = sorted(self.compute_queue, key=lambda x: x[0])

        if not sorted_queue:
            return (arrival_time, arrival_time + duration)

        gap_start = arrival_time
        gap_end = sorted_queue[0][0]
        if gap_end - gap_start >= duration:
            return (gap_start, gap_start + duration)

        search_start = max(arrival_time, sorted_queue[0][1])

        for i in range(len(sorted_queue) - 1):
            prev_task_end = sorted_queue[i][1]
            next_task_start = sorted_queue[i + 1][0]

            gap_start = max(search_start, prev_task_end)
            gap_end = next_task_start

            if gap_end - gap_start >= duration:
                return (gap_start, gap_start + duration)

        last_task_end = sorted_queue[-1][1]
        t_start = max(arrival_time, last_task_end)
        return (t_start, t_start + duration)

    def find_comm_gap(self, arrival_time, duration):
        """
        在节点通信队列中找到最早的可插入时隙。
        (逻辑与 find_compute_gap 相同)
        """
        if duration <= 0:
            return (arrival_time, arrival_time)

        sorted_queue = sorted(self.comm_queue, key=lambda x: x[0])
        search_start = arrival_time
        if not sorted_queue:
            return (search_start, search_start + duration)

        first_slot_start = sorted_queue[0][0]
        gap_start = search_start
        gap_end = first_slot_start
        if gap_end - gap_start >= duration:
            return (gap_start, gap_start + duration)

        search_start = max(search_start, sorted_queue[0][1])
        for i in range(len(sorted_queue) - 1):
            prev_task_end = sorted_queue[i][1]
            next_task_start = sorted_queue[i + 1][0]
            gap_start = max(search_start, prev_task_end)
            gap_end = next_task_start
            if gap_end - gap_start >= duration:
                return (gap_start, gap_start + duration)

        last_task_end = sorted_queue[-1][1]
        t_start = max(search_start, last_task_end)
        return (t_start, t_start + duration)

    def add_compute_task(self, start_time, end_time):
        """
        向计算队列中添加一个新的忙碌时隙。
        """
        if end_time > start_time:
            self.compute_queue.append((start_time, end_time))
            # 累加忙碌时间 (用于统计)
            duration = end_time - start_time
            self.total_compute_busy_time += duration

    def add_comm_task(self, start_time, end_time):
        """
        向通信队列中添加一个新的忙碌时隙。
        """
        if end_time > start_time:
            self.comm_queue.append((start_time, end_time))

    def deduct_energy(self, energy_joules):
        """
       从节点电池中扣除能量。
        """
        self.energy -= energy_joules
        if self.energy < 0:
            self.energy = 0  # 避免负能量

    def clean_queues(self, current_time):
        """
        保留历史记录用于统计
        """
        self.compute_queue = [
            (start, end) for start, end in self.compute_queue
            if end > current_time
        ]
        self.comm_queue = [
            (start, end) for start, end in self.comm_queue
            if end > current_time
        ]


class Edge:
    def __init__(self, src, dst, edge_type, windows: List[Tuple[float, float, float]]):
        self.src = src
        self.dst = dst
        self.edge_type = edge_type
        self.windows = windows  # [(start,end,bw_bps)] (绝对时间，永不修改)
        self.queue = []  # 存储 (start_time, end_time) 元组

        #  统计累加器
        self.total_comm_busy_time = 0.0

    def available_window(self, current_time):

        for (s, e, bw) in self.windows:
            if s <= current_time <= e:
                return bw, (e - current_time)
        return None, None



    # --- 关键：同时检查队列和窗口的空隙搜索 ---
    def find_comm_gap(self, arrival_time, duration):
        """
        在链路的传输队列 (self.queue) 和
        通信窗口 (self.windows) 中找到最早的可插入时隙。
        """
        if duration <= 0:
            return (arrival_time, arrival_time)

        # 1. 获取所有“潜在”的忙碌时隙 = 队列 + 窗口之外的时间
        busy_slots = list(self.queue)  # 来自其他任务的预定

        # 2. 将窗口之外的时间也视为“忙碌时隙”
        last_window_end = 0.0
        # (确保 self.windows 按开始时间排序)
        sorted_windows = sorted(self.windows, key=lambda x: x[0])

        if sorted_windows:
            # 检查从 0 到第一个窗口开始的间隙
            if sorted_windows[0][0] > 0:
                busy_slots.append((0, sorted_windows[0][0]))

            for i in range(len(sorted_windows) - 1):
                # 检查窗口间的间隙
                w_end_1 = sorted_windows[i][1]
                w_start_2 = sorted_windows[i + 1][0]
                if w_start_2 > w_end_1:
                    busy_slots.append((w_end_1, w_start_2))

            last_window_end = sorted_windows[-1][1]

        # (添加最后一个窗口到无限大之间的间隙)
        busy_slots.append((last_window_end, float('inf')))

        # 3. 现在，`busy_slots` 包含了所有队列和窗口的约束
        #    我们可以重用 `Node.find_compute_gap` 的逻辑

        sorted_busy_slots = sorted(busy_slots, key=lambda x: x[0])

        search_start = arrival_time
        if not sorted_busy_slots:
            return (search_start, search_start + duration)

        # 4. 检查第一个忙碌时隙 "之前" 的空隙
        first_slot_start = sorted_busy_slots[0][0]
        gap_start = search_start
        gap_end = first_slot_start
        if gap_end - gap_start >= duration:
            return (gap_start, gap_start + duration)

        # 5. 检查忙碌时隙 "之间" 的空隙
        search_start = max(search_start, sorted_busy_slots[0][1])
        for i in range(len(sorted_busy_slots) - 1):
            prev_task_end = sorted_busy_slots[i][1]
            next_task_start = sorted_busy_slots[i + 1][0]

            gap_start = max(search_start, prev_task_end)
            gap_end = next_task_start

            if gap_end - gap_start >= duration:
                return (gap_start, gap_start + duration)

        # 6. 检查 "最后" 一个忙碌时隙之后的空隙 (追加到队尾)
        last_task_end = sorted_busy_slots[-1][1]
        t_start = max(search_start, last_task_end)

        if t_start == float('inf'):  # 如果最后一个是 (..., inf)
            return (float('inf'), float('inf'))

        return (t_start, t_start + duration)

    def add_comm_task(self, start_time, end_time):
        """
        向链路的传输队列中添加一个新的忙碌时隙。
        """
        if end_time > start_time:
            self.queue.append((start_time, end_time))
            #  累加忙碌时间 (用于统计)
            duration = end_time - start_time
            self.total_comm_busy_time += duration

    def clean_queue(self, current_time):
        """
        (此函数不再被 simulator.py 调用)
        """
        self.queue = [
            (start, end) for start, end in self.queue
            if end > current_time
        ]


def generate_topology():


    SAT_COMPUTE = 100e9  # 100G cycles/s
    SAT_COMPUTE_MIDDLE = 80e9
    SAT_COMPUTE_LOW = 20e9
    GND_COMPUTE = 200e9  # 200G cycles/s
    SAT_ENERGY = 1e6  # 50k J
    SAT_POWER_DRAW = 200  # 200 W

    # 您的 100Gbps 星间链路修改
    INTRA_ORBIT_BW = 100e9
    INTRA_ORBIT_MIDDLE = 50e9
    INTRA_ORBIT_LOW = 10e9

    nodes = [
        Node("S1", "satellite", "1", compute_power=SAT_COMPUTE, energy_capacity=SAT_ENERGY,
             compute_power_draw_watts=SAT_POWER_DRAW),
        Node("S2", "satellite", "1", compute_power=SAT_COMPUTE, energy_capacity=SAT_ENERGY,
             compute_power_draw_watts=SAT_POWER_DRAW),
        Node("S3", "satellite", "1", compute_power=SAT_COMPUTE_LOW, energy_capacity=SAT_ENERGY,
             compute_power_draw_watts=SAT_POWER_DRAW),
        Node("S4", "satellite", "1", compute_power=SAT_COMPUTE, energy_capacity=SAT_ENERGY,
             compute_power_draw_watts=SAT_POWER_DRAW),
        Node("S5", "satellite", "1", compute_power=SAT_COMPUTE, energy_capacity=SAT_ENERGY,
             compute_power_draw_watts=SAT_POWER_DRAW),
        Node("S6", "satellite", "1", compute_power=SAT_COMPUTE_LOW, energy_capacity=SAT_ENERGY,
              compute_power_draw_watts=SAT_POWER_DRAW),
        Node("S7", "satellite", "1", compute_power=SAT_COMPUTE, energy_capacity=SAT_ENERGY,
             compute_power_draw_watts=SAT_POWER_DRAW),
        Node("S8", "satellite", "1", compute_power=SAT_COMPUTE, energy_capacity=SAT_ENERGY,
             compute_power_draw_watts=SAT_POWER_DRAW),
        Node("S9", "satellite", "1", compute_power=SAT_COMPUTE, energy_capacity=SAT_ENERGY,
             compute_power_draw_watts=SAT_POWER_DRAW),
        Node("S10", "satellite", "1", compute_power=SAT_COMPUTE, energy_capacity=SAT_ENERGY,
             compute_power_draw_watts=SAT_POWER_DRAW),
        Node("S11", "satellite", "1", compute_power=SAT_COMPUTE, energy_capacity=SAT_ENERGY,
             compute_power_draw_watts=SAT_POWER_DRAW),
        Node("S12", "satellite", "1", compute_power=SAT_COMPUTE_LOW, energy_capacity=SAT_ENERGY,
             compute_power_draw_watts=SAT_POWER_DRAW),
        Node("S13", "satellite", "2", compute_power=SAT_COMPUTE, energy_capacity=SAT_ENERGY,
             compute_power_draw_watts=SAT_POWER_DRAW),
        Node("S14", "satellite", "2", compute_power=SAT_COMPUTE, energy_capacity=SAT_ENERGY,
             compute_power_draw_watts=SAT_POWER_DRAW),
        Node("S15", "satellite", "2", compute_power=SAT_COMPUTE_LOW, energy_capacity=SAT_ENERGY,
             compute_power_draw_watts=SAT_POWER_DRAW),
        Node("S16", "satellite", "2", compute_power=SAT_COMPUTE, energy_capacity=SAT_ENERGY,
             compute_power_draw_watts=SAT_POWER_DRAW),
        Node("S17", "satellite", "2", compute_power=SAT_COMPUTE_MIDDLE, energy_capacity=SAT_ENERGY,
             compute_power_draw_watts=SAT_POWER_DRAW),
        Node("S18", "satellite", "2", compute_power=SAT_COMPUTE_MIDDLE, energy_capacity=SAT_ENERGY,
             compute_power_draw_watts=SAT_POWER_DRAW),
        Node("S19", "satellite", "2", compute_power=SAT_COMPUTE_LOW, energy_capacity=SAT_ENERGY,
             compute_power_draw_watts=SAT_POWER_DRAW),
        Node("S20", "satellite", "2", compute_power=SAT_COMPUTE_MIDDLE, energy_capacity=SAT_ENERGY,
             compute_power_draw_watts=SAT_POWER_DRAW),
        Node("S21", "satellite", "2", compute_power=SAT_COMPUTE_MIDDLE, energy_capacity=SAT_ENERGY,
             compute_power_draw_watts=SAT_POWER_DRAW),
        Node("S22", "satellite", "2", compute_power=SAT_COMPUTE_MIDDLE, energy_capacity=SAT_ENERGY,
             compute_power_draw_watts=SAT_POWER_DRAW),
        Node("S23", "satellite", "2", compute_power=SAT_COMPUTE_MIDDLE, energy_capacity=SAT_ENERGY,
             compute_power_draw_watts=SAT_POWER_DRAW),
        Node("S24", "satellite", "2", compute_power=SAT_COMPUTE_LOW, energy_capacity=SAT_ENERGY,
             compute_power_draw_watts=SAT_POWER_DRAW),
        Node("S25", "satellite", "3", compute_power=SAT_COMPUTE_MIDDLE, energy_capacity=SAT_ENERGY,
             compute_power_draw_watts=SAT_POWER_DRAW),
        Node("S26", "satellite", "3", compute_power=SAT_COMPUTE_MIDDLE, energy_capacity=SAT_ENERGY,
             compute_power_draw_watts=SAT_POWER_DRAW),
        Node("S27", "satellite", "3", compute_power=SAT_COMPUTE_LOW, energy_capacity=SAT_ENERGY,
             compute_power_draw_watts=SAT_POWER_DRAW),
        Node("S28", "satellite", "3", compute_power=SAT_COMPUTE_MIDDLE, energy_capacity=SAT_ENERGY,
             compute_power_draw_watts=SAT_POWER_DRAW),
        Node("S29", "satellite", "3", compute_power=SAT_COMPUTE_MIDDLE, energy_capacity=SAT_ENERGY,
             compute_power_draw_watts=SAT_POWER_DRAW),
        Node("S30", "satellite", "3", compute_power=SAT_COMPUTE_LOW, energy_capacity=SAT_ENERGY,
             compute_power_draw_watts=SAT_POWER_DRAW),
        Node("S31", "satellite", "3", compute_power=SAT_COMPUTE_MIDDLE, energy_capacity=SAT_ENERGY,
             compute_power_draw_watts=SAT_POWER_DRAW),
        Node("S32", "satellite", "3", compute_power=SAT_COMPUTE_MIDDLE, energy_capacity=SAT_ENERGY,
             compute_power_draw_watts=SAT_POWER_DRAW),
        Node("S33", "satellite", "3", compute_power=SAT_COMPUTE_MIDDLE, energy_capacity=SAT_ENERGY,
             compute_power_draw_watts=SAT_POWER_DRAW),             
        Node("S34", "satellite", "3", compute_power=SAT_COMPUTE_MIDDLE, energy_capacity=SAT_ENERGY,
             compute_power_draw_watts=SAT_POWER_DRAW),
        Node("S35", "satellite", "3", compute_power=SAT_COMPUTE_MIDDLE, energy_capacity=SAT_ENERGY,
             compute_power_draw_watts=SAT_POWER_DRAW),
        Node("S36", "satellite", "3", compute_power=SAT_COMPUTE_LOW, energy_capacity=SAT_ENERGY,
             compute_power_draw_watts=SAT_POWER_DRAW),             
        Node("G1", "ground", compute_power=GND_COMPUTE, compute_power_draw_watts=0),
        Node("G2", "ground", compute_power=GND_COMPUTE, compute_power_draw_watts=0),
        Node("G3", "ground", compute_power=GND_COMPUTE, compute_power_draw_watts=0),
        Node("G4", "ground", compute_power=GND_COMPUTE, compute_power_draw_watts=0),
        Node("G5", "ground", compute_power=GND_COMPUTE, compute_power_draw_watts=0),
        Node("G6", "ground", compute_power=GND_COMPUTE, compute_power_draw_watts=0),
        Node("G7", "ground", compute_power=GND_COMPUTE, compute_power_draw_watts=0),
        Node("G8", "ground", compute_power=GND_COMPUTE, compute_power_draw_watts=0),
        Node("G9", "ground", compute_power=GND_COMPUTE, compute_power_draw_watts=0),
    ]

    edges = []

    # 1. 连接tonggui上的所有卫星 (环状)
    orbit_1_sats = [n for n in nodes if n.node_type == "satellite" and n.orbit == "1"]
    num_sats_o1 = len(orbit_1_sats)
    for i in range(num_sats_o1):
        src_node = orbit_1_sats[i]
        dst_node = orbit_1_sats[(i + 1) % num_sats_o1]
        edges.append(Edge(src_node.node_id, dst_node.node_id, "intra_orbit", [(0, T, INTRA_ORBIT_BW)]))
        edges.append(Edge(dst_node.node_id, src_node.node_id, "intra_orbit", [(0, T, INTRA_ORBIT_BW)]))

    orbit_2_sats = [n for n in nodes if n.node_type == "satellite" and n.orbit == "2"]
    num_sats_o2 = len(orbit_2_sats)
    for i in range(num_sats_o2):
        src_node = orbit_2_sats[i]
        dst_node = orbit_2_sats[(i + 1) % num_sats_o2]
        edges.append(Edge(src_node.node_id, dst_node.node_id, "intra_orbit", [(0, T, INTRA_ORBIT_BW)]))
        edges.append(Edge(dst_node.node_id, src_node.node_id, "intra_orbit", [(0, T, INTRA_ORBIT_BW)]))

    orbit_3_sats = [n for n in nodes if n.node_type == "satellite" and n.orbit == "3"]
    num_sats_o3 = len(orbit_3_sats)
    for i in range(num_sats_o3):
        src_node = orbit_3_sats[i]
        dst_node = orbit_3_sats[(i + 1) % num_sats_o3]
        edges.append(Edge(src_node.node_id, dst_node.node_id, "intra_orbit", [(0, T, INTRA_ORBIT_BW)]))
        edges.append(Edge(dst_node.node_id, src_node.node_id, "intra_orbit", [(0, T, INTRA_ORBIT_BW)]))

    # 2. 连接地面站 (环状)
    ground_stations = [n for n in nodes if n.node_type == "ground"]
    num_gnd = len(ground_stations)
    for i in range(num_gnd):
        src_node = ground_stations[i]
        dst_node = ground_stations[(i + 1) % num_gnd]

        edges.append(Edge(src_node.node_id, dst_node.node_id, "intra_orbit", [(0, T, 40e9)]))
        edges.append(Edge(dst_node.node_id, src_node.node_id, "intra_orbit", [(0, T, 40e9)]))
    #源3，6，12，15，19，24，27，30，36号
    # 3. 添加星地链路 射频：大型固定地面站 / 信关站6-10min，取10min, 200Mbps
    edges.append(Edge("S1", "G1", "satellite_ground", [(0, 600, 200e6)]))
    edges.append(Edge("S1", "G2", "satellite_ground", [(600, 1200, 200e6)]))
    edges.append(Edge("S1", "G3", "satellite_ground", [(1200, 1800, 200e6)]))
    edges.append(Edge("S3", "G1", "satellite_ground", [(1800, 2400, 200e6)]))
    edges.append(Edge("S3", "G2", "satellite_ground", [(2400, 3000, 200e6)]))
    edges.append(Edge("S3", "G3", "satellite_ground", [(3000, 3600, 200e6)]))

    edges.append(Edge("S4", "G4", "satellite_ground", [(0, 600, 200e6)]))
    edges.append(Edge("S4", "G5", "satellite_ground", [(0, 1200, 200e6)])) 
    edges.append(Edge("S4", "G6", "satellite_ground", [(0, 1800, 200e6)]))    
    edges.append(Edge("S5", "G7", "satellite_ground", [(4800, 5400, 200e6)]))
    edges.append(Edge("S5", "G8", "satellite_ground", [(4200, 4800, 200e6)]))
    edges.append(Edge("S5", "G9", "satellite_ground", [(3600, 4200, 200e6)]))
    edges.append(Edge("S7", "G4", "satellite_ground", [(1800, 2400, 200e6)])) 
    edges.append(Edge("S7", "G5", "satellite_ground", [(2400, 3000, 200e6)]))
    edges.append(Edge("S7", "G6", "satellite_ground", [(3000, 3600, 200e6)]))
    edges.append(Edge("S10", "G7", "satellite_ground", [(1800, 2400, 200e6)]))
    edges.append(Edge("S10", "G8", "satellite_ground", [(2400, 3000, 200e6)]))
    edges.append(Edge("S10", "G9", "satellite_ground", [(3000, 3600, 200e6)]))
    edges.append(Edge("S13", "G1", "satellite_ground", [(3600, 4200, 200e6)]))
    edges.append(Edge("S13", "G2", "satellite_ground", [(4200, 4800, 200e6)]))
    edges.append(Edge("S13", "G3", "satellite_ground", [(4800, 5400, 200e6)]))
    edges.append(Edge("S17", "G7", "satellite_ground", [(3600, 4200, 200e6)]))
    edges.append(Edge("S17", "G8", "satellite_ground", [(4200, 4800, 200e6)]))
    edges.append(Edge("S17", "G9", "satellite_ground", [(4800, 5400, 200e6)]))
    edges.append(Edge("S21", "G4", "satellite_ground", [(3600, 4200, 200e6)]))
    edges.append(Edge("S21", "G5", "satellite_ground", [(4200, 4800, 200e6)]))
    edges.append(Edge("S21", "G6", "satellite_ground", [(4800, 5400, 200e6)]))
    edges.append(Edge("S25", "G1", "satellite_ground", [(0, 600, 200e6)]))
    edges.append(Edge("S25", "G2", "satellite_ground", [(600, 1200, 200e6)]))
    edges.append(Edge("S25", "G3", "satellite_ground", [(1200, 1800, 200e6)]))
    edges.append(Edge("S28", "G7", "satellite_ground", [(1800, 2400, 200e6)]))
    edges.append(Edge("S28", "G8", "satellite_ground", [(2400, 3000, 200e6)]))
    edges.append(Edge("S28", "G9", "satellite_ground", [(3000, 3600, 200e6)]))
    edges.append(Edge("S32", "G4", "satellite_ground", [(3600, 4200, 200e6)]))
    edges.append(Edge("S32", "G5", "satellite_ground", [(4200, 4800, 200e6)]))
    edges.append(Edge("S32", "G6", "satellite_ground", [(4800, 5400, 200e6)]))
    edges.append(Edge("S34", "G7", "satellite_ground", [(0, 600, 200e6)]))
    edges.append(Edge("S34", "G8", "satellite_ground", [(600, 1200, 200e6)]))
    edges.append(Edge("S34", "G9", "satellite_ground", [(1200, 1800, 200e6)]))
    edges.append(Edge("S36", "G1", "satellite_ground", [(1800, 2400, 200e6)]))
    edges.append(Edge("S36", "G2", "satellite_ground", [(2400, 3000, 200e6)]))
    edges.append(Edge("S36", "G3", "satellite_ground", [(3000, 3600, 200e6)]))
    

    
    #星间链路（异轨）异轨窗口时长：3min
    #1-2
    edges.append(Edge("S2", "S13", "inter_orbit", [(0, 180, 5e9)]))
    edges.append(Edge("S2", "S14", "inter_orbit", [(300, 480, 5e9)]))
    edges.append(Edge("S4", "S14", "inter_orbit", [(200, 380, 5e9)]))
    edges.append(Edge("S4", "S15", "inter_orbit", [(200, 380, 5e9)]))
    edges.append(Edge("S6", "S17", "inter_orbit", [(400, 580,5e9)]))
    edges.append(Edge("S8", "S19", "inter_orbit", [(600, 780, 5e9)]))
    edges.append(Edge("S10", "S21", "inter_orbit", [(800, 980, 5e9)]))
    edges.append(Edge("S12", "S23", "inter_orbit", [(1000, 1180, 5e9)]))
    edges.append(Edge("S1", "S12", "inter_orbit", [(1200, 1380, 5e9)]))
    edges.append(Edge("S3", "S14", "inter_orbit", [(1400, 1580, 5e9)]))
    edges.append(Edge("S5", "S16", "inter_orbit", [(1600, 1780, 5e9)]))
    edges.append(Edge("S7", "S18", "inter_orbit", [(1800, 1980, 5e9)]))
    edges.append(Edge("S9", "S20", "inter_orbit", [(2000, 2180, 5e9)]))
    edges.append(Edge("S11", "S22", "inter_orbit", [(2200, 2380, 5e9)]))
    #1-3
    edges.append(Edge("S1", "S13", "inter_orbit", [(2000, 3000, 1e9), (5000, 6000, 1e9)]))
    edges.append(Edge("S3", "S15", "inter_orbit", [(3000, 4000, 1e9), (6000, 8000, 1e9)]))
    edges.append(Edge("S5", "S17", "inter_orbit", [(4000, 5000, 1e9), (1000, 2000, 1e9)]))
    edges.append(Edge("S7", "S19", "inter_orbit", [(6000, 7000, 1e9), (2000, 3000, 1e9)]))
    #2-3
    edges.append(Edge("S15", "S27", "inter_orbit", [(1000, 2000, 1e9), (4000, 5000, 1e9)]))
    edges.append(Edge("S19", "S29", "inter_orbit", [(3000, 4000, 1e9), (6000, 8000, 1e9)]))
    edges.append(Edge("S21", "S31", "inter_orbit", [(5000, 6000, 1e9), (0, 1000, 1e9)]))
    edges.append(Edge("S23", "S33", "inter_orbit", [(4000, 5000, 1e9), (2000, 3000, 1e9)]))

    
    return nodes, edges