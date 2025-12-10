# simulator.py
import time
import csv
from task import Task
from utils import recharge_satellite, packet_loss_rate, calculate_jains_fairness

class Simulator:
    def __init__(self, network, tasks, algorithm_instance, Td, time_step, total_time):
        self.network = network
        self.nodes = network['nodes']
        self.edges = network['edges']
        self.algorithm = algorithm_instance  # 存储算法实例
        self.tasks = tasks  # 存储所有任务

        self.Td = Td  # 任务发射周期
        self.time_step = time_step  # 仿真最小时间步
        self.total_time = total_time
        self.current_time = 0.0

        # --- 状态跟踪 (原始逻辑) ---
        self.total_sent = 0.0  
        self.total_received = 0.0  
        self.completed_tasks_count = 0
        self.failed_planning_count = 0

        # 压缩策略统计
        self.total_original_data_on_orbit_compressed = 0.0
        self.total_original_data_ground_computed = 0.0

        self.completed_tasks_count = 0
        # [新增] 专门记录"已完成任务"的原始大小，用于计算有效吞吐和压缩比
        self.total_original_data_of_completed_tasks = 0.0
        # 详细事件日志
        self.event_log = []

    def _schedule_task(self, task):
        """
        [增强版] 资源预定与能量扣除
        保留了原有的预定逻辑，新增了"通信能耗扣除"。
        """
        # 1. 预定计算时隙并扣除能量 (原始逻辑 + 增强)
        for node_id, (start, end) in task.planned_compute_slots.items():
            if node_id in self.nodes:
                node = self.nodes[node_id]
                node.add_compute_task(start, end)

                # 优先使用算法预估的计算能耗
                if node_id in task.planned_energy_costs:
                    energy_to_deduct = task.planned_energy_costs[node_id]
                    node.deduct_energy(energy_to_deduct)
                # 兜底：如果没预估，使用物理功率计算
                elif getattr(node, 'compute_power_draw_watts', 0) > 0:
                    duration = end - start
                    node.deduct_energy(node.compute_power_draw_watts * duration)

        # 2. 预定通信时隙 (原始逻辑)
        for edge_key, (start, end) in task.planned_comm_slots.items():
            try:
                src_id, dst_id = edge_key.split("->")
                
                # (a) 预定 边 (Edge) 队列
                edge = next((e for e in self.edges if e.src == src_id and e.dst == dst_id), None)
                if edge:
                    edge.add_comm_task(start, end)
                    
                # (b) 预定 接收节点 (Node) 队列
                if dst_id in self.nodes:
                    self.nodes[dst_id].add_comm_task(start, end)

                # (c) [新增] 扣除通信能耗 (Communication Energy Deduction)
                # 这是为了配合 Skyfield 引入的真实物理属性
                if src_id in self.nodes:
                    src_node = self.nodes[src_id]
                    # 只有卫星发射才耗电
                    if src_node.node_type == 'satellite':
                        # 安全读取属性，防止旧代码报错
                        p_tx = getattr(src_node, 'comm_power_watts', 0.0)
                        if p_tx > 0:
                            duration = end - start
                            comm_energy = p_tx * duration
                            src_node.deduct_energy(comm_energy)
        

            except ValueError:
                print(f"警告: 规划的边密钥 '{edge_key}' 格式错误。")

    def step_physics_only(self):
        """
        [原始逻辑] 只运行物理更新 (例如充电)。
        """
        for node in self.nodes.values():
            if node.node_type == "satellite":
                recharge_satellite(node)

    def step(self):
        """
        [原始逻辑] 仿真步进核心
        """
        # 1. 物理更新
        self.step_physics_only()

        # 2. Td 触发逻辑
        if int(self.current_time) % self.Td == 0:
            planning_failed_this_Td = 0
            
            # 获取压缩率
            comp_ratio = 0.01
            if self.tasks:
                comp_ratio = self.tasks[0].compression_ratio

            # 更新图 (保留您的调用)
            self.algorithm.update_dynamic_graphs(self.current_time, task_compression_ratio=comp_ratio)

            for task in self.tasks:
                if task.ready_to_send(self.current_time):
                    task.reset_for_new_planning()
                    
                    # 算法寻路
                    self.algorithm.find_path(task, self.current_time)

                    if task.path and task.planned_chunk_size > 0:
                        # --- 日志记录 (保留) ---
                        path_str = "->".join(task.path)
                        compute_node = "N/A"
                        if task.compute_split:
                            try: compute_node = list(task.compute_split.keys())[0]
                            except IndexError: compute_node = "Error"

                        log_entry = {
                            "task_id": task.task_id,
                            "planning_time_s": self.current_time,
                            "planned_chunk_size_bytes": task.planned_chunk_size,
                            "compression_type": task.compression_type_this_chunk,
                            "compute_node": compute_node,
                            "path": path_str,
                            "planned_latency_s": task.calculated_latency,
                            "planned_arrival_time_s": self.current_time + task.calculated_latency
                        }
                        self.event_log.append(log_entry)

                        # --- 资源调度 (调用上面的增强版函数) ---
                        self._schedule_task(task)

                        # --- 状态更新 (保留) ---
                        chunk_sent = task.planned_chunk_size
                        absolute_arrival_time = self.current_time + task.calculated_latency
                        task.data_arrivals_log.append((absolute_arrival_time, chunk_sent, task.calculated_latency))
                        
                        task.remaining_data_size -= chunk_sent
                        self.total_sent += chunk_sent

                        if task.compression_type_this_chunk == "on_orbit":
                            self.total_original_data_on_orbit_compressed += chunk_sent
                        elif task.compression_type_this_chunk == "ground":
                            self.total_original_data_ground_computed += chunk_sent

                        if task.remaining_data_size <= 0.001 and not task.completed:
                            task.completed = True
                            self.completed_tasks_count += 1
                            self.total_received += task.original_data_size
                            
                    else:
                        planning_failed_this_Td += 1

            if planning_failed_this_Td > 0:
                self.failed_planning_count += planning_failed_this_Td

    def print_statistics(self):
        """
        [保留] 统计输出函数
        """
        print(f"\n--- 资源使用率统计 (T=0 到 T={self.total_time}s) ---")

        # (1) 计算资源
        print("计算节点使用率:")
        for node_id, node in self.nodes.items():
            if node.compute_power > 0:
                total_busy_time = 0.0
                for (start, end) in node.compute_queue:
                    clamped_start = max(0, start)
                    clamped_end = min(self.total_time, end)
                    if clamped_end > clamped_start:
                        total_busy_time += (clamped_end - clamped_start)
                utilization = total_busy_time / max(self.total_time, 1)
                print(f"  - {node_id} ({node.node_type}): {utilization * 100.0:.2f}%")

        # (2) 通信资源
        print("\n通信链路使用率 (Edge Queues):")
        for edge in self.edges: 
            total_busy_time = 0.0
            for (start, end) in edge.queue:
                clamped_start = max(0, start)
                clamped_end = min(self.total_time, end)
                if clamped_end > clamped_start:
                    total_busy_time += (clamped_end - clamped_start)
            
            total_available_time = self.total_time
            if hasattr(edge, 'edge_type') and edge.edge_type != "intra_orbit":
                 avail = 0
                 for (w_start, w_end, _) in edge.windows:
                     avail += (min(w_end, self.total_time) - max(w_start, 0))
                 total_available_time = max(avail, 1.0)

            utilization = min(total_busy_time, total_available_time) / total_available_time
            print(f"  - {edge.src}->{edge.dst}: {utilization * 100.0:.2f}%")

        # (3) 汇总数据
        total_original_data = sum(t.original_data_size for t in self.tasks)
        print(f"\n=== 统计摘要 ===")
        print(f"总原始数据量: {total_original_data / 1e9:.2f} GB")
        print(f"总发送量 (所有 Chunks) = {self.total_sent / 1e9:.2f} GB")

        # 丢包与到达统计
        total_data_reached_destination = 0.0
        task_throughputs = []
        
        # 改进的统计：区分在途数据
        inflight_data = 0.0

        for task in self.tasks:
            task_total = 0.0
            for (arrival_time, data_size, _) in task.data_arrivals_log:
                if arrival_time <= self.total_time:
                    task_total += data_size
                    total_data_reached_destination += data_size
                else:
                    inflight_data += data_size
            task_throughputs.append(task_total)

        jfi = calculate_jains_fairness(task_throughputs)
        loss_rate = packet_loss_rate(total_original_data, total_data_reached_destination)

        print(f"总接收量 (有效到达) = {total_data_reached_destination / 1e9:.2f} GB")
        print(f"在途数据 (超时未达) = {inflight_data / 1e9:.2f} GB")
        print(f"丢包率 (未有效到达) = {loss_rate:.2%}")
        print(f"已完成任务: {self.completed_tasks_count} / {len(self.tasks)}")
        print(f"Jain's Fairness Index (JFI): {jfi:.4f}")
        print(f"总规划失败次数: {self.failed_planning_count}")

        # 压缩统计
        print("\n--- 压缩策略统计 ---")
        total_proc = self.total_original_data_on_orbit_compressed + self.total_original_data_ground_computed
        if total_proc > 0.001:
            p_sat = (self.total_original_data_on_orbit_compressed / total_proc) * 100
            p_gnd = (self.total_original_data_ground_computed / total_proc) * 100
            print(f"  - 卫星压缩: {self.total_original_data_on_orbit_compressed/1e9:.2f} GB ({p_sat:.2f}%)")
            print(f"  - 地面处理: {self.total_original_data_ground_computed/1e9:.2f} GB ({p_gnd:.2f}%)")
        else:
            print("  - 无数据压缩记录。")

        # CSV 保存
        if self.event_log:
            log_filename = f"./output/event_log_{self.algorithm.__class__.__name__}.csv"
            try:
                with open(log_filename, "w", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=self.event_log[0].keys())
                    writer.writeheader()
                    writer.writerows(self.event_log)
                print(f"  日志已保存至 {log_filename}")
            except Exception as e:
                print(f"  日志保存失败: {e}")

    def run(self):
        """
        [保留] 标准运行入口
        """
        print(f"=== 仿真开始 (算法: {self.algorithm.__class__.__name__}) ===")
        start_time = time.time()

        while self.current_time < self.total_time:
            self.step()
            self.current_time += self.time_step
            if int(self.current_time) % (self.Td * 10) == 0 and self.Td * 10 > 0:
                print(f"  ...T = {self.current_time:.0f}s. 已完成: {self.completed_tasks_count}")

        print(f"\n=== 仿真循环结束 (耗时: {time.time() - start_time:.2f}s) ===")
        self.print_statistics()