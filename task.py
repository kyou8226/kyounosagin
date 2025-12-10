# task.py
import csv

class Task:
    def __init__(self, task_id, src, dst, data_size, priority, creation_time, deadline=0, description="", compression_ratio=0.01):
        self.task_id = task_id
        self.src = src
        self.dst = dst
        self.original_data_size = float(data_size)
        self.remaining_data_size = float(data_size)
        self.priority = int(priority)
        self.creation_time = float(creation_time)
        self.deadline = float(deadline)
        self.description = description
        
        self.compression_ratio = float(compression_ratio)
        self.compute_workload = 20.0
        
        # --- 规划结果 (每轮重置) ---
        self.path = []
        self.planned_chunk_size = 0.0
        self.calculated_latency = 0.0
        self.planned_compute_slots = {}
        self.planned_comm_slots = {}
        self.planned_energy_costs = {}
        self.compute_split = {}
        self.compression_type_this_chunk = "none"
        
        # --- 历史统计 (永久保留) ---
        self.completed = False
        # 记录格式: [(arrival_time, chunk_size, latency), ...]
        self.data_arrivals_log = [] 

    # def ready_to_send(self, current_time):
    #     return current_time >= self.creation_time and not self.completed and self.remaining_data_size > 0.001
    def ready_to_send(self, current_time):
        # 增加超时机制 (TTL)
        # 如果当前时间超过了 deadline，不仅不发送，还应该被标记为"超时失败"
        if self.deadline > 0 and current_time > self.deadline:
            return False
            
        return current_time >= self.creation_time and not self.completed and self.remaining_data_size > 0.001

    def reset_for_new_planning(self):
        """
       仅重置本轮规划所需的临时变量，保留 data_arrivals_log
        """
        self.path = []
        self.planned_chunk_size = 0.0
        self.calculated_latency = 0.0
        self.planned_compute_slots = {}
        self.planned_comm_slots = {}
        self.planned_energy_costs = {}
        self.compute_split = {}
        self.compression_type_this_chunk = "none"

# load_tasks_from_csv 保持不变，略去以节省篇幅
def load_tasks_from_csv(filename, Td, compute_workload_default, compression_ratio_default):
    tasks = []
    try:
        with open(filename, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                c_ratio = float(row.get('compression_ratio', compression_ratio_default))
                c_workload = float(row.get('compute_workload', compute_workload_default))
                t = Task(
                    task_id=int(row['task_id']),
                    src=row['src'],
                    dst=row['dst'],
                    data_size=float(row['data_size']),
                    priority=int(row['priority']),
                    creation_time=float(row['start_time']),
                    deadline=float(row.get('deadline', 0)),
                    description=row.get('description', ""),
                    compression_ratio=c_ratio
                )
                t.compute_workload = c_workload
                tasks.append(t)
    except Exception as e:
        print(f"加载任务文件 {filename} 失败: {e}")
    return tasks