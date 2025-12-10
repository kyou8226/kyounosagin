# LLM/adapter.py
import networkx as nx
import numpy as np
from collections import deque
class SimulationAdapter:
    def __init__(self, simulator, path_generator):
        self.sim = simulator
        self.path_gen = path_generator
        
        # 缓存上一帧的状态
        self._last_snapshot_time = -1.0
        self._cached_snapshot = None
        
        # [新增] 流量预测器内存 (滑动窗口)
        # 记录过去 10 个时间步的 (Time, Max_Queue_Time)
        self.history_window = deque(maxlen=10)
        self.alpha = 0.3 # EWMA 平滑因子

    def update_history(self):
        """
        [新增] 在仿真循环的每一物理步调用，用于积累历史数据
        """
        current_t = self.sim.current_time
        
        # 1. 获取当前全网最严重的排队时间 (作为拥堵指标)
        max_wait = 0.0
        for edge in self.sim.edges:
            if edge.queue:
                last_end = sorted(edge.queue, key=lambda x: x[1])[-1][1]
                wait = last_end - current_t
                if wait > max_wait: max_wait = wait
        
        # 2. 存入历史 (去噪)
        # 如果历史为空，直接存；否则计算 EWMA 平滑值
        if not self.history_window:
            smooth_val = max_wait
        else:
            last_smooth = self.history_window[-1][1]
            smooth_val = self.alpha * max_wait + (1 - self.alpha) * last_smooth
            
        self.history_window.append((current_t, smooth_val))

    def _predict_trend(self) -> str:
        """
        [新增] 基于历史数据预测未来趋势
        """
        if len(self.history_window) < 5:
            return "趋势样本不足"
            
        # 计算最近几个点的斜率 (简单线性拟合)
        times = np.array([x[0] for x in self.history_window])
        values = np.array([x[1] for x in self.history_window])
        
        # 归一化时间，防止数值过大
        t_norm = times - times[0]
        if t_norm[-1] == 0: return "趋势平稳"
        
        # 拟合斜率 k
        slope, _ = np.polyfit(t_norm, values, 1)
        current_val = values[-1]
        
        prediction = ""
        if slope > 0.5: # 每秒排队增加 0.5秒 -> 激增
            prediction = f"[⚠️预警] 拥堵呈指数级恶化 (斜率+{slope:.2f})，预计60s后瘫痪！"
        elif slope > 0.1:
            prediction = f"[趋势] 拥堵正在缓慢上升 (斜率+{slope:.2f})。"
        elif slope < -0.1:
            prediction = f"[趋势] 拥堵正在缓解。"
        else:
            prediction = "趋势平稳。"
            
        if current_val > 120.0 and slope > 0:
            prediction += " **必须立即启用强力避让策略！**"
            
        return prediction

    def _capture_snapshot(self, tasks):
        """
        [核心改造] 生成结构化元数据 + 自然语言报告
        这是 Adapter 的大脑，负责将物理状态翻译成 RAG 可索引的特征。
        """
        current_t = self.sim.current_time
        
        # 如果时间没变，直接返回缓存 (性能优化)
        if current_t == self._last_snapshot_time and self._cached_snapshot:
            return self._cached_snapshot

        # --- 1. 故障扫描 (Fault Analysis) ---
        failed_nodes = []
        low_battery_nodes = []
        
        for n_id, node in self.sim.nodes.items():
            # 硬故障 (Hard Failure)
            if getattr(node, 'status', 'Nominal') == 'FAILED':
                failed_nodes.append(n_id)
            # 软故障 (Energy Depletion)
            elif node.node_type == 'satellite':
                pct = node.energy / node.energy_capacity
                if pct < 0.2:
                    low_battery_nodes.append(n_id)
        
        # 故障元数据分类
        fault_type = "NONE"
        if len(failed_nodes) == 1: fault_type = "SINGLE_FAIL"
        elif len(failed_nodes) > 1: fault_type = "MULTI_FAIL"
        
        # --- 2. 拥堵扫描 (Congestion Analysis) ---
        max_wait = 0.0
        congested_links = []
        
        for edge in self.sim.edges:
            if edge.queue:
                last_tx_end = sorted(edge.queue, key=lambda x: x[1])[-1][1]
                wait = last_tx_end - current_t
                if wait > max_wait: max_wait = wait
                if wait > 30.0:
                    congested_links.append(f"{edge.src}->{edge.dst}(+{wait:.0f}s)")
        
        # 拥堵元数据分级
        if max_wait < 30.0: cong_level = "NORMAL"
        elif max_wait < 120.0: cong_level = "HIGH"
        else: cong_level = "CRITICAL"  # >120s 属于严重拥堵，必须绕行

        # --- 3. 流量指纹 (Traffic Fingerprinting) ---
        total_load = sum(t.remaining_data_size for t in tasks) if tasks else 0
        dst_counts = {}
        for t in tasks: dst_counts[t.dst] = dst_counts.get(t.dst, 0) + 1
        
        # 简单判定热点：单一目的地占30%以上
        is_hotspot = False
        hotspot_target = "NONE"
        if tasks:
            most_common = max(dst_counts.items(), key=lambda x: x[1])
            if most_common[1] > len(tasks) * 0.3:
                is_hotspot = True
                hotspot_target = most_common[0]
        
        traffic_pattern = "HOTSPOT" if is_hotspot else "SCATTERED"
        if total_load > 500e9: load_level = "BURST"
        elif total_load > 100e9: load_level = "HEAVY"
        else: load_level = "LIGHT"

        # --- 4. 构建输出对象 ---
        snapshot = {
            # === 给 RAG 索引用的结构化元数据 (Metadata) ===
            "metadata": {
                "fault_type": fault_type,       # NONE, SINGLE_FAIL, MULTI_FAIL
                "fault_targets": ",".join(sorted(failed_nodes)), # "S5,S12"
                "congestion_level": cong_level, # NORMAL, HIGH, CRITICAL
                "traffic_pattern": traffic_pattern, # SCATTERED, HOTSPOT
                "load_level": load_level,       # LIGHT, HEAVY, BURST
                "has_anomaly": (len(failed_nodes) > 0 or max_wait > 30.0 or total_load > 500e9)
            },
            
            # === 给 LLM 看的自然语言描述 (Narrative) ===
            "text_report": {
                "health": [],
                "trend": []
            }
        }

        # 生成自然语言报告 (兼容旧逻辑)
        # Health Report
        if failed_nodes: snapshot["text_report"]["health"].append(f"[严重故障] 节点失效: {', '.join(failed_nodes)}")
        if low_battery_nodes: snapshot["text_report"]["health"].append(f"[能量告警] 低电量: {', '.join(low_battery_nodes[:5])}")
        if congested_links: snapshot["text_report"]["health"].append(f"[链路拥堵] {', '.join(congested_links[:3])}...")
        if not snapshot["text_report"]["health"]: snapshot["text_report"]["health"].append("网络状态平稳")

        # Trend Report
        desc = "流量分布均匀"
        if is_hotspot: desc = f"流量向 {hotspot_target} 汇聚(热点)"
        snapshot["text_report"]["trend"].append(f"{desc}，当前负载: {load_level} ({total_load/1e9:.1f}GB)")

        # 更新缓存
        self._last_snapshot_time = current_t
        self._cached_snapshot = snapshot
        return snapshot

    # ==========================================
    # 对外兼容接口 (Facade Methods)
    # ==========================================

    def detect_anomaly(self, tasks) -> tuple:
        """
        判断是否需要触发 Agent
        """
        snap = self._capture_snapshot(tasks)
        meta = snap["metadata"]
        
        if meta["has_anomaly"]:
            reasons = []
            if meta["fault_type"] != "NONE": reasons.append(f"故障({meta['fault_targets']})")
            if meta["congestion_level"] != "NORMAL": reasons.append(f"拥堵({meta['congestion_level']})")
            if meta["load_level"] == "BURST": reasons.append("突发流量")
            return True, ", ".join(reasons)
        
        return False, "网络平稳"

    def get_realtime_health_report(self) -> str:
        """返回 LLM 可读的健康报告"""
        # 注意：这里假设外部在调用此方法前已经调用过 detect_anomaly 或传入了 tasks，
        # 如果没有，可能会使用上一帧的缓存。为了安全，通常和 tasks 绑定调用。
        # 既然接口签名不带 tasks，我们只能利用缓存或重新获取空tasks snapshot
        if self._cached_snapshot:
            return "；".join(self._cached_snapshot["text_report"]["health"])
        return "数据未更新"

    def analyze_traffic_trend(self, tasks) -> str:
        """
        [修改] 返回包含预测信息的流量趋势报告
        """
        # 1. 获取原有的静态快照
        snap = self._capture_snapshot(tasks)
        base_trend = "；".join(snap["text_report"]["trend"])
        
        # 2. 获取动态预测
        prediction = self._predict_trend()
        
        # 3. 合并
        full_report = f"{base_trend}。{prediction}"
        return full_report

    def get_structured_metadata(self, tasks=None):
        """
        [新增接口] 获取结构化元数据，供 DataFactory 存入 RAG
        """
        # 如果传入了 tasks 则更新，否则尝试返回缓存
        if tasks is not None:
            snap = self._capture_snapshot(tasks)
        elif self._cached_snapshot:
            snap = self._cached_snapshot
        else:
            return {}
            
        return snap["metadata"]