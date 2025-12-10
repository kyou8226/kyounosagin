# LLM/validator.py
import networkx as nx

class PlanValidator:
    def __init__(self, network_graph: nx.Graph):
        self.graph = network_graph
        self.valid_nodes = set(network_graph.nodes())

    def validate_instruction(self, task, strategy: dict) -> tuple:
        """验证单条指令的合法性"""
        # 1. 检查避让节点是否存在
        avoid_nodes = strategy.get('avoid_nodes', [])
        for node in avoid_nodes:
            if node not in self.valid_nodes:
                return False, f"节点 {node} 不存在"

        # 2. 检查物理连通性 (如果避开了这些节点，还通吗？)
        if avoid_nodes:
            available_nodes = [n for n in self.graph.nodes() if n not in avoid_nodes]
            subgraph = self.graph.subgraph(available_nodes)
            if task.src not in subgraph or task.dst not in subgraph:
                 return False, "避让策略导致源或目的不可达"
            if not nx.has_path(subgraph, task.src, task.dst):
                 return False, "避让策略导致物理断连"

        return True, "OK"

    def sanitize_plan(self, tasks, llm_json):
        """清洗计划，将非法指令降级为默认策略"""
        clean_plan = {}
        task_map = {t.task_id: t for t in tasks}
        
        for decision in llm_json:
            tid = decision.get('task_id')
            task = task_map.get(tid)
            if not task: continue
            
            is_valid, msg = self.validate_instruction(task, decision)
            if is_valid:
                clean_plan[tid] = decision
            else:
                print(f" [幻觉拦截] Task {tid}: {msg} -> 降级为默认 KSP")
                # 降级：走默认最短路
                clean_plan[tid] = {"task_id": tid, "strategy": "shortest", "avoid_nodes": []}
        return clean_plan