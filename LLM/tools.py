

# LLM/tools.py
import json

def build_prompt(tasks, health_report, trend_report, history_feedback, rag_context=""):
    """
    构建包含 RAG 上下文的 Prompt 
    """
    task_count = len(tasks)
    avg_size = sum(t.original_data_size for t in tasks) / task_count if task_count > 0 else 0
    avg_load = sum(t.compute_workload for t in tasks) / task_count if task_count > 0 else 0
    
    task_summary = (
        f"Total Tasks: {task_count}. Characteristics: Avg Size {avg_size/1e9:.2f}GB, "
        f"Avg Workload {avg_load:.1f} (GFLOPs/GB)."
    )
    
    # [修复] f-string 中 JSON 的大括号必须双写 {{ }} 进行转义
    system_prompt = f"""
You are the central decision engine for a Satellite Edge Computing Network (SAGIN).
Your goal is to optimize the routing strategy for a batch of {task_count} tasks.
You control the "Genetic Algorithm (GA)" by tuning its penalty weights.

[Context]
1. Network Health: {health_report}
2. Traffic Pattern: {trend_report}
3. Task Profile: {task_summary}
4. Last Feedback: {history_feedback}

{rag_context}

[Optimization Guidelines]
- To improve FAIRNESS (JFI): Increase 'conflict' weight (e.g., > 100.0) to force load balancing.
- To reduce LATENCY: Increase 'latency' weight, but risk congestion.
- To save ENERGY: Increase 'energy' weight.

[Output Requirement]
Return a JSON object ONLY. No markdown, no explanations.
Format:
{{
    "mode": "GA_OPTIMIZATION",
    "weights": {{
        "conflict": <float 0-500>,
        "latency": <float 0-200>,
        "energy": <float 0-200>
    }},
    "avoid_nodes": [<list of strings>]
}}
"""
    return system_prompt