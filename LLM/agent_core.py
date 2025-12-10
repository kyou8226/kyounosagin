
# LLM/agent_core.py
import json
import traceback
import sys
import os
import csv
import asyncio
from typing import List, Dict, Any

from .async_executor import global_executor
from .tools import build_prompt
from .validator import PlanValidator
from .ga_optimizer import GeneticBatchOptimizer
from .rag_memory import RAGMemory 

try:
    from openai import AsyncOpenAI
except ImportError:
    print("Error: 'openai' library missing.")
    sys.exit(1)

class AgentCore:
    def __init__(self, api_key: str, adapter: Any, model_name="deepseek-chat"):
        self.model_name = model_name
        self.adapter = adapter
        self.validator = PlanValidator(adapter.graph)
        self.executor = global_executor 
        self.memory = RAGMemory() 
        
        self.client = AsyncOpenAI(
             api_key=api_key, 
             base_url="https://api.deepseek.com/v1" 
        )
        if not os.path.exists("output"): os.makedirs("output")

    async def _call_llm_async(self, prompt: str) -> str:
        try:
            response = await self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": "You are an expert in satellite edge computing and network resource optimization."},
                    {"role": "user", "content": prompt},
                ],
                response_format={"type": "json_object"}
            )
            return response.choices[0].message.content 
        except Exception as e:
            print(f"[LLM ERROR] {e}")
            return "{}"

    def parse_and_map_strategy(self, text: str) -> Dict[str, Any]:
        """解析策略"""
        try:
            decision = json.loads(text)
        except:
            return None

        weights = decision.get("weights")
        if not weights:
            ga_params = decision.get("ga_params", {})
            c_prio = ga_params.get("conflict_priority", "LOW")
            l_prio = ga_params.get("latency_priority", "HIGH")
            e_level = ga_params.get("energy_protection_level", "NONE")
            
            c_map = {"LOW": 1.0, "MEDIUM": 50.0, "HIGH": 200.0, "EXTREME": 400.0}
            l_map = {"LOW": 1.0, "MEDIUM": 20.0, "HIGH": 50.0}
            e_map = {"NONE": 0.1, "CONSERVATIVE": 20.0, "STRICT": 100.0}
            
            weights = {
                "conflict": c_map.get(c_prio, 1.0),
                "latency": l_map.get(l_prio, 20.0),
                "energy": e_map.get(e_level, 0.1)
            }
        
        return {
            "mode": decision.get("mode", "GA_OPTIMIZATION"),
            "weights": weights,
            "avoid_nodes": decision.get("avoid_nodes", [])
        }

    def _execute_ga(self, tasks, weights, avoid_nodes, current_time):
        """执行 GA 优化"""
        candidates_map = {}
        for t in tasks:
            raw_paths = self.adapter.path_gen.generate_candidates(t.src, t.dst, avoid_nodes=avoid_nodes)
            path_infos = []
            for p in raw_paths:
                (f_split, lat, chunk, _, sim_comm_slots, _) = self.adapter.sim.algorithm._calculate_path_schedule(
                    p, t, current_time
                )
                if chunk > 0.001:
                    comp_node = list(f_split.keys())[0] if f_split else "None"
                    comm_cost = sum([end-start for start, end in sim_comm_slots.values()])
                    eng_cost = 0.0 
                    path_infos.append({
                        'path': p, 'latency': lat, 
                        'energy_cost': eng_cost, 'comm_cost': comm_cost, 
                        'compute_node': comp_node
                    })
            if path_infos:
                candidates_map[t.task_id] = path_infos
        
        if not candidates_map: return {}
            
        ga = GeneticBatchOptimizer(generations=50) 
        valid_task_ids = list(candidates_map.keys())
        
        # [修改] 构建 tasks_map 并传入
        tasks_map = {t.task_id: t for t in tasks}
        best_plan = ga.optimize(valid_task_ids, candidates_map, weights, current_time, tasks_map)
        return best_plan

    def plan_batch(self, tasks, health_report, trend_report, history_feedback):
        print(f"    [Agent Call] Processing {len(tasks)} tasks...")
        
        # 1. 术语对齐
        task_features = []
        if tasks:
            avg_size = sum(t.original_data_size for t in tasks) / len(tasks)
            avg_workload = sum(t.compute_workload for t in tasks) / len(tasks)
            
            if avg_size > 10e9: 
                task_features.append("大规模数据回传")
            
            if avg_workload > 100.0: 
                task_features.append("计算密集型突发")
            elif avg_workload < 10.0 and avg_size > 10e9:
                task_features.append("带宽受限场景")
                
            if any(t.priority >= 3 for t in tasks):
                task_features.append("包含高时效急件")

        feature_desc = "，".join(task_features) if task_features else "常规混合流量"
        query_text = f"当前网络状态: {health_report}。流量模式呈现 {trend_report} 及 {feature_desc} 特征。"
        
        # 2. [核心修改] RAG 检索与上下文构建
        retrieved = self.memory.retrieve_experience(query_text, top_k=2)
        
        rag_context = ""
        if retrieved:
            rag_context = "\n[Historical Expert Strategy]:\n"
            for i, exp in enumerate(retrieved):
                # 提取多维指标
                loss = exp['outcome'].get('loss_rate', 1.0)
                jfi = exp['outcome'].get('jfi', 0.0)
                offload = exp['outcome'].get('offload_ratio', 0.0)
                
                # 构建更丰富的提示语，引导 LLM 关注公平性和卸载
                rag_context += (
                    f"Case {i+1} (Sim {exp['similarity']:.2f}):\n"
                    f"  - Scenario: '{exp['description']}'\n"
                    f"  - Strategy: Weights {exp['weights']}\n"
                    f"  - Outcome: Loss {loss:.1%}, Fairness(JFI) {jfi:.2f}, Offload Ratio {offload:.1%}.\n"
                )
            print(f"    [RAG Hit] Found {len(retrieved)} cases. Top1 JFI: {retrieved[0]['outcome'].get('jfi', 0):.2f}")
        else:
            print("    [RAG Miss] Using general reasoning.")

        # 3. 构建 Prompt
        prompt = build_prompt(tasks, health_report, trend_report, history_feedback, rag_context)

        # 4. 调用 LLM
        async def _task():
            return await self._call_llm_async(prompt)
        
        try:
            raw_output = self.executor.submit(_task())
            
            # 日志记录
            with open("llm_raw_response_log.txt", "a", encoding="utf-8") as f:
                f.write("\n" + "="*60 + "\n")
                f.write(f"--- Time: {self.adapter.sim.current_time}s ---\n")
                f.write(f"[Query]: {query_text}\n")
                f.write(f"[RAG Context]:\n{rag_context.strip()}\n")
                f.write(f"[LLM Response]:\n{raw_output}\n")

            # 记录 CSV
            csv_log_file = "output/rag_retrieval_log.csv"
            file_exists = os.path.isfile(csv_log_file)
            with open(csv_log_file, "a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                if not file_exists:
                    writer.writerow(["Time", "Query", "Hit_Count", "Top1_Sim", "Top1_Loss", "Top1_JFI"])
                
                top1_sim = retrieved[0]['similarity'] if retrieved else 0.0
                top1_loss = retrieved[0]['outcome'].get('loss_rate', -1) if retrieved else -1
                top1_jfi = retrieved[0]['outcome'].get('jfi', -1) if retrieved else -1
                
                writer.writerow([self.adapter.sim.current_time, query_text, len(retrieved), f"{top1_sim:.4f}", f"{top1_loss:.4f}", f"{top1_jfi:.4f}"])

            strategy = self.parse_and_map_strategy(raw_output)
            if not strategy: return {}
            
            mode = strategy['mode']
            weights = strategy['weights']
            avoid = strategy['avoid_nodes']
            
            print(f"    [Decision] Weights: {weights}")
            
            final_plan_map = {}
            if mode == "GA_OPTIMIZATION":
                ga_result = self._execute_ga(tasks, weights, avoid, self.adapter.sim.current_time)
                for tid, info in ga_result.items():
                    final_plan_map[tid] = {"task_id": tid, "strategy": "GA", "path": info['path'], "avoid_nodes": avoid}
            else:
                for t in tasks:
                    final_plan_map[t.task_id] = {"task_id": t.task_id, "strategy": "DIRECT", "path": [], "avoid_nodes": avoid}

            return final_plan_map

        except Exception as e:
            traceback.print_exc()
            return {}