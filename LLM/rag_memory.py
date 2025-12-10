
# LLM/rag_memory.py
import chromadb
from chromadb.utils import embedding_functions
import json
import os

class RAGMemory:
    def __init__(self, db_path="./data/chroma_db"):
        # 1. 确保持久化目录存在
        if not os.path.exists(db_path):
            os.makedirs(db_path)
            
        self.client = chromadb.PersistentClient(path=db_path)
        
        # 2. 加载本地 Embedding 模型
        print("[RAG] 正在加载本地 Embedding 模型...")
        self.ef = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )
        
        # 3. 获取或创建集合
        self.collection = self.client.get_or_create_collection(
            name="sagin_optimization_knowledge",
            embedding_function=self.ef,
            metadata={"hnsw:space": "cosine"}
        )
        
        print(f"[RAG] 知识库加载完毕，当前包含 {self.collection.count()} 条经验。")

    def add_golden_record(self, scenario_id, state_desc, best_weights, metrics):
        """
        [升级] 存入经验，支持更多维度的指标
        """
        meta = {
            # 策略权重
            "w_conflict": float(best_weights.get('conflict', 0.0)),
            "w_latency": float(best_weights.get('latency', 0.0)),
            "w_energy": float(best_weights.get('energy', 0.0)),
            
            # [新增] 核心性能指标
            "result_loss": float(metrics.get('loss_rate', 1.0)),
            "result_jfi": float(metrics.get('jfi', 0.0)),           # 公平性
            "result_offload": float(metrics.get('offload_ratio', 0.0)) # 卸载率
        }
        
        self.collection.upsert(
            documents=[state_desc],      
            metadatas=[meta],            
            ids=[scenario_id]            
        )
        # 打印日志稍微丰富一点
        print(f"   [RAG写入] {scenario_id} | Loss: {meta['result_loss']:.1%} | JFI: {meta['result_jfi']:.2f}")

    def retrieve_experience(self, current_state_text, top_k=3):
        """
        [升级] 检索经验，返回完整指标
        """
        count = self.collection.count()
        if count == 0:
            return []
            
        k = min(top_k, count)
        results = self.collection.query(
            query_texts=[current_state_text],
            n_results=k
        )
        
        experiences = []
        if results['documents']:
            for i in range(len(results['documents'][0])):
                doc = results['documents'][0][i]
                meta = results['metadatas'][0][i]
                dist = results['distances'][0][i]
                
                experiences.append({
                    "description": doc,
                    "weights": {
                        "conflict": meta['w_conflict'],
                        "latency": meta['w_latency'],
                        "energy": meta['w_energy']
                    },
                    # [新增] 返回多维指标
                    "outcome": {
                        "loss_rate": meta['result_loss'],
                        "jfi": meta.get('result_jfi', 0.0), # 使用 get 防止旧数据报错
                        "offload_ratio": meta.get('result_offload', 0.0)
                    },
                    "similarity": 1.0 - dist
                })
        
        return experiences

if __name__ == "__main__":
    mem = RAGMemory()
    print("RAG 模块升级测试通过。")