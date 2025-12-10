# verify_rag_content.py
from LLM.rag_memory import RAGMemory
import json

def inspect_knowledge_base():
    mem = RAGMemory()
    
    # 随机取一条数据看看
    # peek() 方法取决于 chromadb 版本，这里用 get() 取前1条
    data = mem.collection.get(limit=1)
    
    if not data['ids']:
        print("数据库为空")
        return

    
    print(f"1. [Input/Key] 存入的描述 (State):")
    print(f"   \"{data['documents'][0]}\"")
    
    print(f"\n2. [Output/Value] 存入的元数据 (Policy):")
    print(json.dumps(data['metadatas'][0], indent=4))


    


if __name__ == "__main__":
    inspect_knowledge_base()