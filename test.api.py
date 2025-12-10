import sys

try:
    from llama_index.llms.openai_like import OpenAILike
except ImportError:
    print("错误: 未找到 llama-index 包。请运行: pip install llama-index-llms-openai-like")
    sys.exit(1)

# 使用您 main_agent.py 中的配置
API_KEY = "sk-1b80d40868fb47668c075a368d5c420e" 
API_BASE = "https://api.deepseek.com/v1"
MODEL_NAME = "deepseek-chat"

def test_connection():
    print(f"--- 开始 API 连接测试 ---")
    print(f"URL: {API_BASE}")
    print(f"Model: {MODEL_NAME}")
    print(f"Key: {API_KEY[:6]}******{API_KEY[-4:]}")
    print("-" * 30)

    try:
        # 1. 初始化 LLM
        llm = OpenAILike(
            api_key=API_KEY,
            model=MODEL_NAME,
            api_base=API_BASE,
            is_chat_model=True,
            temperature=0.1,
            max_tokens=50
        )
        
        # 2. 发送简单请求
        print("正在发送请求: 'Hello, are you online?' ...")
        response = llm.complete("Hello, are you online? Please reply with 'Yes, connection successful'.")
        
        # 3. 输出结果
        print("\n✅ [测试成功]")
        print(f"来自 API 的回复:\n{response}")
        
    except Exception as e:
        print("\n❌ [测试失败]")
        print(f"错误详情: {e}")
        
        # 常见错误诊断
        error_str = str(e)
        if "401" in error_str:
            print("诊断: API Key 无效或过期。")
        elif "404" in error_str:
            print("诊断: API Base URL 错误或模型名称错误。")
        elif "402" in error_str:
            print("诊断: 账户余额不足。")
        elif "Connection" in error_str:
            print("诊断: 网络连接问题 (DNS/防火墙/代理)。")

if __name__ == "__main__":
    test_connection()