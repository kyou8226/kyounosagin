import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

# --- 配置 ---
RESULT_DIR = "./output"
ALGORITHMS = {
    "KSP": {"color": "#1f77b4", "label": "KSP (Baseline)"},
    "PureGA": {"color": "#ff7f0e", "label": "GA (No LLM)"},
    # 如果跑了 RAG 也可以加上
     "RAG": {"color": "#2ca02c", "label": "RAG-Agent"}
}

def load_data(file_type):
    data = {}
    for algo in ALGORITHMS:
        path = os.path.join(RESULT_DIR, f"{file_type}_{algo}.csv")
        if os.path.exists(path):
            data[algo] = pd.read_csv(path)
        else:
            print(f"Warning: {path} not found.")
    return data

def plot_path_metrics(path_dfs):
    """画路径特征对比图 (跳数 & 延迟结构)"""
    # 合并数据
    combined = []
    for algo, df in path_dfs.items():
        df = df.copy()
        df['Algorithm'] = ALGORITHMS[algo]['label']
        combined.append(df)
    
    if not combined: return
    df_all = pd.concat(combined)

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # 1. 跳数分布 (Boxplot)
    sns.boxplot(x='Algorithm', y='HopCount', data=df_all, ax=axes[0], palette=[v['color'] for v in ALGORITHMS.values()])
    axes[0].set_title("Path Length Distribution (Hops)")
    axes[0].set_ylabel("Hop Count")
    
    # 2. 延迟结构 (Violin Plot: Prop vs Queue)
    # 需要变换数据结构方便画图
    df_melt = df_all.melt(id_vars=['Algorithm'], value_vars=['PropDelay', 'QueueDelay'], var_name='DelayType', value_name='Time(s)')
    sns.violinplot(x='Algorithm', y='Time(s)', hue='DelayType', data=df_melt, split=True, ax=axes[1], inner="quart")
    axes[1].set_title("Latency Composition: Physical vs Queuing")
    axes[1].set_ylim(bottom=0)
    
    # 3. 总延迟 CDF
    for algo in ALGORITHMS:
        if algo in path_dfs:
            sns.ecdfplot(data=path_dfs[algo], x="TotalLatency", ax=axes[2], 
                         color=ALGORITHMS[algo]['color'], label=ALGORITHMS[algo]['label'], linewidth=2)
    axes[2].set_title("Total Latency CDF")
    axes[2].set_xlabel("Latency (s)")
    axes[2].legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(RESULT_DIR, "comparison_path_metrics.png"), dpi=300)
    print("已保存: comparison_path_metrics.png")

def plot_link_load_balance(link_dfs):
    """画链路负载均衡对比 (Gini系数 & Lorenz曲线)"""
    fig, ax = plt.subplots(1, 1, figsize=(8, 8))
    
    # 添加对角线 (绝对均衡)
    ax.plot([0, 1], [0, 1], 'k--', label="Perfect Balance")
    
    metrics = []
    
    for algo, df in link_dfs.items():
        # 过滤掉流量为0的链路（可选，这里保留以看整体利用率）
        traffic = df['TotalTraffic_GB'].sort_values().values
        # 归一化
        traffic_sum = traffic.sum()
        if traffic_sum == 0: continue
        
        # 计算 Lorenz Curve
        n = len(traffic)
        lorenz_curve = np.cumsum(traffic) / traffic_sum
        xaxis = np.arange(1, n + 1) / n
        
        # 计算 Gini 系数
        area_under_curve = np.trapz(lorenz_curve, dx=1/n)
        gini = 1 - 2 * area_under_curve
        
        metrics.append(f"{ALGORITHMS[algo]['label']}: Gini={gini:.3f}")
        
        ax.plot(xaxis, lorenz_curve, color=ALGORITHMS[algo]['color'], 
                label=f"{ALGORITHMS[algo]['label']} (Gini={gini:.2f})", linewidth=2)

    ax.set_title("Link Load Balance (Lorenz Curve)")
    ax.set_xlabel("Cumulative Share of Links")
    ax.set_ylabel("Cumulative Share of Traffic")
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(RESULT_DIR, "comparison_load_balance.png"), dpi=300)
    print("已保存: comparison_load_balance.png")
    print("负载均衡性指标:", metrics)

def main():
    print("正在加载数据...")
    path_data = load_data("path_stats")
    link_data = load_data("link_stats")
    
    if not path_data or not link_data:
        print("错误: 缺少必要的CSV文件，请先运行 main_ksp.py 和 main_no_llm.py")
        return

    # 设置绘图风格
    sns.set_theme(style="whitegrid")
    
    plot_path_metrics(path_data)
    plot_link_load_balance(link_data)
    
    print("绘图完成。")

if __name__ == "__main__":
    main()