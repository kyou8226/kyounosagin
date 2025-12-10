# LLM/plot_results.py
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import sys

# --- 绘图风格设置 ---
# 使用通用的 seaborn 样式
plt.style.use('seaborn-v0_8-whitegrid')
# 字体设置：优先使用 Arial，如果没有则回退到 sans-serif
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'SimHei'] 
plt.rcParams['axes.unicode_minus'] = False # 解决负号显示问题

def plot_paper_figures(csv_path):
    if not os.path.exists(csv_path):
        print(f"错误: 找不到数据文件 {csv_path}。请先运行 merge_results.py 合并数据。")
        return

    # 1. 读取数据
    print(f"正在读取数据: {csv_path} ...")
    try:
        df = pd.read_csv(csv_path)
    except Exception as e:
        print(f"读取失败: {e}")
        return
    
    # 2. 定义绘图配置
    # 方法顺序：RAG (红) -> NO_RAG (橙) -> GA (蓝) -> KSP (灰)
    methods_order = ["RAG", "NO_RAG", "GA", "KSP"]
    
    colors = {
        "RAG": "#D62728",    # Brick Red
        "NO_RAG": "#FF7F0E", # Safety Orange
        "GA": "#1F77B4",     # Muted Blue
        "KSP": "#7F7F7F"     # Middle Gray
    }
    
    # 12 个子图配置 (Metric Key, Y-Label, Title)
    subplots_config = [
        # Row 1: 核心效能
        ("loss", "Loss Rate", "Packet Loss Rate (Lower is Better)"),
        ("th", "Throughput (GB)", "Total Throughput (Higher is Better)"),
        ("latency", "Latency (s)", "Avg End-to-End Latency"),
        
        # Row 2: 质量与效率
        ("jfi", "JFI Index", "Fairness Index (Higher is Better)"),
        ("hops", "Hop Count", "Avg Path Length"),
        ("ee", "Energy Eff. (Mb/J)", "Energy Efficiency (Higher is Better)"),
        
        # Row 3: 计算与能量
        ("comp_util", "Util. Ratio", "Compute Utilization"),
        ("offload_ratio", "Offload Ratio", "Compute Offloading Ratio"),
        ("energy_rate", "Depletion Rate", "Energy Consumption Ratio"),
        
        # Row 4: 链路健康度
        ("link_util_avg", "Avg Util.", "Avg Link Utilization"),
        ("link_util_max", "Max Util.", "Max Link Utilization (Bottleneck)"),
        ("link_util_std", "Load Std Dev", "Load Balancing (Lower is Better)")
    ]

    # 3. 创建画布 (4行 x 3列)
    fig, axes = plt.subplots(4, 3, figsize=(18, 20))
    axes = axes.flatten() 

    # 4. 循环绘制每个子图
    for i, (metric, ylabel, title) in enumerate(subplots_config):
        ax = axes[i]
        
        # 筛选当前指标的数据
        data = df[df['Metric'] == metric]
        
        if data.empty:
            ax.text(0.5, 0.5, 'No Data', ha='center', va='center', color='red')
            ax.set_title(title + " [Missing]")
            continue

        means = []
        stds = []
        bar_colors = []
        
        # 按固定顺序提取数据，确保颜色对应正确
        for method in methods_order:
            row = data[data['Method'] == method]
            if not row.empty:
                # 如果有多个场景，这里默认取所有场景的平均值 (Global Average)
                # 或者你可以修改逻辑只画特定场景
                # 这里假设 csv 里每个 method 只有一行汇总数据 (merge 后的结果)
                # 如果有多行(多场景)，我们取 mean()
                means.append(row['Mean'].mean())
                stds.append(row['Std'].mean())
                bar_colors.append(colors.get(method, "#333333"))
            else:
                means.append(0)
                stds.append(0)
                bar_colors.append("#CCCCCC") # 缺失数据用浅灰

        x_pos = range(len(methods_order))
        
        # 绘制柱状图
        bars = ax.bar(x_pos, means, yerr=stds, align='center', 
                      alpha=0.85, color=bar_colors, capsize=5, width=0.6, edgecolor='black', linewidth=0.5)

        # 样式微调
        ax.set_ylabel(ylabel, fontsize=11, fontweight='bold')
        ax.set_title(title, fontsize=12, fontweight='bold', pad=10)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(methods_order, fontsize=10, fontweight='bold')
        ax.grid(axis='y', linestyle='--', alpha=0.5)

        # [核心优化] 智能数值标注
        for bar in bars:
            height = bar.get_height()
            if height > 0.00001: # 忽略极小值
                # 根据指标类型决定格式
                if metric in ['loss', 'comp_util', 'offload_ratio', 'energy_rate', 'link_util_avg', 'link_util_max']:
                    # 百分比格式 (0.123 -> 12.3%)
                    label_text = f"{height*100:.1f}%"
                elif metric in ['th', 'ee']:
                    # 大数值，取整
                    label_text = f"{int(height)}"
                elif metric == 'jfi':
                    # JFI 保留3位
                    label_text = f"{height:.3f}"
                elif metric in ['link_util_std']:
                     # 科学计数法或微小小数
                     label_text = f"{height:.1e}" if height < 0.001 else f"{height:.3f}"
                else:
                    # 默认 (Latency, Hops) 保留2位
                    label_text = f"{height:.2f}"
                
                # 放置标签
                ax.text(bar.get_x() + bar.get_width()/2., 
                        height + (max(means)*0.01), # 稍微高一点点
                        label_text,
                        ha='center', va='bottom', fontsize=9, color='black', fontweight='bold')

    plt.tight_layout()
    
    # 保存结果
    save_dir = "./output/plots"
    if not os.path.exists(save_dir): os.makedirs(save_dir)
    
    save_path = os.path.join(save_dir, "experiment_results_v2.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\n[Success] 绘图完成！图片已保存至: {save_path}")

if __name__ == "__main__":
    # 默认读取合并后的文件
    csv_file = "./output/experiment_v1_summary.csv"
    plot_paper_figures(csv_file)