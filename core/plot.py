import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

# 设置绘图风格，适合学术论文
plt.style.use('default')
# 尝试设置字体以支持可能的中文字符，并优化数学公式显示
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'SimHei'] 
plt.rcParams['axes.unicode_minus'] = False 
plt.rcParams['mathtext.fontset'] = 'cm' 

def generate_network_topology():
    """生成网络拓扑结构图 (Figure 1)"""
    print("正在生成网络拓扑图 (Figure 1)...")
    
    G = nx.DiGraph()
    
    # 定义节点位置
    pos = {
        'Start': (0, 1),
        'A': (1, 2),
        'B': (1, 0),
        'End': (2, 1)
    }
    
    # 添加边和标签
    edges = [
        ('Start', 'A', 'Link 1\n(High Capacity)'),
        ('Start', 'B', 'Link 2\n(Long Dist)'),
        ('A', 'B', 'Link 3\n(Shortcut)'),
        ('A', 'End', 'Link 4\n(Long Dist)'),
        ('B', 'End', 'Link 5\n(High Capacity)')
    ]
    
    for u, v, label in edges:
        G.add_edge(u, v, label=label)
        
    plt.figure(figsize=(10, 6))
    
    # 绘制节点
    nx.draw_networkx_nodes(G, pos, node_size=2000, node_color='white', edgecolors='black', linewidths=1.5)
    nx.draw_networkx_labels(G, pos, font_size=12, font_weight='bold')
    
    # 绘制边
    nx.draw_networkx_edges(G, pos, width=2, arrowsize=20, arrowstyle='-|>', connectionstyle="arc3,rad=0.0")
    
    # 绘制边标签
    edge_labels = {(u, v): d['label'] for u, v, d in G.edges(data=True)}
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_size=9, bbox=dict(facecolor='white', edgecolor='none', alpha=0.8))
    
    plt.title("Braess's Paradox Network Topology", fontsize=14, pad=20)
    plt.axis('off')
    plt.tight_layout()
    plt.savefig('network_topology.png', dpi=300, bbox_inches='tight')
    print("已保存: network_topology.png")
    plt.close()

def generate_convergence_curve():
    """生成算法收敛曲线 (Figure 2)"""
    print("正在生成收敛曲线 (Figure 2)...")
    
    # --- 简化的 MSA 算法模拟 (必须与模拟器参数一致) ---
    demand = 4000
    
    # Link 数据结构: [capacity, t0, flow]
    # 关键参数设置：t0=25 确保曲线有震荡收敛效果
    links_data = [
        {'id': 'O-A', 'cap': 2000, 't0': 10, 'flow': 0}, 
        {'id': 'O-B', 'cap': 4000, 't0': 25, 'flow': 0}, # Modified: 45 -> 25
        {'id': 'A-B', 'cap': 2000, 't0': 0,  'flow': 0}, 
        {'id': 'A-E', 'cap': 4000, 't0': 25, 'flow': 0}, # Modified: 45 -> 25
        {'id': 'B-E', 'cap': 2000, 't0': 10, 'flow': 0}  
    ]
    
    # BPR 函数: t = t0 * (1 + 0.15 * (flow/cap)^4)
    def get_cost(link, flow):
        return link['t0'] * (1 + 0.15 * (flow / link['cap'])**4)
    
    # 路径定义 (基于 links_data 的索引)
    # 0: O-A, 1: O-B, 2: A-B, 3: A-E, 4: B-E
    paths = [
        [0, 3],       # Path 1: O -> A -> E
        [1, 4],       # Path 2: O -> B -> E
        [0, 2, 4]     # Path 3: O -> A -> B -> E (捷径)
    ]
    
    iterations = []
    avg_costs = []
    
    # 开始迭代 (50次)
    for n in range(1, 51):
        # 1. 更新当前路段 Cost
        current_link_costs = [get_cost(l, l['flow']) for l in links_data]
        
        # 2. 计算各路径总 Cost
        path_costs = []
        for p_indices in paths:
            c = sum(current_link_costs[i] for i in p_indices)
            path_costs.append(c)
            
        # 3. 寻找最短路径 (全有全无分配基础)
        min_cost = min(path_costs)
        min_path_idx = path_costs.index(min_cost)
        
        # 计算辅助流量 (Auxiliary Flow)
        aux_flows = [0] * 5
        for link_idx in paths[min_path_idx]:
            aux_flows[link_idx] = demand
            
        # 4. MSA 流量更新: x(n+1) = (1-1/n)*x(n) + (1/n)*y(n)
        step = 1 / n
        total_system_time = 0
        
        for i, link in enumerate(links_data):
            # 更新流量
            link['flow'] = (1 - step) * link['flow'] + step * aux_flows[i]
            
            # 计算更新后的 Cost 用于统计指标
            cost = get_cost(link, link['flow'])
            total_system_time += link['flow'] * cost
            
        avg_travel_time = total_system_time / demand
        
        iterations.append(n)
        avg_costs.append(avg_travel_time)

    # --- 绘图 ---
    plt.figure(figsize=(8, 5))
    
    # 绘制主曲线
    plt.plot(iterations, avg_costs, marker='o', markersize=4, linestyle='-', color='#1f77b4', linewidth=2, label='Avg. Travel Time')
    
    plt.xlabel('Iteration Number (MSA)', fontsize=12)
    plt.ylabel('Average Travel Time (min)', fontsize=12)
    plt.title('Convergence to Nash Equilibrium', fontsize=14)
    plt.grid(True, linestyle='--', alpha=0.7)
    
    # 添加标注箭头指向收敛区域
    if len(avg_costs) > 40:
        final_cost = avg_costs[-1]
        plt.annotate(f'Converged: ~{final_cost:.1f} min', 
                     xy=(50, final_cost), 
                     xytext=(30, final_cost + 10),
                     arrowprops=dict(facecolor='black', shrink=0.05),
                     fontsize=10)
    
    plt.tight_layout()
    plt.savefig('convergence_curve.png', dpi=300)
    print("已保存: convergence_curve.png")
    plt.close()

if __name__ == "__main__":
    generate_network_topology()
    generate_convergence_curve()
    print("所有图表生成完毕。")