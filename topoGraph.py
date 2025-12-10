# analyze_topology.py (修复版)
import csv
import os
import numpy as np
from topology_generation import generate_topology_with_skyfield

def analyze_and_log():
    print("正在加载拓扑并进行分析...")
    nodes, edges, ts = generate_topology_with_skyfield()
    
    node_map = {n.node_id: n for n in nodes}
    window_logs = []
    
    # [修复 1] 增加 GGL (地面链路) 和 Unknown 的统计容器
    stats = {
        "SGL": [],          # 星地链路
        "ISL_Inter": [],    # 异轨星间
        "ISL_Intra": [],    # 同轨星间
        "GGL": [],          # 地面骨干网 (新增)
        "UNKNOWN": []       # 未知类型 (兜底)
    }

    print(f"共生成节点: {len(nodes)}, 边(单向): {len(edges)}")

    for edge in edges:
        # 安全获取节点对象
        src_node = node_map.get(edge.src)
        dst_node = node_map.get(edge.dst)
        
        if not src_node or not dst_node:
            continue
            
        link_type = "UNKNOWN"
        category = "UNKNOWN"
        
        # [修复 2] 完善分类逻辑，匹配所有可能的 edge_type
        if edge.edge_type == "sat_ground":
            link_type = "SGL (星地)"
            category = "SGL"
        elif edge.edge_type == "ground_link":
            # 识别你之前添加的地面光纤
            link_type = "GGL (地面骨干)"
            category = "GGL"
        elif edge.edge_type == "inter_sat":
            # 通过 orbit 属性判断同轨还是异轨
            s_orbit = getattr(src_node, 'orbit', None)
            d_orbit = getattr(dst_node, 'orbit', None)
            
            if s_orbit and d_orbit and s_orbit == d_orbit:
                link_type = "ISL (同轨)"
                category = "ISL_Intra"
            else:
                link_type = "ISL (异轨)"
                category = "ISL_Inter"
        else:
            # 兜底逻辑：防止报错
            link_type = f"OTHER ({edge.edge_type})"
            category = "UNKNOWN"

        # 遍历窗口
        if not edge.windows: continue
            
        for win in edge.windows:
            start, end, bw = win
            duration = end - start
            
            # 存入统计
            stats[category].append(duration)
            
            # 记录日志
            window_logs.append({
                "Link_ID": f"{edge.src}->{edge.dst}",
                "Type": link_type,
                "Src_Orbit": getattr(src_node, 'orbit', 'GND'),
                "Dst_Orbit": getattr(dst_node, 'orbit', 'GND'),
                "Start_Time": f"{start:.2f}",
                "End_Time": f"{end:.2f}",
                "Duration_s": f"{duration:.2f}",
                "Bandwidth_Gbps": f"{bw/1e9:.1f}"
            })

    # 保存日志
    log_dir = "./output"
    if not os.path.exists(log_dir): os.makedirs(log_dir)
    log_file = os.path.join(log_dir, "topology_windows_log.csv")
    
    try:
        with open(log_file, "w", newline="", encoding="utf-8") as f:
            headers = ["Link_ID", "Type", "Src_Orbit", "Dst_Orbit", 
                       "Start_Time", "End_Time", "Duration_s", "Bandwidth_Gbps"]
            writer = csv.DictWriter(f, fieldnames=headers)
            writer.writeheader()
            writer.writerows(window_logs)
        print(f"\n✅ 详细通信窗口日志已保存: {log_file}")
    except Exception as e:
        print(f"保存日志失败: {e}")

    # 打印统计
    print("\n" + "="*45)
    print("      拓扑生存时间统计报告  ")
    print("="*45)
    
    # [修复 3] 遍历列表包含 GGL
    categories = [
        ("ISL_Inter", "异轨星间链路 (Inter-Orbit)"), 
        ("ISL_Intra", "同轨星间链路 (Intra-Orbit)"),
        ("SGL",       "星地链路 (Sat-to-Ground)"),
        ("GGL",       "地面骨干链路 (Ground-Fiber)")
    ]
    
    for key, name in categories:
        durations = stats.get(key, [])
        if durations:
            avg_time = np.mean(durations)
            max_time = np.max(durations)
            min_time = np.min(durations)
            count = len(durations)
            
            print(f"\n[{name}]")
            print(f"  - 窗口数量: {count} 个")
            print(f"  - 平均存活时间: {avg_time:.2f} 秒 ({avg_time/60:.2f} 分钟)")
            if max_time > 100000: # 对于全天候连接做个特殊说明
                print(f"  - 状态: 包含全周期永久连接")
            else:
                print(f"  - 最长持续时间: {max_time:.2f} 秒")
                print(f"  - 最短持续时间: {min_time:.2f} 秒")
        else:
            print(f"\n[{name}]: 无数据")

if __name__ == "__main__":
    analyze_and_log()