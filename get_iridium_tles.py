import requests
import math
from skyfield.api import load, EarthSatellite

def fetch_iridium_tles():
    url = "https://celestrak.org/NORAD/elements/gp.php?GROUP=iridium-NEXT&FORMAT=tle"
    print(f"正在下载 Iridium NEXT TLE 数据: {url} ...")
    response = requests.get(url)
    if response.status_code != 200:
        raise Exception("下载失败")
    
    lines = response.text.strip().split('\n')
    tles = []
    for i in range(0, len(lines), 3):
        name = lines[i].strip()
        line1 = lines[i+1].strip()
        line2 = lines[i+2].strip()
        tles.append((name, line1, line2))
    return tles

def parse_raan(line2):
    """从 TLE 第二行提取 RAAN (Right Ascension of Ascending Node)"""
    # RAAN 在第 18-25 列 (索引 17-25)
    return float(line2[17:25])

def parse_mean_anomaly(line2):
    """从 TLE 第二行提取平近点角 (Mean Anomaly)"""
    # MA 在第 44-51 列 (索引 43-51)
    return float(line2[43:51])

def group_by_plane(tles):
    """根据 RAAN 将卫星分组到轨道面"""
    planes = []
    # 简单的聚类：RAAN 差异小于 10 度视为同一面
    sorted_tles = sorted(tles, key=lambda x: parse_raan(x[2]))
    
    current_plane = [sorted_tles[0]]
    for i in range(1, len(sorted_tles)):
        prev_raan = parse_raan(current_plane[-1][2])
        curr_raan = parse_raan(sorted_tles[i][2])
        
        if abs(curr_raan - prev_raan) < 10:
            current_plane.append(sorted_tles[i])
        else:
            planes.append(current_plane)
            current_plane = [sorted_tles[i]]
    planes.append(current_plane)
    return planes

def interpolate_satellite(sat1_tle, sat2_tle, new_id):
    """在两颗卫星中间插值生成一颗虚拟卫星"""
    name1, l1_1, l2_1 = sat1_tle
    name2, l1_2, l2_2 = sat2_tle
    
    # 解析参数
    ma1 = parse_mean_anomaly(l2_1)
    ma2 = parse_mean_anomaly(l2_2)
    
    # 计算中间位置 (处理 360 度跨越)
    if abs(ma1 - ma2) > 180:
        if ma1 < ma2: ma1 += 360
        else: ma2 += 360
    
    new_ma = (ma1 + ma2) / 2.0
    new_ma = new_ma % 360.0
    
    # 构造新 TLE
    # 保持大部分参数与 sat1 相同，只修改 ID、校验和、平近点角
    # 注意：为了简单，我们不重新计算校验和，Skyfield 通常能容忍，
    # 或者我们可以简单替换字符串
    
    # 格式化 Mean Anomaly 为 8 字符字符串
    ma_str = f"{new_ma:8.4f}"
    
    # 拼凑 Line 2 (非常 hacky，但在仿真中有效)
    # TLE 格式严格，这里简化处理，直接替换位置
    # 更好的做法是使用 sgp4.io.twoline2rv 但那是反向的
    # 我们假设 Line 2 格式固定
    new_line2 = list(l2_1)
    # Mean Anomaly 位于 43-51
    new_line2[43:51] = list(ma_str.rjust(8))
    new_line2 = "".join(new_line2)
    
    new_name = f"IRIDIUM-VIRTUAL-{new_id}"
    return (new_name, l1_1, new_line2)

def main():
    tles = fetch_iridium_tles()
    planes = group_by_plane(tles)
    
    print(f"共发现 {len(planes)} 个轨道面。")
    for idx, plane in enumerate(planes):
        print(f"  轨道 {idx+1}: {len(plane)} 颗卫星 (RAAN ~ {parse_raan(plane[0][2]):.1f})")

    # 目标：选 3 个轨道，总共 36 颗。
    # 必须有一个轨道有 12 颗。
    
    selected_planes = []
    
    # 1. 优先找本来就有 >= 12 颗的轨道 (含备份星)
    rich_planes = [p for p in planes if len(p) >= 12]
    if rich_planes:
        print("✅ 发现自然包含 12+ 颗卫星的轨道，直接使用。")
        # 取第一个富裕轨道，截取前 12 个
        p1 = rich_planes[0][:12]
        # 再找两个其他轨道，各取 12 个 (如果不够就补)
        remaining = [p for p in planes if p != rich_planes[0]]
        p2 = remaining[0]
        p3 = remaining[1]
    else:
        print("⚠️ 没有轨道自然包含 12 颗卫星 (通常是 11 颗)。正在执行插值补星...")
        # 取前三个轨道
        p1 = planes[0] # 目标凑 12
        p2 = planes[1] # 目标 12
        p3 = planes[2] # 目标 12
    
    final_set = []
    
    # 处理第一个轨道：强制凑齐 12 颗
    # 按 Mean Anomaly 排序，确保按顺序
    p1.sort(key=lambda x: parse_mean_anomaly(x[2]))
    
    if len(p1) < 12:
        # 插值补齐
        needed = 12 - len(p1)
        print(f"  -> 轨道 1 只有 {len(p1)} 颗，正在虚拟生成 {needed} 颗...")
        for k in range(needed):
            # 在最后两颗之间插值 (或第一颗和最后一颗之间)
            new_sat = interpolate_satellite(p1[-1], p1[0], k+1)
            p1.append(new_sat)
    
    final_set.extend(p1[:12]) # 确保取前12
    
    # 处理轨道 2 和 3：也尽量凑 12 颗 (为了满足您 36 颗的总数)
    # 如果您只要求"其中一个轨道有12个"，其他可以是 11，那总数就是 34？
    # 假设您总数要 36，那就都补齐到 12
    
    for p in [p2, p3]:
        p.sort(key=lambda x: parse_mean_anomaly(x[2]))
        if len(p) < 12:
            needed = 12 - len(p)
            for k in range(needed):
                new_sat = interpolate_satellite(p[-1], p[0], k+100)
                p.append(new_sat)
        final_set.extend(p[:12])

    print(f"最终数据集构建完成：共 {len(final_set)} 颗卫星。")
    
    # 保存到文件
    out_file = "data/iridium_36.txt"
    with open(out_file, "w") as f:
        for name, l1, l2 in final_set:
            f.write(f"{name}\n{l1}\n{l2}\n")
    
    print(f"已保存至 {out_file}。请在 topology_generation.py 中加载此文件。")

if __name__ == "__main__":
    main()