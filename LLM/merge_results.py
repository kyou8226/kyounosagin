# LLM/merge_results.py
import pandas as pd
import os

def merge():
    output_dir = "./output"
    
    # 待合并的源文件列表 (对应 4 个独立 main 脚本的输出)
    files = [
        "result_RAG.csv", 
       
        "result_GA.csv", 
        "result_KSP.csv"
    ]
    
    dfs = []
    print("=== 开始合并实验数据 ===")
    
    for fname in files:
        path = os.path.join(output_dir, fname)
        if os.path.exists(path):
            try:
                df = pd.read_csv(path)
                dfs.append(df)
                print(f"  [读取成功] {fname} ({len(df)} 行)")
            except Exception as e:
                print(f"  [读取错误] {fname}: {e}")
        else:
            print(f"  [文件缺失] {fname} (请确保对应的 main_XX.py 已运行完毕)")
            
    if not dfs:
        print("错误: output 目录下没有找到任何结果文件，无法合并。")
        return

    # 执行合并
    full_df = pd.concat(dfs, ignore_index=True)
    
    # [修改] 保存为指定的文件名 experiment_.csv
    target_path = os.path.join(output_dir, "experiment_1.csv")
    full_df.to_csv(target_path, index=False)
    
    print("-" * 40)
    print(f"合并成功！")
    print(f"总数据行数: {len(full_df)}")
    print(f"最终文件已保存至: {target_path}")

if __name__ == "__main__":
    merge()