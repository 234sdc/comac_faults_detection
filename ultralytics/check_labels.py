# -*- coding: utf-8 -*-
import os
from pathlib import Path
from collections import Counter
from tqdm import tqdm

def count_yolo_labels(label_dir):
    label_path = Path(label_dir)
    if not label_path.exists():
        print(f"错误：目录 {label_dir} 不存在")
        return

    # 获取所有txt文件
    txt_files = list(label_path.glob('*.txt'))
    print(f"正在扫描目录: {label_dir}")
    print(f"找到 {len(txt_files)} 个标注文件")

    label_counts = Counter()
    
    # 遍历处理
    for txt_file in tqdm(txt_files, desc="读取标签中"):
        try:
            with open(txt_file, 'r', encoding='utf-8') as f:
                lines = f.readlines()
                for line in lines:
                    line = line.strip()
                    if line:
                        # YOLO格式每行第一个数字是类别ID
                        cls_id = line.split()[0]
                        label_counts[cls_id] += 1
        except Exception as e:
            print(f"读取文件 {txt_file.name} 出错: {e}")

    # 打印结果
    print("\n" + "="*30)
    print(f"统计结果 (目录: {label_path.name})")
    print("-" * 30)
    print(f"共检测到 {len(label_counts)} 种类别")
    
    # 按类别ID排序输出
    sorted_labels = sorted(label_counts.items(), key=lambda x: int(x[0]))
    
    print(f"{'类别ID':<10} | {'实例数量 (Bboxes)':<15}")
    print("-" * 30)
    for cls_id, count in sorted_labels:
        print(f"{cls_id:<12} | {count:<15}")
    
    print("="*30)

if __name__ == "__main__":
    # 替换为你自己的labels路径
    my_labels_path = r'/data/DJB/FXP_dataset/all/train/labels'
    count_yolo_labels(my_labels_path)