# -*- coding: utf-8 -*-
import os
import shutil
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tqdm import tqdm

# --- 1. 配置参数 ---
ROOT = Path('/data/DJB/yolo_dataset_pretrainModel')
ORG_IMG_DIR = ROOT / 'img'
ORG_LBL_DIR = ROOT / 'labels'
TARGET_ROOT = ROOT / 'yolo_dataset'

VAL_RATIO = 0.2  # 验证集比例
IMG_POSTFIX = 'jpg'

def prepare_dirs():
    for s in ['train', 'val']:
        (TARGET_ROOT / 'images' / s).mkdir(parents=True, exist_ok=True)
        (TARGET_ROOT / 'labels' / s).mkdir(parents=True, exist_ok=True)

def move_file_pair(data):
    img_src, lbl_src, split = data
    try:
        shutil.move(str(img_src), TARGET_ROOT / 'images' / split / img_src.name)
        shutil.move(str(lbl_src), TARGET_ROOT / 'labels' / split / lbl_src.name)
        return True
    except:
        return False

if __name__ == "__main__":
    prepare_dirs()

    # 1. 匹配文件对
    all_labels = list(ORG_LBL_DIR.glob('*.txt'))
    valid_pairs = []
    for lbl in all_labels:
        img = ORG_IMG_DIR / f"{lbl.stem}.{IMG_POSTFIX}"
        if img.exists():
            valid_pairs.append((img, lbl))

    if not valid_pairs:
        print("未发现匹配数据，请检查路径和图片后缀！")
        exit()

    # 2. 纯 Python 随机划分 (替代 sklearn)
    random.seed(42)
    random.shuffle(valid_pairs)
    
    split_idx = int(len(valid_pairs) * (1 - VAL_RATIO))
    train_list = valid_pairs[:split_idx]
    val_list = valid_pairs[split_idx:]

    # 3. 构造任务
    tasks = []
    for img, lbl in train_list: tasks.append((img, lbl, 'train'))
    for img, lbl in val_list: tasks.append((img, lbl, 'val'))

    print(f"检测到 {len(valid_pairs)} 组数据，开始移动...")
    with ProcessPoolExecutor() as executor:
        list(tqdm(executor.map(move_file_pair, tasks), total=len(tasks), desc="划分中"))

    print(f"划分完成！结果保存在: {TARGET_ROOT}")