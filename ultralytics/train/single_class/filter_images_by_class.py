import os
import multiprocessing
from tqdm import tqdm

def check_single_image(args):
    """
    工作进程函数：处理单一图片的逻辑
    """
    filename, image_dir, label_dir, target_class_id, strict_mode = args
    
    base_name = os.path.splitext(filename)[0]
    label_path = os.path.join(label_dir, f"{base_name}.txt")
    image_path = os.path.abspath(os.path.join(image_dir, filename))

    # 如果没有标注文件，直接返回 None
    if not os.path.exists(label_path):
        return None

    # 读取标注文件
    with open(label_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    if not lines:
        return None 

    # 提取并去重类别 ID
    class_ids = set()
    for line in lines:
        parts = line.strip().split()
        if parts:
            class_ids.add(parts[0])

    # 逻辑判定
    if strict_mode:
        is_valid = (len(class_ids) == 1 and target_class_id in class_ids)
    else:
        is_valid = (target_class_id in class_ids)

    # 满足条件则返回图片绝对路径，否则返回 None
    if is_valid:
        return image_path
    return None


def filter_images_by_class_fast(image_dir, label_dir, target_class_id, output_txt_path, strict_mode=False):
    target_class_id = str(target_class_id)
    valid_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tif')
    selected_image_paths = []

    # 确保输出目录存在
    os.makedirs(os.path.dirname(os.path.abspath(output_txt_path)), exist_ok=True)

    print("正在扫描图片目录以获取文件列表...")
    # 快速获取所有合法图片的文件名
    filenames = [f for f in os.listdir(image_dir) if f.lower().endswith(valid_extensions)]
    total_files = len(filenames)
    print(f"共发现 {total_files} 张图片。准备启动多进程处理...")

    # 打包多进程所需的参数
    task_args = [(f, image_dir, label_dir, target_class_id, strict_mode) for f in filenames]

    # 获取系统 CPU 核心数，建议留 1-2 个核心保证系统不卡顿
    num_cores = max(1, multiprocessing.cpu_count() - 2)
    print(f"启用 {num_cores} 个 CPU 核心进行并行加速...")

    # 启动进程池，配合 tqdm 显示进度条
    with multiprocessing.Pool(processes=num_cores) as pool:
        # imap_unordered 在处理不关心返回顺序的任务时效率最高
        for result in tqdm(pool.imap_unordered(check_single_image, task_args), total=total_files, desc="数据筛选进度"):
            if result is not None:
                selected_image_paths.append(result)

    print("\n正在将结果写入 txt 文件...")
    with open(output_txt_path, 'w', encoding='utf-8') as f:
        for path in selected_image_paths:
            f.write(f"{path}\n")

    print("=" * 50)
    print("筛选任务完成！")
    print(f"目标类别 ID: {target_class_id}")
    print(f"当前筛选模式: {'严格模式 (仅限该类别)' if strict_mode else '宽松模式 (包含该类别即可)'}")
    print(f"满足条件的图像总数: {len(selected_image_paths)}")
    print(f"路径列表已保存至: {output_txt_path}")
    print("=" * 50)


if __name__ == '__main__':
    # ---------------- 基础配置区 ----------------
    IMAGE_DIR = '/data/DJB/FXP_dataset/all/val/images'
    LABEL_DIR = '/data/DJB/FXP_dataset/all/val/labels'
    
    # 提取的类别 ID (例如: 1 代表 Smudge_Stain)
    TARGET_CLASS = 1  
    
    OUTPUT_TXT = '/data/DJB/ultralytics/train/single_class/Smudge_Stain/val.txt'
    
    STRICT_MODE = False 
    # --------------------------------------------

    filter_images_by_class_fast(
        image_dir=IMAGE_DIR, 
        label_dir=LABEL_DIR, 
        target_class_id=TARGET_CLASS, 
        output_txt_path=OUTPUT_TXT, 
        strict_mode=STRICT_MODE
    )