import os
import cv2
import albumentations as A

def ensure_dir(directory):
    """确保目录存在，不存在则创建"""
    if not os.path.exists(directory):
        os.makedirs(directory)

def read_yolo_label(label_path):
    """读取YOLO格式的标签文件"""
    bboxes = []
    class_labels = []
    if not os.path.exists(label_path):
        return bboxes, class_labels
        
    with open(label_path, 'r') as f:
        lines = f.readlines()
        for line in lines:
            parts = line.strip().split()
            if len(parts) >= 5:
                class_id = int(parts[0])
                # YOLO格式: [x_center, y_center, width, height] (归一化到 0-1)
                bbox = [float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])]
                bboxes.append(bbox)
                class_labels.append(class_id)
    return bboxes, class_labels

def save_yolo_label(label_path, bboxes, class_labels):
    """保存为YOLO格式的标签文件"""
    with open(label_path, 'w') as f:
        for bbox, class_id in zip(bboxes, class_labels):
            # 确保坐标在 0-1 范围内，防止转换后框出界
            bbox = [max(0.0, min(1.0, val)) for val in bbox]
            line = f"{class_id} {bbox[0]:.6f} {bbox[1]:.6f} {bbox[2]:.6f} {bbox[3]:.6f}\n"
            f.write(line)

def main():
    # ---------------- 1. 路径配置 ----------------
    base_dir = '/data/DJB/COMAC_faults_detection_dataset/resize_dataset/all'  # 数据集根目录
    img_dir = os.path.join(base_dir, 'images')
    label_dir = os.path.join(base_dir, 'labels')
    
    aug_img_dir = os.path.join(base_dir, 'aug_images')
    aug_label_dir = os.path.join(base_dir, 'aug_labels')
    
    ensure_dir(aug_img_dir)
    ensure_dir(aug_label_dir)

    # ---------------- 2. 增强流水线配置 ----------------
    # 针对工业视觉/表面特征检测，组合光照变化与几何变换
    transform = A.Compose([
        A.HorizontalFlip(p=0.5),              # 50%概率水平翻转
        A.VerticalFlip(p=0.5),                # 50%概率垂直翻转
        A.RandomBrightnessContrast(           # 随机亮度和对比度，模拟反光或照明不均
            brightness_limit=0.1, 
            contrast_limit=0.1, 
            p=0.5
        ),
        A.ShiftScaleRotate(                   # 平移、缩放、旋转
            shift_limit=0.1, 
            scale_limit=0.25, 
            rotate_limit=15,                  # 旋转角度控制在15度内，避免目标变形过大
            p=0.5
        ),
        # 也可以加入高斯噪声等 A.GaussNoise(p=0.2)
    ], bbox_params=A.BboxParams(
        format='yolo',                        # 指定输入和输出的框格式为YOLO
        label_fields=['class_labels'],        # 绑定类别标签
        min_visibility=0.3                    # 增强后如果目标可见度低于30%则丢弃该框
    ))

    # ---------------- 3. 执行批量扩充 ----------------
    # 设置每张原图需要生成多少张增强图
    aug_times_per_image = 5 
    
    img_files = [f for f in os.listdir(img_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    
    for img_name in img_files:
        # 获取基础文件名
        base_name = os.path.splitext(img_name)[0]
        img_path = os.path.join(img_dir, img_name)
        label_path = os.path.join(label_dir, base_name + '.txt')

        # 读取图片 (OpenCV默认读取为BGR格式)
        image = cv2.imread(img_path)
        if image is None:
            print(f"警告: 无法读取图片 {img_path}")
            continue
        
        # 将BGR转换为RGB (albumentations 默认处理RGB)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # 读取标签
        bboxes, class_labels = read_yolo_label(label_path)

        # 进行 N 次随机增强
        for i in range(aug_times_per_image):
            try:
                # 传入图片、框和类别进行同步转换
                transformed = transform(image=image, bboxes=bboxes, class_labels=class_labels)
                transformed_image = transformed['image']
                transformed_bboxes = transformed['bboxes']
                transformed_class_labels = transformed['class_labels']

                # 将图片转回BGR用于保存
                transformed_image_bgr = cv2.cvtColor(transformed_image, cv2.COLOR_RGB2BGR)

                # 生成新的文件名 (例如: 原名_aug_0.jpg)
                new_img_name = f"{base_name}_aug_{i}.jpg"
                new_label_name = f"{base_name}_aug_{i}.txt"
                
                new_img_path = os.path.join(aug_img_dir, new_img_name)
                new_label_path = os.path.join(aug_label_dir, new_label_name)

                # 保存增强后的图片和标签
                cv2.imwrite(new_img_path, transformed_image_bgr)
                save_yolo_label(new_label_path, transformed_bboxes, transformed_class_labels)
                
            except Exception as e:
                print(f"处理图片 {img_name} 时发生错误: {e}")
                
    print(f"数据扩充完成！结果保存在 {aug_img_dir} 和 {aug_label_dir} 中。")

if __name__ == '__main__':
    main()