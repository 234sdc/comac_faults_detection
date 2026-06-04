# -*- coding: utf-8 -*-
import xml.etree.ElementTree as ET
import os
from pathlib import Path

def convert(size, box):
    dw = 1. / (size[0])
    dh = 1. / (size[1])
    # 注意：YOLO公式通常是 (xmin+xmax)/2.0 * dw
    x = (box[0] + box[1]) / 2.0
    y = (box[2] + box[3]) / 2.0
    w = box[1] - box[0]
    h = box[3] - box[2]
    return (x * dw, y * dh, w * dw, h * dh)

def convert_annotation(xmlpath, txtpath, classes):
    tree = ET.parse(xmlpath)
    root = tree.getroot()
    
    # --- 优化点：直接从XML读宽高，不读图片 ---
    size = root.find('size')
    if size is None: return # 异常处理
    w = int(size.find('width').text)
    h = int(size.find('height').text)
    
    # 如果XML里宽高是0，才考虑读图片（兜底逻辑）
    if w == 0 or h == 0:
        return 

    res = []
    for obj in root.iter('object'):
        cls = obj.find('name').text.strip()
        if cls not in classes:
            continue
        
        cls_id = classes.index(cls)
        xmlbox = obj.find('bndbox')
        b = (float(xmlbox.find('xmin').text), float(xmlbox.find('xmax').text), 
             float(xmlbox.find('ymin').text), float(xmlbox.find('ymax').text))
        bb = convert((w, h), b)
        res.append(f"{cls_id} " + " ".join([f"{a:.6f}" for a in bb]))
        
    if res:
        txt_file = os.path.join(txtpath, Path(xmlpath).stem + '.txt')
        with open(txt_file, 'w', encoding='utf-8') as f:
            f.write('\n'.join(res))

if __name__ == "__main__":
    xmlpath = '/data/DJB/yolo_dataset_pretrainModel/annotations'
    txtpath = '/data/DJB/yolo_dataset_pretrainModel/labels'
    label_file = '/data/DJB/yolo_dataset_pretrainModel/labels.txt'

    # 1. 加载类别
    if os.path.exists(label_file):
        with open(label_file, 'r') as f:
            classes = [line.strip() for line in f.readlines() if line.strip()]
    else:
        print(f"找不到类别文件: {label_file}")
        exit()

    os.makedirs(txtpath, exist_ok=True)

    # 2. 遍历处理（减少打印频率）
    xml_files = [f for f in os.listdir(xmlpath) if f.lower().endswith('.xml')]
    total = len(xml_files)
    print(f"开始转换，总计文件数: {total}")

    for i, xml_name in enumerate(xml_files):
        convert_annotation(os.path.join(xmlpath, xml_name), txtpath, classes)
        if i % 100 == 0: # 每100个文件打印一次进度
            print(f"进度: {i}/{total}...")

    print(f"转换完成！最终类别映射: {classes}")