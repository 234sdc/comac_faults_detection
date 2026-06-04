from ultralytics import YOLO

# 加载你的修改后的 yaml 文件
model = YOLO("/data/DJB/ultralytics/ultralytics/cfg/models/11/yolo11_CCFM.yaml") 

'''
# 打印模型结构
for i, m in enumerate(model.model.model):
    print(f"层索引: {i}, 模块名: {m.type}")

model.info(detailed=True)
'''

model.train(data=r'/data/DJB/ultralytics/train/yolov11.yaml',
                imgsz=1024,
                epochs=200,
                batch=16,
                workers=8,
                device=[0,1,2,3],

                optimizer='auto',
                cos_lr=True,

                save_period=5,
                cache=False,
                project='/data/DJB/ultralytics/output/yolov11',
                name='260326',
                pretrained=True,
                amp=True,
                exist_ok=True
                )