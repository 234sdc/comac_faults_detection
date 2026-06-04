import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO('/data/DJB/yolo_dataset_pretrainModel/pretrainModel/yolo26m.pt')
    model.train(data=r'/data/DJB/ultralytics/train/data.yaml',
                imgsz=1024,
                epochs=100,
                batch=16,
                workers=8,
                device=[2,3],

                optimizer='auto',
                cos_lr=True,

                save_period=10,
                cache=False,
                project='/data/DJB/ultralytics/output/yolo26_new_dataset',
                name='260417',
                pretrained=True,

                hsv_h=0.0,
                hsv_s=0.2,
                hsv_v=0.5,

                degrees=0.0,
                translate=0.1,
                scale=0.25,
                shear=0,
                perspective=0,
                flipud=0.5,
                fliplr=0.5,
                
                mosaic=1.0,
                close_mosaic=10,
                mixup=0.0,

                resume=False,
                single_cls=False,
                amp=True,
                exist_ok=True,

                label_smoothing=0.25,
                cls_pw=0.25
                )
