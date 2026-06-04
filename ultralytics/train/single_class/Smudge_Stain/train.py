import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO('/data/DJB/yolo_dataset_pretrainModel/pretrainModel/yolo26m.pt')
    # model = YOLO('/data/DJB/ultralytics/output/yolo26/260414_2/weights/best.pt')
    model.train(data=r'/data/DJB/New_FXP_dataset/Smudge_Stain/Smudge_Stain.yaml',
                imgsz=1024,
                epochs=100,
                batch=1,
                workers=4,
                device=[3],
                classes=[1],

                optimizer='adamW',
                lr0=0.0001,
                lrf=0.01,
                cos_lr=True,

                save_period=10,
                cache=False,
                project='/data/DJB/ultralytics/output/yolo26/single_class_detect',
                name='zw_260416',
                pretrained=True,

                hsv_h=0.01,
                hsv_s=0.2,
                hsv_v=0.5,

                degrees=0.0,
                translate=0.1,
                scale=0.5,
                shear=0,
                perspective=0,
                flipud=0.5,
                fliplr=0.5,
                
                mosaic=0,
                close_mosaic=40,
                mixup=0.0,

                resume=False,
                single_cls=False,
                amp=True,
                exist_ok=True,

                label_smoothing=0.1
                )
