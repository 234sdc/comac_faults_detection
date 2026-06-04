import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO('/data/DJB/yolo_dataset_pretrainModel/pretrainModel/yolo26m.pt')
    model.train(data=r'/data/DJB/New_FXP_dataset/Wrinkle_Fold/data.yaml',
                imgsz=1024,
                epochs=400,
                batch=8,
                workers=8,
                device=[2,3],
                classes=[0],

                optimizer='adamW',
                cos_lr=True,
                lr0=0.0001,
                lrf=0.01,

                save_period=10,
                cache=False,
                project='/data/DJB/ultralytics/output/yolo26/single_class_detect',
                name='zz_260415_2',
                pretrained=True,

                hsv_h=0.0,
                hsv_s=0.2,
                hsv_v=0.5,

                degrees=0.0,
                translate=0.1,
                scale=0.25,
                shear=0,
                perspective=0,
                flipud=0.0,
                fliplr=0.5,
                
                mosaic=0,
                close_mosaic=10,
                mixup=0.0,

                resume=False,
                single_cls=False,
                amp=True,
                exist_ok=True,

                label_smoothing=0.1
                )
