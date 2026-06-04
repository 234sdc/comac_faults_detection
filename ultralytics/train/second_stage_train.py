import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO('/data/DJB/ultralytics/output/yolo26/cls/260201/weights/last.pt')
    model.train(data=r'/data/DJB/FXP_dataset/cls_patch/dataset_oversample',
                imgsz=224,
                epochs=100,
                batch=64,
                workers=4,
                device=[0,1,2,3],

                optimizer='AdamW',
                cos_lr=True,
                lr0=0.0001,
                lrf=0.1,

                save_period=5,
                cache=False,
                project='/data/DJB/ultralytics/output/yolo26/cls',
                name='260201',
                pretrained=True,    

                hsv_h=0,
                hsv_s=0.5,
                hsv_v=0.5,

                degrees=45,
                scale=0.25,
                shear=2,
                perspective=0.0002,
                flipud=0.5,
                fliplr=0.5,

                mosaic=0,
                close_mosaic=0,

                multi_scale=0.2,

                erasing=0,

                resume=True,
                single_cls=False,
                amp=True,
                exist_ok=True
                )
