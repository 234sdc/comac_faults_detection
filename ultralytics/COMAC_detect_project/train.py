
import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO

if __name__ == '__main__':

    model = YOLO(r'/data/DJB/ultralytics/COMAC_detect_project/yolo26m_p2_ccfm_v1.yaml')

    model.train(
        data=r'/data/DJB/ultralytics/COMAC_detect_project/faults_detection_data.yaml', imgsz=1024, epochs=400, batch=16, workers=8, device=[0,1,2,3],
        optimizer='adamW', cos_lr=True, 
        lr0=0.0001,lrf=0.01,          
        save_period=50,cache=False,   

        project=r'/data/DJB/ultralytics/COMAC_detect_project/output', name='yolo26_m_ccfm_v1_260510_faults_detection', pretrained=False,

        hsv_h=0, hsv_s=0.2, hsv_v=0.2,
        degrees=0, scale=0.5, flipud=0.5, fliplr=0.5, erasing=0.0,          
        mosaic=0.5, mixup=0, multi_scale=0, close_mosaic=10,        
        
        resume=False, amp=True, exist_ok=True,
    )