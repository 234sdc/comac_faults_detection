from ultralytics import YOLO


# Load a pretrained YOLO26n model
model = YOLO(r"/data/DJB/ultralytics/COMAC_detect_project/output/yolo26_m_ccfm_v1_260510_faults_detection/weights/best.pt")

# Run inference on 'bus.jpg' with arguments
model.predict(  r"/data/DJB/COMAC_faults_detection_dataset/resize_dataset/all/aug_images", 
                save=True, 
                imgsz=1024, 
                conf=0.25, 
                iou=0.3, 
                device=[0,1,2,3],
                half=True,
                batch=16,
                project=r"/data/DJB/COMAC_faults_dataset_result",
                end2end=False,
            )