import cv2
import numpy as np
from ultralytics import YOLO
from config import Config
import os
from datetime import datetime

class ClothingDetector:
    def __init__(self, model_path=None):
        self.model_path = model_path or Config.YOLO_MODEL
        self.model = None
        self._load_model()
        
    def _load_model(self):
        try:
            print(f"正在加载模型: {self.model_path}")
            self.model = YOLO(self.model_path)
            print("模型加载成功!")
        except Exception as e:
            print(f"模型加载失败: {e}")
            raise
    
    def detect(self, image, conf_threshold=None, iou_threshold=None, imgsz=None):
        if self.model is None:
            raise ValueError("模型未加载")
        
        conf = conf_threshold or Config.CONF_THRESHOLD
        iou = iou_threshold or Config.IOU_THRESHOLD
        size = imgsz or Config.IMGSZ
        
        results = self.model.predict(
            image,
            conf=conf,
            iou=iou,
            imgsz=size,
            verbose=False
        )
        
        return results[0]
    
    def draw_detections(self, image, results):
        annotated_image = image.copy()
        
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                conf = box.conf[0].cpu().numpy()
                cls_id = int(box.cls[0].cpu().numpy())
                cls_name = Config.CLOTHING_CLASSES.get(cls_id, f'class_{cls_id}')
                
                color_idx = cls_id % len(Config.COLORS)
                color = Config.COLORS[color_idx]
                
                cv2.rectangle(annotated_image, (x1, y1), (x2, y2), color, 2)
                
                label = f'{cls_name}: {conf:.2f}'
                label_size, baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                
                cv2.rectangle(
                    annotated_image,
                    (x1, y1 - label_size[1] - 10),
                    (x1 + label_size[0], y1),
                    color,
                    -1
                )
                
                cv2.putText(
                    annotated_image,
                    label,
                    (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    1
                )
        
        return annotated_image
    
    def get_detection_info(self, results):
        detections = []
        
        boxes = results.boxes
        if boxes is None:
            return detections
        
        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            conf = float(box.conf[0].cpu().numpy())
            cls_id = int(box.cls[0].cpu().numpy())
            cls_name = Config.CLOTHING_CLASSES.get(cls_id, f'class_{cls_id}')
            
            detections.append({
                'class_id': cls_id,
                'class_name': cls_name,
                'confidence': conf,
                'bbox': [int(x1), int(y1), int(x2), int(y2)]
            })
        
        return detections
    
    def detect_image(self, image_path, conf_threshold=None, iou_threshold=None, save_output=True):
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"无法读取图片: {image_path}")
        
        results = self.detect(image, conf_threshold, iou_threshold)
        annotated_image = self.draw_detections(image, results)
        detection_info = self.get_detection_info(results)
        
        output_path = None
        if save_output:
            output_path = self._save_output_image(annotated_image, image_path)
        
        return {
            'annotated_image': annotated_image,
            'detections': detection_info,
            'output_path': output_path
        }
    
    def _save_output_image(self, image, original_path):
        os.makedirs(Config.OUTPUT_DIR, exist_ok=True)
        
        filename = os.path.basename(original_path)
        name, ext = os.path.splitext(filename)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        output_filename = f'{name}_{timestamp}{ext}'
        output_path = os.path.join(Config.OUTPUT_DIR, output_filename)
        
        cv2.imwrite(output_path, image)
        print(f"检测结果已保存至: {output_path}")
        return output_path
    
    def detect_video(self, video_path, conf_threshold=None, iou_threshold=None, 
                     save_output=True, show_live=True):
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"无法打开视频: {video_path}")
        
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        out = None
        output_path = None
        if save_output:
            os.makedirs(Config.OUTPUT_DIR, exist_ok=True)
            filename = os.path.basename(video_path)
            name, ext = os.path.splitext(filename)
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            output_filename = f'{name}_{timestamp}.mp4'
            output_path = os.path.join(Config.OUTPUT_DIR, output_filename)
            
            fourcc = cv2.VideoWriter_fourcc(*Config.VIDEO_CODEC)
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        frame_count = 0
        all_detections = []
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            results = self.detect(frame, conf_threshold, iou_threshold)
            annotated_frame = self.draw_detections(frame, results)
            detection_info = self.get_detection_info(results)
            
            all_detections.append({
                'frame': frame_count,
                'detections': detection_info
            })
            
            if out:
                out.write(annotated_frame)
            
            if show_live:
                cv2.imshow('Video Detection', annotated_frame)
                
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            
            frame_count += 1
        
        cap.release()
        if out:
            out.release()
        cv2.destroyAllWindows()
        
        return {
            'output_path': output_path,
            'total_frames': frame_count,
            'all_detections': all_detections
        }
    
    def detect_camera(self, conf_threshold=None, iou_threshold=None, 
                      save_output=True, camera_index=None):
        cam_index = camera_index or Config.CAMERA_INDEX
        cap = cv2.VideoCapture(cam_index)
        if not cap.isOpened():
            raise ValueError(f"无法打开摄像头: {cam_index}")
        
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, Config.CAMERA_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, Config.CAMERA_HEIGHT)
        
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        out = None
        output_path = None
        if save_output:
            os.makedirs(Config.OUTPUT_DIR, exist_ok=True)
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            output_filename = f'camera_{timestamp}.mp4'
            output_path = os.path.join(Config.OUTPUT_DIR, output_filename)
            
            fourcc = cv2.VideoWriter_fourcc(*Config.VIDEO_CODEC)
            out = cv2.VideoWriter(output_path, fourcc, Config.VIDEO_FPS, (width, height))
        
        frame_count = 0
        all_detections = []
        
        print("摄像头已启动，按 'q' 键退出")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            results = self.detect(frame, conf_threshold, iou_threshold)
            annotated_frame = self.draw_detections(frame, results)
            detection_info = self.get_detection_info(results)
            
            all_detections.append({
                'frame': frame_count,
                'detections': detection_info
            })
            
            if out:
                out.write(annotated_frame)
            
            cv2.imshow('Camera Detection (Press q to quit)', annotated_frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            
            frame_count += 1
        
        cap.release()
        if out:
            out.release()
        cv2.destroyAllWindows()
        
        print(f"摄像头检测结束，共处理 {frame_count} 帧")
        
        return {
            'output_path': output_path,
            'total_frames': frame_count,
            'all_detections': all_detections
        }
