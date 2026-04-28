import cv2
import numpy as np
import os
import time
import json
from datetime import datetime
from typing import Optional, Dict, Any, List, Tuple
from dataclasses import dataclass, asdict
from ultralytics import YOLO

from config import Config
from exceptions import (
    ModelLoadError,
    ModelInferenceError,
    InvalidInputError,
    InvalidParameterError,
    ResourceAcquisitionError,
    DetectionInterruptedError
)
from validators import ParameterValidator, DirectoryValidator, validate_all_parameters
from resource_manager import (
    SafeVideoCapture,
    SafeVideoWriter,
    SafeWindowManager,
    safe_video_capture,
    safe_resources
)
from logger import get_logger, log_execution_time

logger = get_logger()

@dataclass
class DetectionResult:
    class_id: int
    class_name: str
    confidence: float
    bbox: List[int]
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

@dataclass
class ImageDetectionOutput:
    annotated_image: np.ndarray
    detections: List[DetectionResult]
    output_path: Optional[str]
    source_path: str
    timestamp: str
    inference_time_ms: float
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'detections': [d.to_dict() for d in self.detections],
            'output_path': self.output_path,
            'source_path': self.source_path,
            'timestamp': self.timestamp,
            'inference_time_ms': self.inference_time_ms,
            'total_detections': len(self.detections)
        }

@dataclass
class VideoDetectionOutput:
    output_path: Optional[str]
    total_frames: int
    all_detections: List[Dict[str, Any]]
    source_path: str
    timestamp: str
    total_inference_time_ms: float
    
    def to_dict(self) -> Dict[str, Any]:
        all_flat_detections = []
        for frame_data in self.all_detections:
            all_flat_detections.extend(frame_data.get('detections', []))
        
        return {
            'output_path': self.output_path,
            'total_frames': self.total_frames,
            'source_path': self.source_path,
            'timestamp': self.timestamp,
            'total_inference_time_ms': self.total_inference_time_ms,
            'total_detections': len(all_flat_detections)
        }

class ClothingDetector:
    MAX_MODEL_LOAD_RETRIES = 3
    RETRY_DELAY_SECONDS = 2
    
    def __init__(self, model_path: Optional[str] = None, auto_load: bool = True):
        self.model_path = model_path or Config.YOLO_MODEL
        self.model: Optional[YOLO] = None
        self._is_running = False
        self._stop_requested = False
        
        if auto_load:
            self._load_model_with_retry()
    
    def _load_model_with_retry(self) -> None:
        logger.info(f"开始加载模型", {'model_path': self.model_path})
        
        last_exception = None
        for attempt in range(1, self.MAX_MODEL_LOAD_RETRIES + 1):
            try:
                logger.info(f"模型加载尝试 {attempt}/{self.MAX_MODEL_LOAD_RETRIES}")
                self._load_model()
                logger.info("模型加载成功", {'model_path': self.model_path, 'attempts': attempt})
                return
            except Exception as e:
                last_exception = e
                logger.warning(f"模型加载尝试 {attempt} 失败: {e}", {'model_path': self.model_path})
                
                if attempt < self.MAX_MODEL_LOAD_RETRIES:
                    logger.info(f"等待 {self.RETRY_DELAY_SECONDS} 秒后重试...")
                    time.sleep(self.RETRY_DELAY_SECONDS)
        
        raise ModelLoadError(
            f"模型加载失败，已重试 {self.MAX_MODEL_LOAD_RETRIES} 次: {last_exception}",
            model_path=self.model_path,
            details={'retries': self.MAX_MODEL_LOAD_RETRIES, 'last_error': str(last_exception)}
        )
    
    def _load_model(self) -> None:
        try:
            self.model = YOLO(self.model_path)
        except FileNotFoundError as e:
            raise ModelLoadError(
                f"模型文件未找到: {self.model_path}",
                model_path=self.model_path,
                details={'error': str(e)}
            )
        except Exception as e:
            raise ModelLoadError(
                f"模型加载过程中发生错误: {e}",
                model_path=self.model_path,
                details={'error': str(e)}
            )
    
    def is_model_loaded(self) -> bool:
        return self.model is not None
    
    def _ensure_model_loaded(self) -> None:
        if not self.is_model_loaded():
            raise ModelInferenceError(
                "模型未加载，请先初始化检测器",
                details={'model_path': self.model_path}
            )
    
    def _validate_inference_params(
        self,
        conf_threshold: Optional[float] = None,
        iou_threshold: Optional[float] = None,
        imgsz: Optional[int] = None
    ) -> Tuple[float, float, int]:
        conf = conf_threshold if conf_threshold is not None else Config.CONF_THRESHOLD
        iou = iou_threshold if iou_threshold is not None else Config.IOU_THRESHOLD
        size = imgsz if imgsz is not None else Config.IMGSZ
        
        validated = validate_all_parameters(
            conf_threshold=conf,
            iou_threshold=iou,
            imgsz=size
        )
        
        return (
            validated.get('conf_threshold', conf),
            validated.get('iou_threshold', iou),
            validated.get('imgsz', size)
        )
    
    @log_execution_time(logger)
    def detect(
        self,
        image: np.ndarray,
        conf_threshold: Optional[float] = None,
        iou_threshold: Optional[float] = None,
        imgsz: Optional[int] = None
    ) -> Any:
        self._ensure_model_loaded()
        
        try:
            conf, iou, size = self._validate_inference_params(conf_threshold, iou_threshold, imgsz)
            
            if image is None or image.size == 0:
                raise InvalidInputError(
                    "输入图像为空",
                    input_type='image_array'
                )
            
            start_time = time.time()
            
            results = self.model.predict(
                image,
                conf=conf,
                iou=iou,
                imgsz=size,
                verbose=False
            )
            
            inference_time = (time.time() - start_time) * 1000
            logger.debug(f"推理完成", {'inference_time_ms': round(inference_time, 2)})
            
            return results[0], inference_time
            
        except InvalidInputError:
            raise
        except Exception as e:
            raise ModelInferenceError(
                f"模型推理失败: {e}",
                details={'error': str(e)}
            )
    
    def draw_detections(
        self,
        image: np.ndarray,
        results: Any,
        show_labels: bool = True,
        show_confidence: bool = True,
        box_thickness: int = 2,
        font_scale: float = 0.5
    ) -> np.ndarray:
        try:
            if image is None:
                raise InvalidInputError("输入图像为空", input_type='image_array')
            
            annotated_image = image.copy()
            height, width = annotated_image.shape[:2]
            
            boxes = results.boxes
            if boxes is None:
                return annotated_image
            
            for box in boxes:
                try:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                    conf = float(box.conf[0].cpu().numpy())
                    cls_id = int(box.cls[0].cpu().numpy())
                    cls_name = Config.CLOTHING_CLASSES.get(cls_id, f'class_{cls_id}')
                    
                    color_idx = cls_id % len(Config.COLORS)
                    color = Config.COLORS[color_idx]
                    
                    x1 = max(0, x1)
                    y1 = max(0, y1)
                    x2 = min(width, x2)
                    y2 = min(height, y2)
                    
                    cv2.rectangle(annotated_image, (x1, y1), (x2, y2), color, box_thickness)
                    
                    if show_labels:
                        label_parts = []
                        if show_labels:
                            label_parts.append(cls_name)
                        if show_confidence:
                            label_parts.append(f'{conf:.2f}')
                        
                        label = ': '.join(label_parts) if label_parts else ''
                        
                        if label:
                            label_size, baseline = cv2.getTextSize(
                                label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1
                            )
                            
                            text_x = x1
                            text_y = y1 - label_size[1] - 5
                            
                            if text_y < 0:
                                text_y = y2 + label_size[1] + 5
                            
                            text_bg_x2 = min(text_x + label_size[0], width)
                            text_bg_y2 = min(text_y + label_size[1] + baseline + 4, height)
                            text_x = max(0, text_x)
                            text_y = max(0, text_y)
                            
                            cv2.rectangle(
                                annotated_image,
                                (text_x, text_y),
                                (text_bg_x2, text_bg_y2),
                                color,
                                -1
                            )
                            
                            cv2.putText(
                                annotated_image,
                                label,
                                (text_x + 2, text_bg_y2 - baseline - 2),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                font_scale,
                                (255, 255, 255),
                                1,
                                cv2.LINE_AA
                            )
                            
                except Exception as e:
                    logger.warning(f"绘制检测框时出错: {e}", {'class_id': cls_id})
                    continue
            
            return annotated_image
            
        except Exception as e:
            logger.error(f"绘制检测结果失败: {e}")
            return image if image is not None else np.zeros((1, 1, 3), dtype=np.uint8)
    
    def get_detection_info(self, results: Any) -> List[DetectionResult]:
        detections: List[DetectionResult] = []
        
        try:
            boxes = results.boxes
            if boxes is None:
                return detections
            
            for box in boxes:
                try:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                    conf = float(box.conf[0].cpu().numpy())
                    cls_id = int(box.cls[0].cpu().numpy())
                    cls_name = Config.CLOTHING_CLASSES.get(cls_id, f'class_{cls_id}')
                    
                    detections.append(DetectionResult(
                        class_id=cls_id,
                        class_name=cls_name,
                        confidence=conf,
                        bbox=[int(x1), int(y1), int(x2), int(y2)]
                    ))
                except Exception as e:
                    logger.warning(f"解析检测结果时出错: {e}")
                    continue
            
            return detections
            
        except Exception as e:
            logger.error(f"获取检测信息失败: {e}")
            return []
    
    def _generate_unique_filename(
        self,
        original_path: str,
        prefix: str = '',
        extension: Optional[str] = None
    ) -> str:
        try:
            DirectoryValidator.validate_output_directory(Config.OUTPUT_DIR)
            
            if original_path:
                filename = os.path.basename(original_path)
                name, ext = os.path.splitext(filename)
            else:
                name = prefix
                ext = extension or '.jpg'
            
            if extension:
                ext = extension
            
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:-3]
            base_filename = f'{name}_{timestamp}{ext}'
            output_path = os.path.join(Config.OUTPUT_DIR, base_filename)
            
            counter = 1
            while os.path.exists(output_path):
                base_name, base_ext = os.path.splitext(base_filename)
                new_filename = f'{base_name}_{counter:03d}{base_ext}'
                output_path = os.path.join(Config.OUTPUT_DIR, new_filename)
                counter += 1
                
                if counter > 1000:
                    logger.warning(f"文件名冲突重试次数过多，使用随机后缀")
                    import random
                    random_suffix = random.randint(1000, 9999)
                    new_filename = f'{base_name}_{random_suffix}{base_ext}'
                    output_path = os.path.join(Config.OUTPUT_DIR, new_filename)
                    break
            
            return output_path
            
        except Exception as e:
            logger.error(f"生成唯一文件名失败: {e}")
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
            fallback_path = os.path.join(Config.OUTPUT_DIR, f'{prefix}_{timestamp}.tmp')
            return fallback_path
    
    def _save_output_image(
        self,
        image: np.ndarray,
        original_path: str,
        quality: int = 95
    ) -> Optional[str]:
        try:
            if image is None:
                logger.warning("尝试保存空图像")
                return None
            
            output_path = self._generate_unique_filename(original_path)
            
            ext = os.path.splitext(output_path)[1].lower()
            
            if ext in ['.jpg', '.jpeg']:
                success = cv2.imwrite(output_path, image, [cv2.IMWRITE_JPEG_QUALITY, quality])
            elif ext == '.png':
                success = cv2.imwrite(output_path, image, [cv2.IMWRITE_PNG_COMPRESSION, 3])
            elif ext == '.webp':
                success = cv2.imwrite(output_path, image, [cv2.IMWRITE_WEBP_QUALITY, quality])
            else:
                success = cv2.imwrite(output_path, image)
            
            if not success:
                raise Exception("cv2.imwrite 返回失败")
            
            if os.path.exists(output_path) and os.path.getsize(output_path) == 0:
                raise Exception("输出文件为空")
            
            logger.info(f"图像已保存", {'path': output_path, 'size_kb': os.path.getsize(output_path) / 1024})
            return output_path
            
        except Exception as e:
            logger.error(f"保存图像失败: {e}", {'original_path': original_path})
            return None
    
    def _save_detection_json(
        self,
        detection_data: Dict[str, Any],
        source_type: str,
        source_path: str
    ) -> Optional[str]:
        try:
            DirectoryValidator.ensure_directory(Config.LOG_DIR)
            
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:-3]
            json_filename = f'detection_{source_type}_{timestamp}.json'
            json_path = os.path.join(Config.LOG_DIR, json_filename)
            
            full_data = {
                'version': '1.0',
                'timestamp': datetime.now().isoformat(),
                'source_type': source_type,
                'source_path': source_path,
                'model_used': self.model_path,
                **detection_data
            }
            
            with open(json_path, 'w', encoding='utf-8') as f:
                json.dump(full_data, f, ensure_ascii=False, indent=2, default=str)
            
            logger.info(f"检测JSON已保存", {'path': json_path})
            return json_path
            
        except Exception as e:
            logger.error(f"保存检测JSON失败: {e}")
            return None
    
    @log_execution_time(logger)
    def detect_image(
        self,
        image_path: str,
        conf_threshold: Optional[float] = None,
        iou_threshold: Optional[float] = None,
        imgsz: Optional[int] = None,
        save_output: bool = True,
        save_json: bool = True
    ) -> ImageDetectionOutput:
        try:
            logger.info(f"开始图片检测", {'image_path': image_path})
            
            ParameterValidator.validate_image_path(image_path)
            
            image = cv2.imread(image_path)
            if image is None:
                raise InvalidInputError(
                    f"无法读取图片: {image_path}",
                    input_type='image',
                    input_path=image_path
                )
            
            results, inference_time = self.detect(image, conf_threshold, iou_threshold, imgsz)
            
            annotated_image = self.draw_detections(image, results)
            detection_results = self.get_detection_info(results)
            
            output_path = None
            if save_output:
                output_path = self._save_output_image(annotated_image, image_path)
            
            timestamp = datetime.now().isoformat()
            
            output = ImageDetectionOutput(
                annotated_image=annotated_image,
                detections=detection_results,
                output_path=output_path,
                source_path=image_path,
                timestamp=timestamp,
                inference_time_ms=inference_time
            )
            
            if save_json:
                self._save_detection_json(output.to_dict(), 'image', image_path)
            
            logger.info(f"图片检测完成", {
                'image_path': image_path,
                'total_detections': len(detection_results),
                'inference_time_ms': round(inference_time, 2)
            })
            
            return output
            
        except InvalidInputError:
            raise
        except ModelInferenceError:
            raise
        except Exception as e:
            logger.error(f"图片检测失败: {e}", {'image_path': image_path})
            raise
    
    @log_execution_time(logger)
    def detect_video(
        self,
        video_path: str,
        conf_threshold: Optional[float] = None,
        iou_threshold: Optional[float] = None,
        imgsz: Optional[int] = None,
        save_output: bool = True,
        show_live: bool = True,
        save_json: bool = True,
        stop_check_callback: Optional[callable] = None
    ) -> VideoDetectionOutput:
        try:
            logger.info(f"开始视频检测", {'video_path': video_path})
            
            ParameterValidator.validate_video_path(video_path)
            
            conf, iou, size = self._validate_inference_params(conf_threshold, iou_threshold, imgsz)
            
            self._is_running = True
            self._stop_requested = False
            
            total_inference_time = 0.0
            frame_count = 0
            all_detections = []
            output_path = None
            
            with safe_video_capture(video_path) as cap:
                fps = cap.get(cv2.CAP_PROP_FPS)
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                
                logger.info(f"视频信息", {
                    'fps': fps,
                    'width': width,
                    'height': height,
                    'total_frames': total_frames
                })
                
                video_writer = None
                if save_output:
                    output_path = self._generate_unique_filename(video_path, extension='.mp4')
                    
                    from validators import VideoCodecValidator
                    codec_info = VideoCodecValidator.get_preferred_codec('.mp4')
                    
                    try:
                        video_writer = SafeVideoWriter(
                            output_path,
                            fps if fps > 0 else Config.VIDEO_FPS,
                            (width, height),
                            codec_info['fourcc']
                        )
                        video_writer.__enter__()
                    except Exception as e:
                        logger.warning(f"无法创建视频写入器: {e}，将不保存视频")
                        save_output = False
                        output_path = None
                
                window_name = 'Video Detection'
                if show_live:
                    SafeWindowManager.create_window(window_name, cv2.WINDOW_NORMAL)
                
                try:
                    while self._is_running and not self._stop_requested:
                        if stop_check_callback and stop_check_callback():
                            logger.info("收到停止信号")
                            break
                        
                        ret, frame = cap.read()
                        if not ret:
                            logger.info("视频读取完成或无法读取帧")
                            break
                        
                        try:
                            start_time = time.time()
                            
                            results = self.model.predict(
                                frame,
                                conf=conf,
                                iou=iou,
                                imgsz=size,
                                verbose=False
                            )[0]
                            
                            inference_time = (time.time() - start_time) * 1000
                            total_inference_time += inference_time
                            
                            annotated_frame = self.draw_detections(frame, results)
                            detection_info = self.get_detection_info(results)
                            
                            all_detections.append({
                                'frame': frame_count,
                                'detections': [d.to_dict() for d in detection_info]
                            })
                            
                            if video_writer and video_writer._is_opened:
                                video_writer.write(annotated_frame)
                            
                            if show_live:
                                cv2.imshow(window_name, annotated_frame)
                                
                                key = cv2.waitKey(1) & 0xFF
                                if key == ord('q'):
                                    logger.info("用户按下q键，停止检测")
                                    self._stop_requested = True
                                    break
                            
                            frame_count += 1
                            
                            if frame_count % 100 == 0:
                                logger.info(f"视频检测进度", {
                                    'frames_processed': frame_count,
                                    'total_frames': total_frames,
                                    'progress': f"{frame_count}/{total_frames}" if total_frames > 0 else f"{frame_count} frames"
                                })
                                
                        except Exception as e:
                            logger.error(f"处理帧 {frame_count} 时出错: {e}")
                            continue
                        
                finally:
                    if video_writer and video_writer._is_opened:
                        video_writer.__exit__(None, None, None)
                    
                    if show_live:
                        SafeWindowManager.destroy_window(window_name)
            
            self._is_running = False
            
            timestamp = datetime.now().isoformat()
            
            output = VideoDetectionOutput(
                output_path=output_path,
                total_frames=frame_count,
                all_detections=all_detections,
                source_path=video_path,
                timestamp=timestamp,
                total_inference_time_ms=total_inference_time
            )
            
            if save_json:
                self._save_detection_json(output.to_dict(), 'video', video_path)
            
            logger.info(f"视频检测完成", {
                'video_path': video_path,
                'total_frames': frame_count,
                'total_inference_time_ms': round(total_inference_time, 2)
            })
            
            return output
            
        except InvalidInputError:
            raise
        except ResourceAcquisitionError:
            raise
        except Exception as e:
            logger.error(f"视频检测失败: {e}", {'video_path': video_path})
            self._is_running = False
            raise
    
    @log_execution_time(logger)
    def detect_camera(
        self,
        conf_threshold: Optional[float] = None,
        iou_threshold: Optional[float] = None,
        imgsz: Optional[int] = None,
        save_output: bool = True,
        show_live: bool = True,
        save_json: bool = True,
        camera_index: Optional[int] = None,
        stop_check_callback: Optional[callable] = None
    ) -> VideoDetectionOutput:
        try:
            cam_index = camera_index if camera_index is not None else Config.CAMERA_INDEX
            logger.info(f"开始摄像头检测", {'camera_index': cam_index})
            
            ParameterValidator.validate_camera_index(cam_index)
            
            conf, iou, size = self._validate_inference_params(conf_threshold, iou_threshold, imgsz)
            
            self._is_running = True
            self._stop_requested = False
            
            total_inference_time = 0.0
            frame_count = 0
            all_detections = []
            output_path = None
            
            with safe_video_capture(cam_index) as cap:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, Config.CAMERA_WIDTH)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, Config.CAMERA_HEIGHT)
                
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                actual_fps = cap.get(cv2.CAP_PROP_FPS)
                
                logger.info(f"摄像头信息", {
                    'width': width,
                    'height': height,
                    'fps': actual_fps
                })
                
                video_writer = None
                if save_output:
                    output_path = self._generate_unique_filename('', prefix='camera', extension='.mp4')
                    
                    from validators import VideoCodecValidator
                    codec_info = VideoCodecValidator.get_preferred_codec('.mp4')
                    
                    try:
                        video_writer = SafeVideoWriter(
                            output_path,
                            actual_fps if actual_fps > 0 else Config.VIDEO_FPS,
                            (width, height),
                            codec_info['fourcc']
                        )
                        video_writer.__enter__()
                    except Exception as e:
                        logger.warning(f"无法创建视频写入器: {e}，将不保存视频")
                        save_output = False
                        output_path = None
                
                window_name = 'Camera Detection (Press q to quit)'
                if show_live:
                    SafeWindowManager.create_window(window_name, cv2.WINDOW_NORMAL)
                
                try:
                    logger.info("摄像头已启动，按 'q' 键退出")
                    
                    while self._is_running and not self._stop_requested:
                        if stop_check_callback and stop_check_callback():
                            logger.info("收到停止信号")
                            break
                        
                        ret, frame = cap.read()
                        if not ret:
                            logger.warning("无法从摄像头读取帧")
                            time.sleep(0.1)
                            continue
                        
                        try:
                            start_time = time.time()
                            
                            results = self.model.predict(
                                frame,
                                conf=conf,
                                iou=iou,
                                imgsz=size,
                                verbose=False
                            )[0]
                            
                            inference_time = (time.time() - start_time) * 1000
                            total_inference_time += inference_time
                            
                            annotated_frame = self.draw_detections(frame, results)
                            detection_info = self.get_detection_info(results)
                            
                            all_detections.append({
                                'frame': frame_count,
                                'detections': [d.to_dict() for d in detection_info]
                            })
                            
                            if video_writer and video_writer._is_opened:
                                video_writer.write(annotated_frame)
                            
                            if show_live:
                                cv2.imshow(window_name, annotated_frame)
                                
                                key = cv2.waitKey(1) & 0xFF
                                if key == ord('q'):
                                    logger.info("用户按下q键，停止检测")
                                    self._stop_requested = True
                                    break
                            
                            frame_count += 1
                            
                            if frame_count % 300 == 0:
                                logger.info(f"摄像头检测进度", {'frames_processed': frame_count})
                                
                        except Exception as e:
                            logger.error(f"处理帧 {frame_count} 时出错: {e}")
                            continue
                        
                finally:
                    if video_writer and video_writer._is_opened:
                        video_writer.__exit__(None, None, None)
                    
                    if show_live:
                        SafeWindowManager.destroy_window(window_name)
            
            self._is_running = False
            
            timestamp = datetime.now().isoformat()
            
            output = VideoDetectionOutput(
                output_path=output_path,
                total_frames=frame_count,
                all_detections=all_detections,
                source_path=f'Camera {cam_index}',
                timestamp=timestamp,
                total_inference_time_ms=total_inference_time
            )
            
            if save_json:
                self._save_detection_json(output.to_dict(), 'camera', f'Camera {cam_index}')
            
            logger.info(f"摄像头检测完成", {
                'camera_index': cam_index,
                'total_frames': frame_count,
                'total_inference_time_ms': round(total_inference_time, 2)
            })
            
            return output
            
        except InvalidParameterError:
            raise
        except ResourceAcquisitionError:
            raise
        except Exception as e:
            logger.error(f"摄像头检测失败: {e}", {'camera_index': cam_index})
            self._is_running = False
            raise
    
    def stop(self) -> None:
        logger.info("请求停止检测")
        self._stop_requested = True
    
    def is_running(self) -> bool:
        return self._is_running
    
    def reload_model(self, new_model_path: Optional[str] = None) -> None:
        if new_model_path:
            self.model_path = new_model_path
        
        logger.info("重新加载模型", {'new_model_path': self.model_path})
        self._load_model_with_retry()
