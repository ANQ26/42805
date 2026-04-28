import os
from typing import Optional, List, Tuple
from exceptions import (
    InvalidInputError,
    InvalidParameterError,
    DirectoryPermissionError,
    FileOperationError
)
from config import Config
from logger import get_logger

logger = get_logger()

class ParameterValidator:
    VALID_IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp'}
    VALID_VIDEO_EXTENSIONS = {'.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv', '.webm', '.mpeg', '.mpg'}
    VALID_MODEL_EXTENSIONS = {'.pt', '.pth', '.onnx', '.engine'}
    
    MIN_CONF_THRESHOLD = 0.01
    MAX_CONF_THRESHOLD = 1.0
    MIN_IOU_THRESHOLD = 0.01
    MAX_IOU_THRESHOLD = 1.0
    VALID_IMGSZ_VALUES = [320, 416, 512, 640, 800, 1280]
    MIN_CAMERA_INDEX = 0
    MAX_CAMERA_INDEX = 10
    
    @classmethod
    def validate_conf_threshold(cls, value: float) -> float:
        try:
            value = float(value)
        except (TypeError, ValueError):
            raise InvalidParameterError(
                f"置信度阈值必须是数字类型，收到: {type(value)}",
                param_name='conf_threshold',
                param_value=value
            )
        
        if not (cls.MIN_CONF_THRESHOLD <= value <= cls.MAX_CONF_THRESHOLD):
            raise InvalidParameterError(
                f"置信度阈值必须在 [{cls.MIN_CONF_THRESHOLD}, {cls.MAX_CONF_THRESHOLD}] 范围内，收到: {value}",
                param_name='conf_threshold',
                param_value=value
            )
        
        return value
    
    @classmethod
    def validate_iou_threshold(cls, value: float) -> float:
        try:
            value = float(value)
        except (TypeError, ValueError):
            raise InvalidParameterError(
                f"IOU阈值必须是数字类型，收到: {type(value)}",
                param_name='iou_threshold',
                param_value=value
            )
        
        if not (cls.MIN_IOU_THRESHOLD <= value <= cls.MAX_IOU_THRESHOLD):
            raise InvalidParameterError(
                f"IOU阈值必须在 [{cls.MIN_IOU_THRESHOLD}, {cls.MAX_IOU_THRESHOLD}] 范围内，收到: {value}",
                param_name='iou_threshold',
                param_value=value
            )
        
        return value
    
    @classmethod
    def validate_imgsz(cls, value: int) -> int:
        try:
            value = int(value)
        except (TypeError, ValueError):
            raise InvalidParameterError(
                f"图像尺寸必须是整数类型，收到: {type(value)}",
                param_name='imgsz',
                param_value=value
            )
        
        if value not in cls.VALID_IMGSZ_VALUES:
            raise InvalidParameterError(
                f"图像尺寸必须是以下值之一: {cls.VALID_IMGSZ_VALUES}，收到: {value}",
                param_name='imgsz',
                param_value=value
            )
        
        return value
    
    @classmethod
    def validate_camera_index(cls, value: int) -> int:
        try:
            value = int(value)
        except (TypeError, ValueError):
            raise InvalidParameterError(
                f"摄像头索引必须是整数类型，收到: {type(value)}",
                param_name='camera_index',
                param_value=value
            )
        
        if not (cls.MIN_CAMERA_INDEX <= value <= cls.MAX_CAMERA_INDEX):
            raise InvalidParameterError(
                f"摄像头索引必须在 [{cls.MIN_CAMERA_INDEX}, {cls.MAX_CAMERA_INDEX}] 范围内，收到: {value}",
                param_name='camera_index',
                param_value=value
            )
        
        return value
    
    @classmethod
    def validate_model_path(cls, path: str) -> str:
        if not path or not isinstance(path, str):
            raise InvalidParameterError(
                f"模型路径必须是非空字符串，收到: {type(path)}",
                param_name='model_path',
                param_value=path
            )
        
        if not os.path.exists(path):
            if not path.endswith(tuple(cls.VALID_MODEL_EXTENSIONS)):
                if path not in ['yolov8n.pt', 'yolov8s.pt', 'yolov8m.pt', 'yolov8l.pt', 'yolov8x.pt',
                               'yolov8n-seg.pt', 'yolov8s-seg.pt', 'yolov8m-seg.pt', 'yolov8l-seg.pt', 'yolov8x-seg.pt']:
                    raise InvalidInputError(
                        f"模型文件不存在: {path}",
                        input_type='model',
                        input_path=path
                    )
        
        if os.path.exists(path):
            ext = os.path.splitext(path)[1].lower()
            if ext not in cls.VALID_MODEL_EXTENSIONS:
                raise InvalidInputError(
                    f"不支持的模型格式: {ext}。支持的格式: {cls.VALID_MODEL_EXTENSIONS}",
                    input_type='model',
                    input_path=path
                )
        
        return path
    
    @classmethod
    def validate_image_path(cls, path: str) -> str:
        if not path or not isinstance(path, str):
            raise InvalidParameterError(
                f"图片路径必须是非空字符串，收到: {type(path)}",
                param_name='image_path',
                param_value=path
            )
        
        if not os.path.exists(path):
            raise InvalidInputError(
                f"图片文件不存在: {path}",
                input_type='image',
                input_path=path
            )
        
        if not os.path.isfile(path):
            raise InvalidInputError(
                f"路径不是文件: {path}",
                input_type='image',
                input_path=path
            )
        
        ext = os.path.splitext(path)[1].lower()
        if ext not in cls.VALID_IMAGE_EXTENSIONS:
            raise InvalidInputError(
                f"不支持的图片格式: {ext}。支持的格式: {cls.VALID_IMAGE_EXTENSIONS}",
                input_type='image',
                input_path=path
            )
        
        try:
            if os.path.getsize(path) == 0:
                raise InvalidInputError(
                    f"图片文件为空: {path}",
                    input_type='image',
                    input_path=path
                )
        except OSError as e:
            raise FileOperationError(
                f"无法读取图片文件: {e}",
                file_path=path,
                operation='read'
            )
        
        return path
    
    @classmethod
    def validate_video_path(cls, path: str) -> str:
        if not path or not isinstance(path, str):
            raise InvalidParameterError(
                f"视频路径必须是非空字符串，收到: {type(path)}",
                param_name='video_path',
                param_value=path
            )
        
        if not os.path.exists(path):
            raise InvalidInputError(
                f"视频文件不存在: {path}",
                input_type='video',
                input_path=path
            )
        
        if not os.path.isfile(path):
            raise InvalidInputError(
                f"路径不是文件: {path}",
                input_type='video',
                input_path=path
            )
        
        ext = os.path.splitext(path)[1].lower()
        if ext not in cls.VALID_VIDEO_EXTENSIONS:
            raise InvalidInputError(
                f"不支持的视频格式: {ext}。支持的格式: {cls.VALID_VIDEO_EXTENSIONS}",
                input_type='video',
                input_path=path
            )
        
        try:
            if os.path.getsize(path) == 0:
                raise InvalidInputError(
                    f"视频文件为空: {path}",
                    input_type='video',
                    input_path=path
                )
        except OSError as e:
            raise FileOperationError(
                f"无法读取视频文件: {e}",
                file_path=path,
                operation='read'
            )
        
        return path

class DirectoryValidator:
    @classmethod
    def ensure_directory(cls, path: str, create: bool = True) -> str:
        if not path or not isinstance(path, str):
            raise InvalidParameterError(
                f"目录路径必须是非空字符串，收到: {type(path)}",
                param_name='directory_path',
                param_value=path
            )
        
        if os.path.exists(path):
            if not os.path.isdir(path):
                raise InvalidInputError(
                    f"路径存在但不是目录: {path}",
                    input_type='directory',
                    input_path=path
                )
        else:
            if create:
                try:
                    os.makedirs(path, exist_ok=True)
                    logger.info(f"已创建目录: {path}")
                except OSError as e:
                    raise DirectoryPermissionError(
                        f"无法创建目录: {e}",
                        directory_path=path,
                        required_permission='write'
                    )
            else:
                raise InvalidInputError(
                    f"目录不存在且不允许创建: {path}",
                    input_type='directory',
                    input_path=path
                )
        
        return path
    
    @classmethod
    def check_write_permission(cls, path: str) -> bool:
        test_file = os.path.join(path, f'.write_test_{os.getpid()}.tmp')
        try:
            with open(test_file, 'w') as f:
                f.write('test')
            os.remove(test_file)
            return True
        except (IOError, OSError):
            return False
    
    @classmethod
    def check_read_permission(cls, path: str) -> bool:
        return os.access(path, os.R_OK)
    
    @classmethod
    def validate_output_directory(cls, path: str, create: bool = True) -> str:
        path = cls.ensure_directory(path, create)
        
        if not cls.check_write_permission(path):
            raise DirectoryPermissionError(
                f"输出目录没有写入权限: {path}",
                directory_path=path,
                required_permission='write'
            )
        
        return path

class VideoCodecValidator:
    PREFERRED_CODECS = [
        {'fourcc': 'mp4v', 'name': 'MPEG-4', 'extension': '.mp4', 'cross_platform': True},
        {'fourcc': 'avc1', 'name': 'H.264', 'extension': '.mp4', 'cross_platform': True},
        {'fourcc': 'XVID', 'name': 'XviD', 'extension': '.avi', 'cross_platform': True},
        {'fourcc': 'MJPG', 'name': 'Motion JPEG', 'extension': '.avi', 'cross_platform': True},
    ]
    
    WINDOWS_CODECS = [
        {'fourcc': 'mp4v', 'name': 'MPEG-4', 'extension': '.mp4'},
        {'fourcc': 'XVID', 'name': 'XviD', 'extension': '.avi'},
        {'fourcc': 'MJPG', 'name': 'Motion JPEG', 'extension': '.avi'},
    ]
    
    @classmethod
    def get_preferred_codec(cls, output_extension: str = '.mp4') -> dict:
        output_extension = output_extension.lower()
        
        for codec in cls.PREFERRED_CODECS:
            if codec['extension'] == output_extension and codec['cross_platform']:
                return codec
        
        for codec in cls.PREFERRED_CODECS:
            if codec['cross_platform']:
                return codec
        
        return cls.PREFERRED_CODECS[0]
    
    @classmethod
    def get_output_extension(cls, codec: dict) -> str:
        return codec.get('extension', '.mp4')
    
    @classmethod
    def validate_fps(cls, fps: float) -> float:
        try:
            fps = float(fps)
        except (TypeError, ValueError):
            raise InvalidParameterError(
                f"帧率必须是数字类型，收到: {type(fps)}",
                param_name='fps',
                param_value=fps
            )
        
        if fps <= 0:
            raise InvalidParameterError(
                f"帧率必须大于0，收到: {fps}",
                param_name='fps',
                param_value=fps
            )
        
        if fps > 120:
            raise InvalidParameterError(
                f"帧率过高，最大支持120fps，收到: {fps}",
                param_name='fps',
                param_value=fps
            )
        
        return fps
    
    @classmethod
    def validate_frame_size(cls, width: int, height: int) -> Tuple[int, int]:
        try:
            width = int(width)
            height = int(height)
        except (TypeError, ValueError):
            raise InvalidParameterError(
                f"帧尺寸必须是整数类型",
                param_name='frame_size',
                param_value=(width, height)
            )
        
        if width <= 0 or height <= 0:
            raise InvalidParameterError(
                f"帧尺寸必须大于0，收到: {width}x{height}",
                param_name='frame_size',
                param_value=(width, height)
            )
        
        if width > 8192 or height > 8192:
            raise InvalidParameterError(
                f"帧尺寸过大，最大支持8192x8192，收到: {width}x{height}",
                param_name='frame_size',
                param_value=(width, height)
            )
        
        return width, height

def validate_all_parameters(
    conf_threshold: float = None,
    iou_threshold: float = None,
    imgsz: int = None,
    camera_index: int = None,
    model_path: str = None,
    image_path: str = None,
    video_path: str = None
) -> dict:
    validated = {}
    
    if conf_threshold is not None:
        validated['conf_threshold'] = ParameterValidator.validate_conf_threshold(conf_threshold)
    
    if iou_threshold is not None:
        validated['iou_threshold'] = ParameterValidator.validate_iou_threshold(iou_threshold)
    
    if imgsz is not None:
        validated['imgsz'] = ParameterValidator.validate_imgsz(imgsz)
    
    if camera_index is not None:
        validated['camera_index'] = ParameterValidator.validate_camera_index(camera_index)
    
    if model_path is not None:
        validated['model_path'] = ParameterValidator.validate_model_path(model_path)
    
    if image_path is not None:
        validated['image_path'] = ParameterValidator.validate_image_path(image_path)
    
    if video_path is not None:
        validated['video_path'] = ParameterValidator.validate_video_path(video_path)
    
    logger.debug("参数验证通过", validated)
    return validated
