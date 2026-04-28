import cv2
import os
from typing import Optional, Tuple, Any
from contextlib import contextmanager
from exceptions import (
    ResourceAcquisitionError,
    ResourceReleaseError,
    VideoEncodingError
)
from logger import get_logger
from validators import VideoCodecValidator, ParameterValidator

logger = get_logger()

class SafeVideoCapture:
    def __init__(self, source: Any, api_preference: int = cv2.CAP_ANY):
        self.source = source
        self.api_preference = api_preference
        self._cap: Optional[cv2.VideoCapture] = None
        self._is_opened = False
    
    def __enter__(self) -> cv2.VideoCapture:
        logger.info(f"正在打开视频源: {self.source}")
        
        try:
            if isinstance(self.source, int):
                ParameterValidator.validate_camera_index(self.source)
                self._cap = cv2.VideoCapture(self.source, self.api_preference)
            else:
                self._cap = cv2.VideoCapture(self.source, self.api_preference)
            
            if not self._cap.isOpened():
                raise ResourceAcquisitionError(
                    f"无法打开视频源: {self.source}",
                    resource_type='video_capture',
                    resource_id=str(self.source)
                )
            
            self._is_opened = True
            logger.info(f"视频源已成功打开: {self.source}")
            return self._cap
            
        except ResourceAcquisitionError:
            raise
        except Exception as e:
            raise ResourceAcquisitionError(
                f"打开视频源时发生错误: {e}",
                resource_type='video_capture',
                resource_id=str(self.source),
                details={'error': str(e)}
            )
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._cap is not None and self._is_opened:
            try:
                self._cap.release()
                self._is_opened = False
                logger.info(f"视频源已释放: {self.source}")
            except Exception as e:
                logger.error(f"释放视频源时发生错误: {e}", {'source': self.source})
        
        cv2.destroyAllWindows()
        
        return False

class SafeVideoWriter:
    def __init__(self, output_path: str, fps: float, frame_size: Tuple[int, int], 
                 codec: Optional[str] = None):
        self.output_path = output_path
        self.fps = fps
        self.frame_size = frame_size
        self.codec = codec
        self._writer: Optional[cv2.VideoWriter] = None
        self._is_opened = False
        self._frame_count = 0
    
    def __enter__(self) -> cv2.VideoWriter:
        logger.info(f"正在创建视频写入器: {self.output_path}")
        
        try:
            self.fps = VideoCodecValidator.validate_fps(self.fps)
            self.frame_size = VideoCodecValidator.validate_frame_size(*self.frame_size)
            
            if self.codec is None:
                ext = os.path.splitext(self.output_path)[1].lower()
                codec_info = VideoCodecValidator.get_preferred_codec(ext)
                self.codec = codec_info['fourcc']
                logger.info(f"使用推荐编码: {codec_info['name']} ({self.codec})")
            
            fourcc = cv2.VideoWriter_fourcc(*self.codec)
            
            self._writer = cv2.VideoWriter(
                self.output_path,
                fourcc,
                self.fps,
                self.frame_size
            )
            
            if not self._writer.isOpened():
                raise VideoEncodingError(
                    f"无法创建视频写入器，编码可能不支持: {self.codec}",
                    codec=self.codec,
                    output_path=self.output_path
                )
            
            self._is_opened = True
            logger.info(f"视频写入器已成功创建: {self.output_path}")
            return self._writer
            
        except VideoEncodingError:
            raise
        except Exception as e:
            raise VideoEncodingError(
                f"创建视频写入器时发生错误: {e}",
                codec=self.codec,
                output_path=self.output_path,
                details={'error': str(e)}
            )
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._writer is not None and self._is_opened:
            try:
                self._writer.release()
                self._is_opened = False
                logger.info(f"视频写入器已释放，共写入 {self._frame_count} 帧: {self.output_path}")
                
                if os.path.exists(self.output_path):
                    file_size = os.path.getsize(self.output_path)
                    logger.info(f"输出文件大小: {file_size / 1024:.2f} KB", {'path': self.output_path})
                    
                    if file_size == 0:
                        logger.warning(f"输出文件为空: {self.output_path}")
            except Exception as e:
                logger.error(f"释放视频写入器时发生错误: {e}", {'path': self.output_path})
        
        return False
    
    def write(self, frame):
        if self._writer and self._is_opened:
            self._writer.write(frame)
            self._frame_count += 1

class SafeWindowManager:
    _windows = set()
    
    @classmethod
    def create_window(cls, name: str, flags: int = cv2.WINDOW_NORMAL):
        if name not in cls._windows:
            try:
                cv2.namedWindow(name, flags)
                cls._windows.add(name)
                logger.debug(f"已创建窗口: {name}")
            except Exception as e:
                logger.error(f"创建窗口失败: {e}", {'window_name': name})
    
    @classmethod
    def destroy_window(cls, name: str):
        if name in cls._windows:
            try:
                cv2.destroyWindow(name)
                cls._windows.discard(name)
                logger.debug(f"已销毁窗口: {name}")
            except Exception as e:
                logger.error(f"销毁窗口失败: {e}", {'window_name': name})
    
    @classmethod
    def destroy_all_windows(cls):
        try:
            cv2.destroyAllWindows()
            cls._windows.clear()
            logger.debug("已销毁所有窗口")
        except Exception as e:
            logger.error(f"销毁所有窗口失败: {e}")
    
    @classmethod
    @contextmanager
    def managed_window(cls, name: str, flags: int = cv2.WINDOW_NORMAL):
        cls.create_window(name, flags)
        try:
            yield
        finally:
            cls.destroy_window(name)

@contextmanager
def safe_video_capture(source: Any, api_preference: int = cv2.CAP_ANY):
    with SafeVideoCapture(source, api_preference) as cap:
        yield cap

@contextmanager
def safe_video_writer(output_path: str, fps: float, frame_size: Tuple[int, int], 
                       codec: Optional[str] = None):
    with SafeVideoWriter(output_path, fps, frame_size, codec) as writer:
        yield writer

@contextmanager
def safe_resources():
    try:
        yield
    finally:
        SafeWindowManager.destroy_all_windows()
        cv2.destroyAllWindows()

def cleanup_all_resources():
    logger.info("执行资源清理")
    SafeWindowManager.destroy_all_windows()
    try:
        cv2.destroyAllWindows()
    except Exception as e:
        logger.debug(f"cv2.destroyAllWindows 失败: {e}")
    logger.info("资源清理完成")
