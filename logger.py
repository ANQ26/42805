import logging
import sys
import os
import json
from datetime import datetime
from typing import Optional, Dict, Any
from config import Config

class StructuredFormatter(logging.Formatter):
    def __init__(self, fmt: Optional[str] = None, datefmt: Optional[str] = None, use_json: bool = False):
        super().__init__(fmt, datefmt)
        self.use_json = use_json
        self.datefmt = datefmt or '%Y-%m-%d %H:%M:%S'
    
    def format(self, record: logging.LogRecord) -> str:
        log_data = {
            'timestamp': datetime.fromtimestamp(record.created).strftime(self.datefmt),
            'level': record.levelname,
            'module': record.module,
            'function': record.funcName,
            'line': record.lineno,
            'message': record.getMessage()
        }
        
        if hasattr(record, 'extra_data') and record.extra_data:
            log_data['extra_data'] = record.extra_data
        
        if record.exc_info:
            log_data['exception'] = self.formatException(record.exc_info)
        
        if self.use_json:
            return json.dumps(log_data, ensure_ascii=False, default=str)
        else:
            parts = [
                f"[{log_data['timestamp']}]",
                f"[{log_data['level']:^8}]",
                f"[{log_data['module']}.{log_data['function']}:{log_data['line']}]",
                f"- {log_data['message']}"
            ]
            if 'extra_data' in log_data:
                parts.append(f" | Data: {json.dumps(log_data['extra_data'], ensure_ascii=False)}")
            if 'exception' in log_data:
                parts.append(f"\nException: {log_data['exception']}")
            return ''.join(parts)

class AppLogger:
    _instance: Optional['AppLogger'] = None
    _initialized = False
    
    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self, name: str = 'ClothingDetector', log_level: int = logging.INFO, 
                 log_to_file: bool = True, use_json_format: bool = False):
        if self._initialized:
            return
        
        self.logger = logging.getLogger(name)
        self.logger.setLevel(log_level)
        self.logger.handlers.clear()
        
        console_handler = logging.StreamHandler(sys.stdout)
        console_formatter = StructuredFormatter(use_json=use_json_format)
        console_handler.setFormatter(console_formatter)
        self.logger.addHandler(console_handler)
        
        if log_to_file:
            try:
                os.makedirs(Config.LOG_DIR, exist_ok=True)
                log_file = os.path.join(Config.LOG_DIR, f'app_{datetime.now().strftime("%Y%m%d")}.log')
                
                file_handler = logging.FileHandler(log_file, encoding='utf-8')
                file_formatter = StructuredFormatter(use_json=True)
                file_handler.setFormatter(file_formatter)
                self.logger.addHandler(file_handler)
                
            except Exception as e:
                self._log_without_extra(
                    logging.WARNING,
                    f"无法创建文件日志处理器: {e}",
                    None
                )
        
        self._initialized = True
    
    def _log_without_extra(self, level: int, message: str, extra_data: Optional[Dict[str, Any]] = None):
        record = self.logger.makeRecord(
            self.logger.name,
            level,
            self.logger.findCaller()[0],
            self.logger.findCaller()[1],
            message,
            (),
            None
        )
        if extra_data:
            record.extra_data = extra_data
        self.logger.handle(record)
    
    def debug(self, message: str, extra_data: Optional[Dict[str, Any]] = None):
        self._log_without_extra(logging.DEBUG, message, extra_data)
    
    def info(self, message: str, extra_data: Optional[Dict[str, Any]] = None):
        self._log_without_extra(logging.INFO, message, extra_data)
    
    def warning(self, message: str, extra_data: Optional[Dict[str, Any]] = None):
        self._log_without_extra(logging.WARNING, message, extra_data)
    
    def error(self, message: str, extra_data: Optional[Dict[str, Any]] = None):
        self._log_without_extra(logging.ERROR, message, extra_data)
    
    def critical(self, message: str, extra_data: Optional[Dict[str, Any]] = None):
        self._log_without_extra(logging.CRITICAL, message, extra_data)
    
    def exception(self, message: str, extra_data: Optional[Dict[str, Any]] = None):
        self.logger.exception(message, extra=extra_data if extra_data else {})

def get_logger() -> AppLogger:
    return AppLogger()

def log_execution_time(logger: AppLogger, level: int = logging.INFO):
    def decorator(func):
        import time
        from functools import wraps
        
        @wraps(func)
        def wrapper(*args, **kwargs):
            start_time = time.time()
            try:
                result = func(*args, **kwargs)
                elapsed = time.time() - start_time
                logger._log_without_extra(
                    level,
                    f"函数 {func.__name__} 执行完成",
                    {'elapsed_seconds': round(elapsed, 4), 'function': func.__name__}
                )
                return result
            except Exception as e:
                elapsed = time.time() - start_time
                logger._log_without_extra(
                    logging.ERROR,
                    f"函数 {func.__name__} 执行失败: {e}",
                    {'elapsed_seconds': round(elapsed, 4), 'function': func.__name__, 'error': str(e)}
                )
                raise
        return wrapper
    return decorator
