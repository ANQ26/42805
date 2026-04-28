import os
import json
import csv
from datetime import datetime
from typing import Optional, List, Dict, Any, Union
from dataclasses import asdict, is_dataclass

from config import Config
from logger import get_logger
from exceptions import (
    DirectoryPermissionError,
    FileOperationError
)
from validators import DirectoryValidator

logger = get_logger()

def ensure_directories() -> None:
    try:
        DirectoryValidator.ensure_directory(Config.OUTPUT_DIR)
        DirectoryValidator.ensure_directory(Config.LOG_DIR)
        
        DirectoryValidator.validate_output_directory(Config.OUTPUT_DIR)
        
        logger.info("目录初始化完成")
    except DirectoryPermissionError as e:
        logger.error(f"目录权限检查失败: {e}")
        raise
    except Exception as e:
        logger.error(f"目录初始化失败: {e}")
        raise

def _convert_detection_to_dict(detection: Any) -> Dict[str, Any]:
    if is_dataclass(detection) and not isinstance(detection, type):
        return asdict(detection)
    elif isinstance(detection, dict):
        return detection
    else:
        return {
            'class_id': getattr(detection, 'class_id', -1),
            'class_name': getattr(detection, 'class_name', 'unknown'),
            'confidence': getattr(detection, 'confidence', 0.0),
            'bbox': getattr(detection, 'bbox', [0, 0, 0, 0])
        }

def save_detection_log(
    detections: List[Any],
    source_type: str,
    source_path: str,
    extra_info: Optional[Dict[str, Any]] = None,
    format: str = 'json'
) -> Optional[str]:
    try:
        DirectoryValidator.ensure_directory(Config.LOG_DIR)
        
        if not DirectoryValidator.check_write_permission(Config.LOG_DIR):
            raise DirectoryPermissionError(
                f"日志目录没有写入权限: {Config.LOG_DIR}",
                directory_path=Config.LOG_DIR,
                required_permission='write'
            )
        
        detections_dicts = [_convert_detection_to_dict(d) for d in detections]
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:-3]
        
        log_data = {
            'version': '1.0',
            'timestamp': datetime.now().isoformat(),
            'source_type': source_type,
            'source_path': source_path,
            'total_detections': len(detections_dicts),
            'detections': detections_dicts
        }
        
        if extra_info:
            log_data['extra_info'] = extra_info
        
        if format.lower() == 'json':
            filename = f'detection_{source_type}_{timestamp}.json'
            log_path = os.path.join(Config.LOG_DIR, filename)
            
            with open(log_path, 'w', encoding='utf-8') as f:
                json.dump(log_data, f, ensure_ascii=False, indent=2, default=str)
            
            logger.info(f"JSON日志已保存", {'path': log_path, 'detections': len(detections_dicts)})
            return log_path
            
        elif format.lower() == 'csv':
            filename = f'detection_{source_type}_{timestamp}.csv'
            log_path = os.path.join(Config.LOG_DIR, filename)
            
            fieldnames = ['index', 'class_id', 'class_name', 'confidence', 'x1', 'y1', 'x2', 'y2']
            
            with open(log_path, 'w', encoding='utf-8', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                
                for i, det in enumerate(detections_dicts, 1):
                    bbox = det.get('bbox', [0, 0, 0, 0])
                    writer.writerow({
                        'index': i,
                        'class_id': det.get('class_id', -1),
                        'class_name': det.get('class_name', 'unknown'),
                        'confidence': f"{det.get('confidence', 0.0):.4f}",
                        'x1': bbox[0] if len(bbox) > 0 else 0,
                        'y1': bbox[1] if len(bbox) > 1 else 0,
                        'x2': bbox[2] if len(bbox) > 2 else 0,
                        'y2': bbox[3] if len(bbox) > 3 else 0
                    })
            
            logger.info(f"CSV日志已保存", {'path': log_path, 'detections': len(detections_dicts)})
            return log_path
        else:
            raise ValueError(f"不支持的日志格式: {format}")
            
    except DirectoryPermissionError:
        raise
    except Exception as e:
        logger.error(f"保存检测日志失败: {e}")
        raise FileOperationError(
            f"保存检测日志失败: {e}",
            file_path=Config.LOG_DIR,
            operation='write'
        )

def export_detections_to_csv(
    detections: List[Any],
    output_path: str,
    include_headers: bool = True
) -> str:
    try:
        detections_dicts = [_convert_detection_to_dict(d) for d in detections]
        
        fieldnames = ['index', 'class_id', 'class_name', 'confidence', 'x1', 'y1', 'x2', 'y2']
        
        with open(output_path, 'w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            
            if include_headers:
                writer.writeheader()
            
            for i, det in enumerate(detections_dicts, 1):
                bbox = det.get('bbox', [0, 0, 0, 0])
                writer.writerow({
                    'index': i,
                    'class_id': det.get('class_id', -1),
                    'class_name': det.get('class_name', 'unknown'),
                    'confidence': f"{det.get('confidence', 0.0):.4f}",
                    'x1': bbox[0] if len(bbox) > 0 else 0,
                    'y1': bbox[1] if len(bbox) > 1 else 0,
                    'x2': bbox[2] if len(bbox) > 2 else 0,
                    'y2': bbox[3] if len(bbox) > 3 else 0
                })
        
        logger.info(f"CSV导出成功", {'path': output_path, 'rows': len(detections_dicts)})
        return output_path
        
    except Exception as e:
        logger.error(f"CSV导出失败: {e}")
        raise FileOperationError(
            f"CSV导出失败: {e}",
            file_path=output_path,
            operation='write'
        )

def load_detection_log(log_path: str) -> Dict[str, Any]:
    try:
        if not os.path.exists(log_path):
            raise FileOperationError(
                f"日志文件不存在: {log_path}",
                file_path=log_path,
                operation='read'
            )
        
        if not DirectoryValidator.check_read_permission(log_path):
            raise DirectoryPermissionError(
                f"日志文件没有读取权限: {log_path}",
                directory_path=os.path.dirname(log_path),
                required_permission='read'
            )
        
        ext = os.path.splitext(log_path)[1].lower()
        
        if ext == '.json':
            with open(log_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            logger.info(f"JSON日志已加载", {'path': log_path})
            return data
        elif ext == '.csv':
            detections = []
            with open(log_path, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    detections.append({
                        'class_id': int(row.get('class_id', -1)),
                        'class_name': row.get('class_name', 'unknown'),
                        'confidence': float(row.get('confidence', 0.0)),
                        'bbox': [
                            int(row.get('x1', 0)),
                            int(row.get('y1', 0)),
                            int(row.get('x2', 0)),
                            int(row.get('y2', 0))
                        ]
                    })
            
            data = {
                'version': '1.0',
                'timestamp': datetime.fromtimestamp(os.path.getmtime(log_path)).isoformat(),
                'source_type': 'csv_import',
                'source_path': log_path,
                'total_detections': len(detections),
                'detections': detections
            }
            logger.info(f"CSV日志已加载", {'path': log_path, 'detections': len(detections)})
            return data
        else:
            raise ValueError(f"不支持的日志格式: {ext}")
            
    except FileOperationError:
        raise
    except Exception as e:
        logger.error(f"加载检测日志失败: {e}")
        raise FileOperationError(
            f"加载检测日志失败: {e}",
            file_path=log_path,
            operation='read'
        )

def list_saved_results() -> List[Dict[str, Any]]:
    results = []
    
    try:
        if os.path.exists(Config.OUTPUT_DIR):
            for filename in os.listdir(Config.OUTPUT_DIR):
                filepath = os.path.join(Config.OUTPUT_DIR, filename)
                if os.path.isfile(filepath):
                    try:
                        results.append({
                            'type': 'output',
                            'filename': filename,
                            'path': filepath,
                            'size': os.path.getsize(filepath),
                            'modified': datetime.fromtimestamp(os.path.getmtime(filepath)).strftime('%Y-%m-%d %H:%M:%S')
                        })
                    except (OSError, IOError) as e:
                        logger.warning(f"无法访问文件 {filepath}: {e}")
                        continue
        
        if os.path.exists(Config.LOG_DIR):
            for filename in os.listdir(Config.LOG_DIR):
                filepath = os.path.join(Config.LOG_DIR, filename)
                if os.path.isfile(filepath):
                    try:
                        results.append({
                            'type': 'log',
                            'filename': filename,
                            'path': filepath,
                            'size': os.path.getsize(filepath),
                            'modified': datetime.fromtimestamp(os.path.getmtime(filepath)).strftime('%Y-%m-%d %H:%M:%S')
                        })
                    except (OSError, IOError) as e:
                        logger.warning(f"无法访问文件 {filepath}: {e}")
                        continue
        
        results.sort(key=lambda x: x['modified'], reverse=True)
        
        logger.debug(f"已列出 {len(results)} 个保存的结果")
        return results
        
    except Exception as e:
        logger.error(f"列出保存的结果失败: {e}")
        return []

def print_detection_summary(detections: List[Any]) -> None:
    if not detections:
        print("未检测到任何目标")
        return
    
    detections_dicts = [_convert_detection_to_dict(d) for d in detections]
    
    class_counts = {}
    for det in detections_dicts:
        cls_name = det.get('class_name', 'unknown')
        if cls_name not in class_counts:
            class_counts[cls_name] = 0
        class_counts[cls_name] += 1
    
    print("\n" + "="*60)
    print("检测结果摘要")
    print("="*60)
    print(f"总共检测到 {len(detections_dicts)} 个目标\n")
    
    print("各类别统计:")
    for cls_name, count in class_counts.items():
        print(f"  - {cls_name}: {count} 个")
    
    print("\n详细信息 (前10个):")
    for i, det in enumerate(detections_dicts[:10], 1):
        bbox = det.get('bbox', [0, 0, 0, 0])
        print(f"\n目标 {i}:")
        print(f"  类别: {det.get('class_name', 'unknown')}")
        print(f"  置信度: {det.get('confidence', 0.0):.2%}")
        print(f"  边界框: x1={bbox[0]}, y1={bbox[1]}, x2={bbox[2]}, y2={bbox[3]}")
    
    if len(detections_dicts) > 10:
        print(f"\n... 还有 {len(detections_dicts) - 10} 个目标")
    
    print("="*60 + "\n")

def get_statistics(detections: List[Any]) -> Dict[str, Any]:
    if not detections:
        return {
            'total': 0,
            'class_counts': {},
            'avg_confidence': 0.0,
            'max_confidence': 0.0,
            'min_confidence': 0.0
        }
    
    detections_dicts = [_convert_detection_to_dict(d) for d in detections]
    
    class_counts = {}
    confidences = []
    
    for det in detections_dicts:
        cls_name = det.get('class_name', 'unknown')
        if cls_name not in class_counts:
            class_counts[cls_name] = 0
        class_counts[cls_name] += 1
        
        conf = det.get('confidence', 0.0)
        confidences.append(conf)
    
    return {
        'total': len(detections_dicts),
        'class_counts': class_counts,
        'avg_confidence': sum(confidences) / len(confidences) if confidences else 0.0,
        'max_confidence': max(confidences) if confidences else 0.0,
        'min_confidence': min(confidences) if confidences else 0.0
    }
