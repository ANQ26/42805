import os
import json
from datetime import datetime
from config import Config

def ensure_directories():
    os.makedirs(Config.OUTPUT_DIR, exist_ok=True)
    os.makedirs(Config.LOG_DIR, exist_ok=True)

def save_detection_log(detections, source_type, source_path):
    os.makedirs(Config.LOG_DIR, exist_ok=True)
    
    log_data = {
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'source_type': source_type,
        'source_path': source_path,
        'total_detections': len(detections),
        'detections': detections
    }
    
    filename = f'detection_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json'
    log_path = os.path.join(Config.LOG_DIR, filename)
    
    with open(log_path, 'w', encoding='utf-8') as f:
        json.dump(log_data, f, ensure_ascii=False, indent=2)
    
    return log_path

def load_detection_log(log_path):
    with open(log_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def list_saved_results():
    results = []
    
    if os.path.exists(Config.OUTPUT_DIR):
        for filename in os.listdir(Config.OUTPUT_DIR):
            filepath = os.path.join(Config.OUTPUT_DIR, filename)
            if os.path.isfile(filepath):
                results.append({
                    'type': 'output',
                    'filename': filename,
                    'path': filepath,
                    'size': os.path.getsize(filepath),
                    'modified': datetime.fromtimestamp(os.path.getmtime(filepath)).strftime('%Y-%m-%d %H:%M:%S')
                })
    
    if os.path.exists(Config.LOG_DIR):
        for filename in os.listdir(Config.LOG_DIR):
            filepath = os.path.join(Config.LOG_DIR, filename)
            if os.path.isfile(filepath):
                results.append({
                    'type': 'log',
                    'filename': filename,
                    'path': filepath,
                    'size': os.path.getsize(filepath),
                    'modified': datetime.fromtimestamp(os.path.getmtime(filepath)).strftime('%Y-%m-%d %H:%M:%S')
                })
    
    return sorted(results, key=lambda x: x['modified'], reverse=True)

def print_detection_summary(detections):
    if not detections:
        print("未检测到任何目标")
        return
    
    class_counts = {}
    for det in detections:
        cls_name = det['class_name']
        if cls_name not in class_counts:
            class_counts[cls_name] = 0
        class_counts[cls_name] += 1
    
    print("\n" + "="*50)
    print("检测结果摘要")
    print("="*50)
    print(f"总共检测到 {len(detections)} 个目标\n")
    
    print("各类别统计:")
    for cls_name, count in class_counts.items():
        print(f"  - {cls_name}: {count} 个")
    
    print("\n详细信息:")
    for i, det in enumerate(detections, 1):
        print(f"\n目标 {i}:")
        print(f"  类别: {det['class_name']}")
        print(f"  置信度: {det['confidence']:.2%}")
        print(f"  边界框: x1={det['bbox'][0]}, y1={det['bbox'][1]}, x2={det['bbox'][2]}, y2={det['bbox'][3]}")
    
    print("="*50 + "\n")
