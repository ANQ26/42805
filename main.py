import argparse
import sys
import os
import traceback
from typing import Optional

from detector import ClothingDetector
from config import Config
from utils import ensure_directories, save_detection_log, print_detection_summary, list_saved_results
from logger import get_logger
from exceptions import (
    ClothingDetectorError,
    ModelLoadError,
    InvalidInputError,
    InvalidParameterError,
    ResourceAcquisitionError
)
from validators import ParameterValidator, validate_all_parameters

logger = get_logger()

def parse_args():
    parser = argparse.ArgumentParser(
        description='基于YOLOv8的服装类型识别系统',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
使用示例:
  # 图片检测
  python main.py --image test.jpg
  
  # 视频检测
  python main.py --video test.mp4
  
  # 实时摄像头检测
  python main.py --camera
  
  # 自定义参数
  python main.py --image test.jpg --conf 0.5 --iou 0.6
  
  # 查看保存的结果
  python main.py --list-results
        '''
    )
    
    parser.add_argument('--image', type=str, help='输入图片路径')
    parser.add_argument('--video', type=str, help='输入视频路径')
    parser.add_argument('--camera', action='store_true', help='启用实时摄像头检测')
    parser.add_argument('--camera-index', type=int, default=Config.CAMERA_INDEX, help='摄像头设备索引 (默认: 0)')
    
    parser.add_argument('--model', type=str, default=Config.YOLO_MODEL, help='YOLO模型路径 (默认: yolov8n.pt)')
    parser.add_argument('--conf', type=float, default=Config.CONF_THRESHOLD, help=f'置信度阈值 ({ParameterValidator.MIN_CONF_THRESHOLD}-{ParameterValidator.MAX_CONF_THRESHOLD}, 默认: {Config.CONF_THRESHOLD})')
    parser.add_argument('--iou', type=float, default=Config.IOU_THRESHOLD, help=f'IOU阈值 ({ParameterValidator.MIN_IOU_THRESHOLD}-{ParameterValidator.MAX_IOU_THRESHOLD}, 默认: {Config.IOU_THRESHOLD})')
    parser.add_argument('--imgsz', type=int, default=Config.IMGSZ, help=f'推理图像尺寸 (可选: {ParameterValidator.VALID_IMGSZ_VALUES}, 默认: {Config.IMGSZ})')
    
    parser.add_argument('--no-save', action='store_true', help='不保存检测结果')
    parser.add_argument('--no-show', action='store_true', help='不实时显示检测画面')
    
    parser.add_argument('--list-results', action='store_true', help='列出所有保存的检测结果')
    parser.add_argument('--gui', action='store_true', help='启动图形用户界面')
    parser.add_argument('--verbose', action='store_true', help='显示详细日志')
    
    return parser.parse_args()

def validate_arguments(args) -> dict:
    logger.info("验证命令行参数")
    
    try:
        validated = {}
        
        if args.image:
            validated['image_path'] = ParameterValidator.validate_image_path(args.image)
        
        if args.video:
            validated['video_path'] = ParameterValidator.validate_video_path(args.video)
        
        if args.camera:
            validated['camera_index'] = ParameterValidator.validate_camera_index(args.camera_index)
        
        validated['model_path'] = ParameterValidator.validate_model_path(args.model)
        
        param_validations = validate_all_parameters(
            conf_threshold=args.conf,
            iou_threshold=args.iou,
            imgsz=args.imgsz
        )
        validated.update(param_validations)
        
        logger.info("参数验证通过", validated)
        return validated
        
    except InvalidParameterError as e:
        logger.error(f"参数验证失败: {e}")
        print(f"错误: {e}")
        sys.exit(2)
    except InvalidInputError as e:
        logger.error(f"输入验证失败: {e}")
        print(f"错误: {e}")
        sys.exit(3)

def handle_exception(e: Exception, exit_code: int = 1) -> None:
    logger.exception(f"程序发生错误: {e}")
    
    if isinstance(e, ClothingDetectorError):
        print(f"\n错误 [{e.error_code}]: {e.message}")
        if e.details:
            print(f"详细信息: {e.details}")
    else:
        print(f"\n错误: {e}")
        print("\n堆栈跟踪:")
        traceback.print_exc()
    
    sys.exit(exit_code)

def print_detection_result_dataclass(result) -> None:
    from dataclasses import asdict
    
    result_dict = asdict(result) if hasattr(result, '__dataclass_fields__') else result
    
    detections = result_dict.get('detections', [])
    
    if not detections:
        print("未检测到任何目标")
        return
    
    class_counts = {}
    for det in detections:
        cls_name = det.get('class_name', 'unknown') if isinstance(det, dict) else det.class_name
        if cls_name not in class_counts:
            class_counts[cls_name] = 0
        class_counts[cls_name] += 1
    
    print("\n" + "="*60)
    print("检测结果摘要")
    print("="*60)
    print(f"总共检测到 {len(detections)} 个目标")
    
    if 'inference_time_ms' in result_dict:
        print(f"推理耗时: {result_dict['inference_time_ms']:.2f} ms")
    
    print("\n各类别统计:")
    for cls_name, count in class_counts.items():
        print(f"  - {cls_name}: {count} 个")
    
    print("\n详细信息:")
    for i, det in enumerate(detections[:10], 1):
        if isinstance(det, dict):
            cls_name = det.get('class_name', 'unknown')
            confidence = det.get('confidence', 0.0)
            bbox = det.get('bbox', [0, 0, 0, 0])
        else:
            cls_name = det.class_name
            confidence = det.confidence
            bbox = det.bbox
        
        print(f"\n目标 {i}:")
        print(f"  类别: {cls_name}")
        print(f"  置信度: {confidence:.2%}")
        print(f"  边界框: x1={bbox[0]}, y1={bbox[1]}, x2={bbox[2]}, y2={bbox[3]}")
    
    if len(detections) > 10:
        print(f"\n... 还有 {len(detections) - 10} 个目标")
    
    print("="*60 + "\n")

def main():
    args = parse_args()
    
    if args.verbose:
        import logging
        logger.logger.setLevel(logging.DEBUG)
    
    try:
        ensure_directories()
    except Exception as e:
        logger.warning(f"无法确保目录存在: {e}")
    
    if args.list_results:
        try:
            results = list_saved_results()
            if not results:
                print("暂无保存的检测结果")
                return
            
            print("\n" + "="*80)
            print("保存的检测结果列表")
            print("="*80)
            print(f"{'类型':<8} {'文件名':<40} {'大小':<10} {'修改时间':<20}")
            print("-"*80)
            
            for result in results:
                size_str = f"{result['size']/1024:.1f}KB" if result['size'] < 1024*1024 else f"{result['size']/1024/1024:.1f}MB"
                print(f"{result['type']:<8} {result['filename']:<40} {size_str:<10} {result['modified']:<20}")
            
            print("="*80 + "\n")
            return
        except Exception as e:
            handle_exception(e)
    
    if args.gui:
        try:
            from gui import ClothingDetectionGUI
            logger.info("启动图形用户界面")
            print("启动图形用户界面...")
            app = ClothingDetectionGUI()
            app.run()
        except ImportError as e:
            logger.error(f"无法导入GUI模块: {e}")
            print(f"无法启动GUI: {e}")
            print("请确保已安装所需的依赖包")
            sys.exit(4)
        except Exception as e:
            handle_exception(e)
        return
    
    if not any([args.image, args.video, args.camera]):
        logger.warning("未指定输入源")
        print("错误: 请指定至少一个输入源 (--image, --video, 或 --camera)")
        print("使用 --help 查看详细帮助信息")
        sys.exit(1)
    
    try:
        validate_arguments(args)
    except SystemExit:
        raise
    except Exception as e:
        handle_exception(e, 2)
    
    detector: Optional[ClothingDetector] = None
    
    try:
        logger.info(f"初始化检测器，模型: {args.model}")
        detector = ClothingDetector(model_path=args.model, auto_load=True)
        print(f"模型加载成功: {args.model}")
    except ModelLoadError as e:
        handle_exception(e, 5)
    except Exception as e:
        handle_exception(e, 5)
    
    save_output = not args.no_save
    show_live = not args.no_show
    
    if args.image:
        print(f"\n开始检测图片: {args.image}")
        print(f"参数: 置信度={args.conf}, IOU={args.iou}, 图像尺寸={args.imgsz}")
        
        try:
            result = detector.detect_image(
                args.image,
                conf_threshold=args.conf,
                iou_threshold=args.iou,
                imgsz=args.imgsz,
                save_output=save_output,
                save_json=True
            )
            
            print_detection_result_dataclass(result)
            
            if save_output and result.output_path:
                print(f"标注图像已保存至: {result.output_path}")
            
        except InvalidInputError as e:
            handle_exception(e, 6)
        except Exception as e:
            handle_exception(e, 6)
    
    if args.video:
        print(f"\n开始检测视频: {args.video}")
        print(f"参数: 置信度={args.conf}, IOU={args.iou}, 图像尺寸={args.imgsz}")
        if show_live:
            print("实时显示已启用，按 'q' 键退出")
        
        try:
            result = detector.detect_video(
                args.video,
                conf_threshold=args.conf,
                iou_threshold=args.iou,
                imgsz=args.imgsz,
                save_output=save_output,
                show_live=show_live,
                save_json=True
            )
            
            print(f"\n视频检测完成!")
            print(f"总共处理: {result.total_frames} 帧")
            print(f"总推理耗时: {result.total_inference_time_ms:.2f} ms")
            
            if save_output and result.output_path:
                print(f"输出视频已保存至: {result.output_path}")
            
        except InvalidInputError as e:
            handle_exception(e, 7)
        except ResourceAcquisitionError as e:
            handle_exception(e, 7)
        except KeyboardInterrupt:
            logger.info("用户中断视频检测")
            print("\n检测被用户中断")
            if detector:
                detector.stop()
        except Exception as e:
            handle_exception(e, 7)
    
    if args.camera:
        print(f"\n启动摄像头检测...")
        print(f"摄像头索引: {args.camera_index}")
        print(f"参数: 置信度={args.conf}, IOU={args.iou}, 图像尺寸={args.imgsz}")
        print("按 'q' 键退出摄像头检测")
        
        try:
            result = detector.detect_camera(
                conf_threshold=args.conf,
                iou_threshold=args.iou,
                imgsz=args.imgsz,
                save_output=save_output,
                show_live=show_live,
                save_json=True,
                camera_index=args.camera_index
            )
            
            print(f"\n摄像头检测完成!")
            print(f"总共处理: {result.total_frames} 帧")
            print(f"总推理耗时: {result.total_inference_time_ms:.2f} ms")
            
            if save_output and result.output_path:
                print(f"输出视频已保存至: {result.output_path}")
            
        except InvalidParameterError as e:
            handle_exception(e, 8)
        except ResourceAcquisitionError as e:
            handle_exception(e, 8)
        except KeyboardInterrupt:
            logger.info("用户中断摄像头检测")
            print("\n检测被用户中断")
            if detector:
                detector.stop()
        except Exception as e:
            handle_exception(e, 8)
    
    logger.info("所有任务完成")
    print("\n所有任务完成!")

if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        logger.info("程序被用户中断")
        print("\n程序被用户中断")
        
        from resource_manager import cleanup_all_resources
        cleanup_all_resources()
        
        sys.exit(130)
    except SystemExit:
        raise
    except Exception as e:
        logger.critical(f"未捕获的异常: {e}")
        print(f"\n致命错误: {e}")
        traceback.print_exc()
        sys.exit(99)
