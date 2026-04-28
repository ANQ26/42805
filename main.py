import argparse
import sys
import os
from detector import ClothingDetector
from config import Config
from utils import ensure_directories, save_detection_log, print_detection_summary, list_saved_results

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
    parser.add_argument('--camera-index', type=int, default=Config.CAMERA_INDEX, help='摄像头设备索引')
    
    parser.add_argument('--model', type=str, default=Config.YOLO_MODEL, help='YOLO模型路径')
    parser.add_argument('--conf', type=float, default=Config.CONF_THRESHOLD, help='置信度阈值 (0.0-1.0)')
    parser.add_argument('--iou', type=float, default=Config.IOU_THRESHOLD, help='IOU阈值 (0.0-1.0)')
    parser.add_argument('--imgsz', type=int, default=Config.IMGSZ, help='推理图像尺寸')
    
    parser.add_argument('--no-save', action='store_true', help='不保存检测结果')
    parser.add_argument('--no-show', action='store_true', help='不实时显示检测画面')
    
    parser.add_argument('--list-results', action='store_true', help='列出所有保存的检测结果')
    parser.add_argument('--gui', action='store_true', help='启动图形用户界面')
    
    return parser.parse_args()

def main():
    args = parse_args()
    
    ensure_directories()
    
    if args.list_results:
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
    
    if args.gui:
        try:
            from gui import ClothingDetectionGUI
            print("启动图形用户界面...")
            app = ClothingDetectionGUI()
            app.run()
        except ImportError as e:
            print(f"无法启动GUI: {e}")
            print("请确保已安装所需的依赖包")
        return
    
    if not any([args.image, args.video, args.camera]):
        print("错误: 请指定至少一个输入源 (--image, --video, 或 --camera)")
        print("使用 --help 查看详细帮助信息")
        sys.exit(1)
    
    try:
        detector = ClothingDetector(model_path=args.model)
    except Exception as e:
        print(f"初始化检测器失败: {e}")
        sys.exit(1)
    
    save_output = not args.no_save
    show_live = not args.no_show
    
    if args.image:
        if not os.path.exists(args.image):
            print(f"错误: 图片文件不存在: {args.image}")
            sys.exit(1)
        
        print(f"\n开始检测图片: {args.image}")
        print(f"参数: 置信度={args.conf}, IOU={args.iou}, 图像尺寸={args.imgsz}")
        
        try:
            result = detector.detect_image(
                args.image,
                conf_threshold=args.conf,
                iou_threshold=args.iou,
                save_output=save_output
            )
            
            print_detection_summary(result['detections'])
            
            if save_output:
                log_path = save_detection_log(result['detections'], 'image', args.image)
                print(f"检测日志已保存至: {log_path}")
            
        except Exception as e:
            print(f"图片检测失败: {e}")
            sys.exit(1)
    
    if args.video:
        if not os.path.exists(args.video):
            print(f"错误: 视频文件不存在: {args.video}")
            sys.exit(1)
        
        print(f"\n开始检测视频: {args.video}")
        print(f"参数: 置信度={args.conf}, IOU={args.iou}, 图像尺寸={args.imgsz}")
        if show_live:
            print("实时显示已启用，按 'q' 键退出")
        
        try:
            result = detector.detect_video(
                args.video,
                conf_threshold=args.conf,
                iou_threshold=args.iou,
                save_output=save_output,
                show_live=show_live
            )
            
            print(f"\n视频检测完成!")
            print(f"总共处理: {result['total_frames']} 帧")
            if save_output:
                print(f"输出视频已保存至: {result['output_path']}")
                
                all_flat_detections = []
                for frame_data in result['all_detections']:
                    all_flat_detections.extend(frame_data['detections'])
                
                log_path = save_detection_log(all_flat_detections, 'video', args.video)
                print(f"检测日志已保存至: {log_path}")
            
        except Exception as e:
            print(f"视频检测失败: {e}")
            sys.exit(1)
    
    if args.camera:
        print(f"\n启动摄像头检测...")
        print(f"摄像头索引: {args.camera_index}")
        print(f"参数: 置信度={args.conf}, IOU={args.iou}, 图像尺寸={args.imgsz}")
        print("按 'q' 键退出摄像头检测")
        
        try:
            result = detector.detect_camera(
                conf_threshold=args.conf,
                iou_threshold=args.iou,
                save_output=save_output,
                camera_index=args.camera_index
            )
            
            print(f"\n摄像头检测完成!")
            print(f"总共处理: {result['total_frames']} 帧")
            if save_output and result['output_path']:
                print(f"输出视频已保存至: {result['output_path']}")
                
                all_flat_detections = []
                for frame_data in result['all_detections']:
                    all_flat_detections.extend(frame_data['detections'])
                
                log_path = save_detection_log(all_flat_detections, 'camera', f'Camera {args.camera_index}')
                print(f"检测日志已保存至: {log_path}")
            
        except Exception as e:
            print(f"摄像头检测失败: {e}")
            sys.exit(1)
    
    print("\n所有任务完成!")

if __name__ == '__main__':
    main()
