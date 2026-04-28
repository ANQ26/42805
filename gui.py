import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import cv2
from PIL import Image, ImageTk
import threading
import os
import sys
import traceback
from datetime import datetime
from typing import Optional, List, Dict, Any
from dataclasses import asdict

from detector import ClothingDetector
from config import Config
from utils import ensure_directories, list_saved_results
from logger import get_logger
from exceptions import (
    ClothingDetectorError,
    ModelLoadError,
    InvalidInputError,
    InvalidParameterError,
    DetectionInterruptedError
)
from validators import ParameterValidator, DirectoryValidator
from resource_manager import cleanup_all_resources

logger = get_logger()

class SafeThread(threading.Thread):
    def __init__(self, target=None, name=None, args=(), kwargs=None, daemon=True):
        super().__init__(target=target, name=name, args=args, kwargs=kwargs if kwargs else {}, daemon=daemon)
        self._exception: Optional[Exception] = None
    
    def run(self):
        try:
            if self._target:
                self._target(*self._args, **self._kwargs)
        except Exception as e:
            self._exception = e
            logger.exception(f"线程 {self.name} 发生异常")
    
    def get_exception(self) -> Optional[Exception]:
        return self._exception

class ImageDisplayManager:
    MAX_CACHE_SIZE = 5
    INTERPOLATION_METHODS = {
        'high_quality': Image.Resampling.LANCZOS,
        'fast': Image.Resampling.BILINEAR,
        'nearest': Image.Resampling.NEAREST
    }
    
    def __init__(self):
        self._image_cache: Dict[str, ImageTk.PhotoImage] = {}
        self._cache_order: List[str] = []
    
    def convert_cv_to_pil(self, cv_image: np.ndarray) -> Image.Image:
        if cv_image is None:
            raise ValueError("输入图像为空")
        
        if len(cv_image.shape) == 2:
            cv_image = cv2.cvtColor(cv_image, cv2.COLOR_GRAY2RGB)
        elif len(cv_image.shape) == 3:
            if cv_image.shape[2] == 3:
                cv_image = cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB)
            elif cv_image.shape[2] == 4:
                cv_image = cv2.cvtColor(cv_image, cv2.COLOR_BGRA2RGBA)
        
        return Image.fromarray(cv_image)
    
    def resize_image(self, pil_image: Image.Image, target_width: int, target_height: int,
                     keep_aspect_ratio: bool = True, quality: str = 'high_quality') -> Image.Image:
        if keep_aspect_ratio:
            img_ratio = pil_image.width / pil_image.height
            canvas_ratio = target_width / target_height
            
            if img_ratio > canvas_ratio:
                new_width = target_width
                new_height = int(target_width / img_ratio)
            else:
                new_height = target_height
                new_width = int(target_height * img_ratio)
        else:
            new_width = target_width
            new_height = target_height
        
        new_width = max(1, new_width)
        new_height = max(1, new_height)
        
        interpolation = self.INTERPOLATION_METHODS.get(quality, Image.Resampling.LANCZOS)
        return pil_image.resize((new_width, new_height), interpolation)
    
    def create_photo_image(self, pil_image: Image.Image, cache_key: Optional[str] = None) -> ImageTk.PhotoImage:
        photo = ImageTk.PhotoImage(pil_image)
        
        if cache_key:
            if cache_key in self._image_cache:
                self._cache_order.remove(cache_key)
            else:
                if len(self._image_cache) >= self.MAX_CACHE_SIZE:
                    oldest_key = self._cache_order.pop(0)
                    del self._image_cache[oldest_key]
            
            self._image_cache[cache_key] = photo
            self._cache_order.append(cache_key)
        
        return photo
    
    def display_on_canvas(self, canvas: tk.Canvas, cv_image: np.ndarray,
                          offset_x: int = 0, offset_y: int = 0,
                          keep_aspect_ratio: bool = True,
                          quality: str = 'high_quality') -> Dict[str, Any]:
        canvas_width = canvas.winfo_width()
        canvas_height = canvas.winfo_height()
        
        if canvas_width <= 1 or canvas_height <= 1:
            return {'success': False, 'reason': 'Canvas not yet mapped'}
        
        try:
            pil_image = self.convert_cv_to_pil(cv_image)
            resized_image = self.resize_image(
                pil_image,
                canvas_width,
                canvas_height,
                keep_aspect_ratio=keep_aspect_ratio,
                quality=quality
            )
            
            photo = self.create_photo_image(resized_image)
            
            canvas.delete("all")
            
            x = (canvas_width - resized_image.width) // 2 + offset_x
            y = (canvas_height - resized_image.height) // 2 + offset_y
            
            canvas.create_image(x, y, anchor=tk.NW, image=photo)
            canvas.image = photo
            
            return {
                'success': True,
                'original_size': (pil_image.width, pil_image.height),
                'display_size': (resized_image.width, resized_image.height),
                'position': (x, y)
            }
            
        except Exception as e:
            logger.error(f"显示图像失败: {e}")
            return {'success': False, 'reason': str(e)}
    
    def clear_cache(self):
        self._image_cache.clear()
        self._cache_order.clear()

class ClothingDetectionGUI:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("基于YOLOv8的服装类型识别系统")
        self.root.geometry("1400x900")
        self.root.minsize(1200, 800)
        
        self.detector: Optional[ClothingDetector] = None
        self.current_image = None
        self.current_annotated_image = None
        self.is_running = False
        self.video_thread: Optional[SafeThread] = None
        self._stop_flag = threading.Event()
        
        self.image_manager = ImageDisplayManager()
        
        self._setup_exception_handling()
        self._setup_ui()
        self._initialize_system()
    
    def _setup_exception_handling(self):
        def handle_exception(exc_type, exc_value, exc_traceback):
            if issubclass(exc_type, KeyboardInterrupt):
                sys.__excepthook__(exc_type, exc_value, exc_traceback)
                return
            
            logger.critical(f"未捕获的GUI异常", {
                'exception_type': str(exc_type),
                'exception_value': str(exc_value)
            })
            
            error_msg = f"发生意外错误:\n{exc_value}"
            try:
                messagebox.showerror("错误", error_msg)
            except:
                print(error_msg)
            
            traceback.print_exception(exc_type, exc_value, exc_traceback)
        
        sys.excepthook = handle_exception
        
        self.root.report_callback_exception = self._handle_tk_callback_exception
    
    def _handle_tk_callback_exception(self, exc, val, tb):
        logger.exception(f"Tkinter回调异常: {val}")
        messagebox.showerror("错误", f"操作失败:\n{val}")
    
    def _setup_ui(self):
        self.main_frame = ttk.Frame(self.root, padding="10")
        self.main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        self.main_frame.columnconfigure(1, weight=1)
        self.main_frame.rowconfigure(1, weight=1)
        
        self._create_menu()
        self._create_control_panel()
        self._create_display_panel()
        self._create_status_panel()
        self._create_results_panel()
        
        self._create_progress_bar()
    
    def _create_menu(self):
        menubar = tk.Menu(self.root)
        self.root.config(menu=menubar)
        
        file_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="文件", menu=file_menu)
        file_menu.add_command(label="打开图片...", command=self._select_image)
        file_menu.add_command(label="打开视频...", command=self._select_video)
        file_menu.add_separator()
        file_menu.add_command(label="启动摄像头", command=self._start_camera)
        file_menu.add_separator()
        file_menu.add_command(label="退出", command=self._on_closing)
        
        settings_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="设置", menu=settings_menu)
        settings_menu.add_command(label="加载模型...", command=self._select_model)
        settings_menu.add_command(label="打开输出目录", command=self._open_output_dir)
        settings_menu.add_command(label="打开日志目录", command=self._open_log_dir)
        
        help_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="帮助", menu=help_menu)
        help_menu.add_command(label="关于", command=self._show_about)
    
    def _create_control_panel(self):
        control_frame = ttk.LabelFrame(self.main_frame, text="控制面板", padding="10")
        control_frame.grid(row=0, column=0, rowspan=2, sticky=(tk.W, tk.E, tk.N, tk.S), padx=(0, 10))
        
        input_frame = ttk.LabelFrame(control_frame, text="输入源", padding="5")
        input_frame.pack(fill=tk.X, pady=5)
        
        btn_style = {'padding': 5}
        self.btn_image = ttk.Button(input_frame, text="选择图片", command=self._select_image, **btn_style)
        self.btn_image.pack(fill=tk.X, pady=2)
        self.btn_video = ttk.Button(input_frame, text="选择视频", command=self._select_video, **btn_style)
        self.btn_video.pack(fill=tk.X, pady=2)
        self.btn_camera = ttk.Button(input_frame, text="启动摄像头", command=self._start_camera, **btn_style)
        self.btn_camera.pack(fill=tk.X, pady=2)
        self.btn_stop = ttk.Button(input_frame, text="停止检测", command=self._stop_detection, state=tk.DISABLED, **btn_style)
        self.btn_stop.pack(fill=tk.X, pady=2)
        
        params_frame = ttk.LabelFrame(control_frame, text="模型参数", padding="5")
        params_frame.pack(fill=tk.X, pady=5)
        
        ttk.Label(params_frame, text="置信度阈值:").pack(anchor=tk.W)
        self.conf_var = tk.DoubleVar(value=Config.CONF_THRESHOLD)
        conf_frame = ttk.Frame(params_frame)
        conf_frame.pack(fill=tk.X, pady=2)
        
        self.conf_scale = ttk.Scale(
            conf_frame, 
            from_=ParameterValidator.MIN_CONF_THRESHOLD, 
            to=ParameterValidator.MAX_CONF_THRESHOLD, 
            variable=self.conf_var, 
            orient=tk.HORIZONTAL
        )
        self.conf_scale.pack(side=tk.LEFT, fill=tk.X, expand=True)
        
        self.conf_label = ttk.Label(conf_frame, text=f"{self.conf_var.get():.2f}", width=5)
        self.conf_label.pack(side=tk.RIGHT, padx=5)
        self.conf_scale.configure(command=self._update_conf_label)
        
        ttk.Label(params_frame, text="IOU阈值:").pack(anchor=tk.W, pady=(10, 0))
        iou_frame = ttk.Frame(params_frame)
        iou_frame.pack(fill=tk.X, pady=2)
        
        self.iou_var = tk.DoubleVar(value=Config.IOU_THRESHOLD)
        self.iou_scale = ttk.Scale(
            iou_frame, 
            from_=ParameterValidator.MIN_IOU_THRESHOLD, 
            to=ParameterValidator.MAX_IOU_THRESHOLD, 
            variable=self.iou_var, 
            orient=tk.HORIZONTAL
        )
        self.iou_scale.pack(side=tk.LEFT, fill=tk.X, expand=True)
        
        self.iou_label = ttk.Label(iou_frame, text=f"{self.iou_var.get():.2f}", width=5)
        self.iou_label.pack(side=tk.RIGHT, padx=5)
        self.iou_scale.configure(command=self._update_iou_label)
        
        ttk.Label(params_frame, text="图像尺寸:").pack(anchor=tk.W, pady=(10, 0))
        self.imgsz_var = tk.IntVar(value=Config.IMGSZ)
        imgsz_combo = ttk.Combobox(
            params_frame, 
            textvariable=self.imgsz_var, 
            values=ParameterValidator.VALID_IMGSZ_VALUES, 
            state="readonly"
        )
        imgsz_combo.pack(fill=tk.X, pady=2)
        
        model_frame = ttk.LabelFrame(control_frame, text="模型设置", padding="5")
        model_frame.pack(fill=tk.X, pady=5)
        
        ttk.Label(model_frame, text="当前模型:").pack(anchor=tk.W)
        self.model_var = tk.StringVar(value=Config.YOLO_MODEL)
        self.model_label = ttk.Label(model_frame, textvariable=self.model_var, font=('Consolas', 9))
        self.model_label.pack(anchor=tk.W, pady=2)
        
        model_btn_frame = ttk.Frame(model_frame)
        model_btn_frame.pack(fill=tk.X, pady=5)
        ttk.Button(model_btn_frame, text="浏览模型", command=self._select_model).pack(side=tk.LEFT, padx=(0, 5), fill=tk.X, expand=True)
        ttk.Button(model_btn_frame, text="重新加载", command=self._load_model).pack(side=tk.RIGHT, fill=tk.X, expand=True)
        
        output_frame = ttk.LabelFrame(control_frame, text="输出设置", padding="5")
        output_frame.pack(fill=tk.X, pady=5)
        
        self.save_output_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(output_frame, text="保存检测结果", variable=self.save_output_var).pack(anchor=tk.W)
        
        self.show_live_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(output_frame, text="实时显示画面", variable=self.show_live_var).pack(anchor=tk.W)
        
        self.save_json_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(output_frame, text="保存JSON日志", variable=self.save_json_var).pack(anchor=tk.W)
        
        ttk.Button(output_frame, text="打开输出目录", command=self._open_output_dir).pack(fill=tk.X, pady=5)
        ttk.Button(output_frame, text="打开日志目录", command=self._open_log_dir).pack(fill=tk.X, pady=2)
    
    def _create_display_panel(self):
        display_frame = ttk.LabelFrame(self.main_frame, text="检测画面 (自适应缩放)", padding="10")
        display_frame.grid(row=0, column=1, sticky=(tk.W, tk.E, tk.N, tk.S))
        display_frame.columnconfigure(0, weight=1)
        display_frame.rowconfigure(0, weight=1)
        
        self.canvas = tk.Canvas(display_frame, bg='#1a1a2e', highlightthickness=0)
        self.canvas.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        self.canvas.bind('<Configure>', self._on_canvas_resize)
        
        self._display_placeholder()
    
    def _create_status_panel(self):
        status_frame = ttk.LabelFrame(self.main_frame, text="状态信息", padding="10")
        status_frame.grid(row=1, column=1, sticky=(tk.W, tk.E), pady=(10, 0))
        status_frame.columnconfigure(0, weight=1)
        
        status_row1 = ttk.Frame(status_frame)
        status_row1.pack(fill=tk.X, pady=2)
        
        self.status_var = tk.StringVar(value="系统就绪")
        status_label = ttk.Label(status_row1, textvariable=self.status_var, font=('Arial', 10, 'bold'))
        status_label.pack(anchor=tk.W)
        
        self.model_status_var = tk.StringVar(value="模型: 未加载")
        model_status_label = ttk.Label(status_row1, textvariable=self.model_status_var)
        model_status_label.pack(anchor=tk.E)
        
        info_frame = ttk.LabelFrame(status_frame, text="检测统计", padding="5")
        info_frame.pack(fill=tk.X, pady=5)
        
        stats_grid = ttk.Frame(info_frame)
        stats_grid.pack(fill=tk.X)
        
        ttk.Label(stats_grid, text="总目标数:").grid(row=0, column=0, sticky=tk.W, padx=5)
        self.total_detections_var = tk.StringVar(value="0")
        ttk.Label(stats_grid, textvariable=self.total_detections_var, font=('Arial', 10, 'bold')).grid(row=0, column=1, sticky=tk.W, padx=5)
        
        ttk.Label(stats_grid, text="帧率:").grid(row=0, column=2, sticky=tk.W, padx=(20, 5))
        self.fps_var = tk.StringVar(value="-")
        ttk.Label(stats_grid, textvariable=self.fps_var, font=('Arial', 10, 'bold')).grid(row=0, column=3, sticky=tk.W, padx=5)
        
        ttk.Label(stats_grid, text="推理耗时:").grid(row=0, column=4, sticky=tk.W, padx=(20, 5))
        self.inference_time_var = tk.StringVar(value="-")
        ttk.Label(stats_grid, textvariable=self.inference_time_var, font=('Arial', 10, 'bold')).grid(row=0, column=5, sticky=tk.W, padx=5)
        
        ttk.Label(info_frame, text="检测详情:").pack(anchor=tk.W, pady=(5, 0))
        self.detections_text = tk.Text(info_frame, height=4, font=('Consolas', 9), wrap=tk.WORD)
        self.detections_text.pack(fill=tk.X, pady=2)
        self.detections_text.insert(tk.END, "等待检测...")
    
    def _create_progress_bar(self):
        progress_frame = ttk.Frame(self.main_frame)
        progress_frame.grid(row=3, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(10, 0))
        
        self.progress_var = tk.DoubleVar(value=0)
        self.progress_bar = ttk.Progressbar(progress_frame, variable=self.progress_var, mode='determinate', length=400)
        self.progress_bar.pack(side=tk.LEFT, fill=tk.X, expand=True)
        
        self.progress_label = ttk.Label(progress_frame, text="就绪")
        self.progress_label.pack(side=tk.RIGHT, padx=10)
    
    def _create_results_panel(self):
        results_frame = ttk.LabelFrame(self.main_frame, text="保存的结果", padding="10")
        results_frame.grid(row=2, column=0, columnspan=2, sticky=(tk.W, tk.E, tk.N, tk.S), pady=(10, 0))
        results_frame.columnconfigure(0, weight=1)
        results_frame.rowconfigure(1, weight=1)
        
        toolbar = ttk.Frame(results_frame)
        toolbar.pack(fill=tk.X, pady=5)
        
        ttk.Button(toolbar, text="刷新列表", command=self._refresh_results_list).pack(side=tk.LEFT, padx=2)
        ttk.Button(toolbar, text="打开选中文件", command=self._open_selected_result).pack(side=tk.LEFT, padx=2)
        ttk.Button(toolbar, text="删除选中文件", command=self._delete_selected_result).pack(side=tk.LEFT, padx=2)
        
        columns = ('type', 'filename', 'size', 'modified')
        self.results_tree = ttk.Treeview(results_frame, columns=columns, show='headings', height=5)
        
        self.results_tree.heading('type', text='类型')
        self.results_tree.heading('filename', text='文件名')
        self.results_tree.heading('size', text='大小')
        self.results_tree.heading('modified', text='修改时间')
        
        self.results_tree.column('type', width=80)
        self.results_tree.column('filename', width=500)
        self.results_tree.column('size', width=100)
        self.results_tree.column('modified', width=150)
        
        tree_frame = ttk.Frame(results_frame)
        tree_frame.pack(fill=tk.BOTH, expand=True)
        
        scrollbar_y = ttk.Scrollbar(tree_frame, orient=tk.VERTICAL, command=self.results_tree.yview)
        scrollbar_x = ttk.Scrollbar(tree_frame, orient=tk.HORIZONTAL, command=self.results_tree.xview)
        self.results_tree.configure(yscrollcommand=scrollbar_y.set, xscrollcommand=scrollbar_x.set)
        
        self.results_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar_y.pack(side=tk.RIGHT, fill=tk.Y)
        
        self._refresh_results_list()
    
    def _display_placeholder(self):
        placeholder_text = "选择图片、视频或启动摄像头开始检测"
        self.canvas.delete("all")
        
        canvas_width = self.canvas.winfo_width()
        canvas_height = self.canvas.winfo_height()
        
        if canvas_width > 1 and canvas_height > 1:
            self.canvas.create_text(
                canvas_width // 2,
                canvas_height // 2,
                text=placeholder_text,
                fill='#666',
                font=('Arial', 14)
            )
    
    def _on_canvas_resize(self, event):
        if self.current_annotated_image is not None:
            self._display_image(self.current_annotated_image)
        else:
            self._display_placeholder()
    
    def _display_image(self, cv_image):
        self.current_annotated_image = cv_image
        
        result = self.image_manager.display_on_canvas(
            self.canvas,
            cv_image,
            keep_aspect_ratio=True,
            quality='high_quality'
        )
        
        if result.get('success'):
            logger.debug(f"图像显示成功: {result.get('display_size')}")
    
    def _update_conf_label(self, value):
        self.conf_label.configure(text=f"{float(value):.2f}")
    
    def _update_iou_label(self, value):
        self.iou_label.configure(text=f"{float(value):.2f}")
    
    def _initialize_system(self):
        try:
            ensure_directories()
            DirectoryValidator.validate_output_directory(Config.OUTPUT_DIR)
            DirectoryValidator.ensure_directory(Config.LOG_DIR)
            self._load_model()
        except Exception as e:
            logger.warning(f"系统初始化警告: {e}")
            self.status_var.set(f"初始化警告: {str(e)[:50]}")
    
    def _load_model(self):
        try:
            model_path = self.model_var.get()
            self.status_var.set(f"正在加载模型: {model_path}...")
            self.model_status_var.set(f"模型: 加载中...")
            self.root.update()
            
            logger.info(f"GUI加载模型: {model_path}")
            
            if self.detector is not None:
                del self.detector
                import gc
                gc.collect()
            
            self.detector = ClothingDetector(model_path=model_path, auto_load=True)
            
            self.status_var.set("模型加载成功，系统就绪")
            self.model_status_var.set(f"模型: {os.path.basename(model_path)}")
            logger.info("模型加载成功")
            
        except ModelLoadError as e:
            self.status_var.set(f"模型加载失败")
            self.model_status_var.set(f"模型: 加载失败")
            logger.error(f"模型加载失败: {e}")
            messagebox.showerror("模型加载失败", f"无法加载模型:\n{e.message}\n\n详细信息: {e.details}")
        except Exception as e:
            self.status_var.set(f"模型加载失败: {str(e)[:50]}")
            self.model_status_var.set(f"模型: 加载失败")
            logger.exception(f"模型加载意外错误")
            messagebox.showerror("错误", f"模型加载失败:\n{str(e)}")
    
    def _select_model(self):
        file_path = filedialog.askopenfilename(
            title="选择模型文件",
            filetypes=[
                ("PyTorch模型", "*.pt *.pth"),
                ("ONNX模型", "*.onnx"),
                ("TensorRT模型", "*.engine"),
                ("所有文件", "*.*")
            ]
        )
        if file_path:
            try:
                ParameterValidator.validate_model_path(file_path)
                self.model_var.set(file_path)
                logger.info(f"已选择模型: {file_path}")
            except InvalidParameterError as e:
                messagebox.showerror("无效模型", str(e))
    
    def _select_image(self):
        if self.is_running:
            messagebox.showwarning("提示", "请先停止当前检测")
            return
        
        file_path = filedialog.askopenfilename(
            title="选择图片",
            filetypes=[
                ("图片文件", "*.jpg *.jpeg *.png *.bmp *.tiff *.tif *.webp"),
                ("JPEG图片", "*.jpg *.jpeg"),
                ("PNG图片", "*.png"),
                ("所有文件", "*.*")
            ]
        )
        if file_path:
            self._detect_image(file_path)
    
    def _select_video(self):
        if self.is_running:
            messagebox.showwarning("提示", "请先停止当前检测")
            return
        
        file_path = filedialog.askopenfilename(
            title="选择视频",
            filetypes=[
                ("视频文件", "*.mp4 *.avi *.mov *.mkv *.wmv *.flv *.webm *.mpeg *.mpg"),
                ("MP4视频", "*.mp4"),
                ("AVI视频", "*.avi"),
                ("所有文件", "*.*")
            ]
        )
        if file_path:
            self._detect_video(file_path)
    
    def _detect_image(self, image_path):
        if self.detector is None:
            messagebox.showerror("错误", "请先加载模型")
            return
        
        try:
            self.status_var.set(f"正在验证图片: {os.path.basename(image_path)}...")
            self.root.update()
            
            ParameterValidator.validate_image_path(image_path)
            
            self.status_var.set(f"正在检测图片: {os.path.basename(image_path)}...")
            self.progress_var.set(50)
            self.progress_label.configure(text="检测中...")
            self.root.update()
            
            result = self.detector.detect_image(
                image_path,
                conf_threshold=self.conf_var.get(),
                iou_threshold=self.iou_var.get(),
                imgsz=self.imgsz_var.get(),
                save_output=self.save_output_var.get(),
                save_json=self.save_json_var.get()
            )
            
            self._display_image(result.annotated_image)
            self._update_detections_info_gui(result.detections)
            
            self.total_detections_var.set(str(len(result.detections)))
            self.inference_time_var.set(f"{result.inference_time_ms:.1f} ms")
            
            if self.save_output_var.get() and result.output_path:
                self.status_var.set(f"检测完成，结果已保存: {os.path.basename(result.output_path)}")
            else:
                self.status_var.set(f"图片检测完成，检测到 {len(result.detections)} 个目标")
            
            self.progress_var.set(100)
            self.progress_label.configure(text="完成")
            self._refresh_results_list()
            
            logger.info(f"图片检测完成: {image_path}, 检测到 {len(result.detections)} 个目标")
            
        except InvalidInputError as e:
            self.status_var.set(f"输入无效: {e.message}")
            self.progress_var.set(0)
            self.progress_label.configure(text="错误")
            messagebox.showerror("输入错误", str(e))
        except Exception as e:
            self.status_var.set(f"检测失败: {str(e)[:50]}")
            self.progress_var.set(0)
            self.progress_label.configure(text="错误")
            logger.exception(f"图片检测失败")
            messagebox.showerror("错误", f"图片检测失败:\n{str(e)}")
    
    def _detect_video(self, video_path):
        if self.detector is None:
            messagebox.showerror("错误", "请先加载模型")
            return
        
        try:
            ParameterValidator.validate_video_path(video_path)
        except InvalidInputError as e:
            messagebox.showerror("输入错误", str(e))
            return
        
        self.is_running = True
        self._stop_flag.clear()
        self._set_buttons_state(detecting=True)
        
        self.status_var.set(f"正在检测视频: {os.path.basename(video_path)}...")
        self.progress_label.configure(text="检测中...")
        
        self.video_thread = SafeThread(
            target=self._video_detection_thread,
            args=(video_path,),
            name=f"VideoThread-{datetime.now().strftime('%H%M%S')}",
            daemon=True
        )
        self.video_thread.start()
    
    def _video_detection_thread(self, video_path):
        import time
        
        try:
            save_output = self.save_output_var.get()
            show_live = self.show_live_var.get()
            save_json = self.save_json_var.get()
            
            conf = self.conf_var.get()
            iou = self.iou_var.get()
            imgsz = self.imgsz_var.get()
            
            def stop_check():
                return self._stop_flag.is_set()
            
            result = self.detector.detect_video(
                video_path,
                conf_threshold=conf,
                iou_threshold=iou,
                imgsz=imgsz,
                save_output=save_output,
                show_live=False,
                save_json=save_json,
                stop_check_callback=stop_check
            )
            
            self.root.after(0, lambda: self._video_detection_complete(
                result.total_frames,
                result.output_path,
                result.all_detections
            ))
            
        except DetectionInterruptedError:
            self.root.after(0, lambda: self._detection_interrupted())
        except Exception as e:
            logger.exception(f"视频检测线程异常")
            self.root.after(0, lambda: self._detection_error(str(e)))
    
    def _video_detection_complete(self, frame_count, output_path, all_detections):
        self.is_running = False
        self._set_buttons_state(detecting=False)
        
        all_flat_detections = []
        for frame_data in all_detections:
            all_flat_detections.extend(frame_data.get('detections', []))
        
        self.total_detections_var.set(str(len(all_flat_detections)))
        self._update_detections_info_gui(all_flat_detections[:100])
        
        if output_path:
            self.status_var.set(f"视频检测完成，处理了 {frame_count} 帧，输出: {os.path.basename(output_path)}")
            messagebox.showinfo("完成", f"视频检测完成!\n\n处理帧数: {frame_count}\n检测目标: {len(all_flat_detections)}\n输出文件: {output_path}")
        else:
            self.status_var.set(f"视频检测完成，处理了 {frame_count} 帧，检测到 {len(all_flat_detections)} 个目标")
        
        self.progress_var.set(100)
        self.progress_label.configure(text="完成")
        self._refresh_results_list()
        
        logger.info(f"视频检测完成: {frame_count} 帧, {len(all_flat_detections)} 个目标")
    
    def _start_camera(self):
        if self.is_running:
            messagebox.showwarning("提示", "请先停止当前检测")
            return
        
        if self.detector is None:
            messagebox.showerror("错误", "请先加载模型")
            return
        
        self.is_running = True
        self._stop_flag.clear()
        self._set_buttons_state(detecting=True)
        
        self.status_var.set("正在启动摄像头...")
        self.progress_label.configure(text="检测中...")
        
        self.video_thread = SafeThread(
            target=self._camera_detection_thread,
            name=f"CameraThread-{datetime.now().strftime('%H%M%S')}",
            daemon=True
        )
        self.video_thread.start()
    
    def _camera_detection_thread(self):
        import time
        
        try:
            save_output = self.save_output_var.get()
            show_live = self.show_live_var.get()
            save_json = self.save_json_var.get()
            
            conf = self.conf_var.get()
            iou = self.iou_var.get()
            imgsz = self.imgsz_var.get()
            
            def stop_check():
                return self._stop_flag.is_set()
            
            result = self.detector.detect_camera(
                conf_threshold=conf,
                iou_threshold=iou,
                imgsz=imgsz,
                save_output=save_output,
                show_live=False,
                save_json=save_json,
                camera_index=Config.CAMERA_INDEX,
                stop_check_callback=stop_check
            )
            
            self.root.after(0, lambda: self._video_detection_complete(
                result.total_frames,
                result.output_path,
                result.all_detections
            ))
            
        except DetectionInterruptedError:
            self.root.after(0, lambda: self._detection_interrupted())
        except Exception as e:
            logger.exception(f"摄像头检测线程异常")
            self.root.after(0, lambda: self._detection_error(str(e)))
    
    def _detection_interrupted(self):
        self.is_running = False
        self._set_buttons_state(detecting=False)
        self.status_var.set("检测已被中断")
        self.progress_var.set(0)
        self.progress_label.configure(text="已中断")
        logger.info("检测被用户中断")
    
    def _detection_error(self, error_msg: str):
        self.is_running = False
        self._set_buttons_state(detecting=False)
        self.status_var.set(f"检测失败: {error_msg[:50]}")
        self.progress_var.set(0)
        self.progress_label.configure(text="错误")
        messagebox.showerror("错误", f"检测失败:\n{error_msg}")
    
    def _stop_detection(self):
        if not self.is_running:
            return
        
        logger.info("请求停止检测")
        self._stop_flag.set()
        
        if self.detector:
            self.detector.stop()
        
        self.status_var.set("正在停止检测...")
        self.progress_label.configure(text="停止中...")
        
        self.root.after(500, self._check_stopped)
    
    def _check_stopped(self):
        if self.video_thread and self.video_thread.is_alive():
            self.root.after(500, self._check_stopped)
        else:
            self.is_running = False
            self._set_buttons_state(detecting=False)
            self.status_var.set("检测已停止")
            self.progress_var.set(0)
            self.progress_label.configure(text="已停止")
            self._refresh_results_list()
    
    def _set_buttons_state(self, detecting: bool):
        state = tk.DISABLED if detecting else tk.NORMAL
        stop_state = tk.NORMAL if detecting else tk.DISABLED
        
        self.btn_image.configure(state=state)
        self.btn_video.configure(state=state)
        self.btn_camera.configure(state=state)
        self.btn_stop.configure(state=stop_state)
        
        self.conf_scale.configure(state=state)
        self.iou_scale.configure(state=state)
    
    def _update_detections_info_gui(self, detections):
        self.detections_text.delete(1.0, tk.END)
        
        if not detections:
            self.detections_text.insert(tk.END, "未检测到任何目标\n")
            return
        
        class_counts = {}
        for det in detections:
            if isinstance(det, dict):
                cls_name = det.get('class_name', 'unknown')
            else:
                cls_name = det.class_name
            
            if cls_name not in class_counts:
                class_counts[cls_name] = 0
            class_counts[cls_name] += 1
        
        info = f"总共检测到 {len(detections)} 个目标\n"
        info += f"类别统计: {', '.join([f'{k}={v}' for k, v in class_counts.items()])}\n"
        info += "-" * 60 + "\n"
        
        for i, det in enumerate(detections[:10], 1):
            if isinstance(det, dict):
                cls_name = det.get('class_name', 'unknown')
                confidence = det.get('confidence', 0.0)
            else:
                cls_name = det.class_name
                confidence = det.confidence
            
            info += f"{i:2d}. {cls_name:<15} ({confidence:.2%})\n"
        
        if len(detections) > 10:
            info += f"... 还有 {len(detections) - 10} 个目标\n"
        
        self.detections_text.insert(tk.END, info)
    
    def _refresh_results_list(self):
        for item in self.results_tree.get_children():
            self.results_tree.delete(item)
        
        try:
            results = list_saved_results()
            
            for result in results:
                size_str = f"{result['size']/1024:.1f}KB" if result['size'] < 1024*1024 else f"{result['size']/1024/1024:.1f}MB"
                self.results_tree.insert('', tk.END, values=(
                    result['type'],
                    result['filename'],
                    size_str,
                    result['modified']
                ), iid=result['path'])
                
        except Exception as e:
            logger.error(f"刷新结果列表失败: {e}")
    
    def _open_selected_result(self):
        selected = self.results_tree.selection()
        if not selected:
            messagebox.showwarning("提示", "请先选择一个文件")
            return
        
        file_path = selected[0]
        if os.path.exists(file_path):
            try:
                os.startfile(file_path)
                logger.info(f"打开文件: {file_path}")
            except Exception as e:
                messagebox.showerror("错误", f"无法打开文件:\n{e}")
        else:
            messagebox.showerror("错误", f"文件不存在: {file_path}")
    
    def _delete_selected_result(self):
        selected = self.results_tree.selection()
        if not selected:
            messagebox.showwarning("提示", "请先选择一个文件")
            return
        
        file_path = selected[0]
        filename = os.path.basename(file_path)
        
        if messagebox.askyesno("确认删除", f"确定要删除文件:\n{filename}\n\n此操作不可撤销!"):
            try:
                os.remove(file_path)
                self._refresh_results_list()
                logger.info(f"删除文件: {file_path}")
                self.status_var.set(f"已删除: {filename}")
            except Exception as e:
                messagebox.showerror("错误", f"删除失败:\n{e}")
    
    def _open_output_dir(self):
        try:
            DirectoryValidator.ensure_directory(Config.OUTPUT_DIR)
            os.startfile(Config.OUTPUT_DIR)
            logger.info(f"打开输出目录: {Config.OUTPUT_DIR}")
        except Exception as e:
            messagebox.showerror("错误", f"无法打开目录:\n{e}")
    
    def _open_log_dir(self):
        try:
            DirectoryValidator.ensure_directory(Config.LOG_DIR)
            os.startfile(Config.LOG_DIR)
            logger.info(f"打开日志目录: {Config.LOG_DIR}")
        except Exception as e:
            messagebox.showerror("错误", f"无法打开目录:\n{e}")
    
    def _show_about(self):
        about_text = """基于YOLOv8的服装类型识别系统

版本: 2.0 (改进版)

功能特性:
• 图片、视频、摄像头多场景检测
• 智能目标定位与类别识别
• 可视化标注 (检测框、置信度)
• 模型参数可调节
• 结果自动保存与查看

改进特性:
• 模型加载重试机制
• 参数合法性校验
• 安全资源管理
• 结构化日志记录
• 自适应图像显示
"""
        messagebox.showinfo("关于", about_text)
    
    def _on_closing(self):
        logger.info("GUI正在关闭")
        
        if self.is_running:
            self._stop_flag.set()
            if self.detector:
                self.detector.stop()
        
        cleanup_all_resources()
        
        self.image_manager.clear_cache()
        
        self.root.destroy()
        logger.info("GUI已关闭")
    
    def run(self):
        self.root.protocol("WM_DELETE_WINDOW", self._on_closing)
        logger.info("GUI启动")
        self.root.mainloop()

if __name__ == '__main__':
    try:
        app = ClothingDetectionGUI()
        app.run()
    except KeyboardInterrupt:
        logger.info("程序被用户中断")
        cleanup_all_resources()
    except Exception as e:
        logger.critical(f"GUI启动失败: {e}")
        traceback.print_exc()
        cleanup_all_resources()
