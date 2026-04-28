import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import cv2
from PIL import Image, ImageTk
import threading
import os
from datetime import datetime
from detector import ClothingDetector
from config import Config
from utils import ensure_directories, save_detection_log, list_saved_results

class ClothingDetectionGUI:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("基于YOLOv8的服装类型识别系统")
        self.root.geometry("1200x800")
        self.root.minsize(1000, 700)
        
        self.detector = None
        self.current_image = None
        self.current_annotated_image = None
        self.video_capture = None
        self.is_running = False
        self.video_thread = None
        
        ensure_directories()
        self._setup_ui()
        self._load_model()
    
    def _setup_ui(self):
        self.main_frame = ttk.Frame(self.root, padding="10")
        self.main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        self.main_frame.columnconfigure(1, weight=1)
        self.main_frame.rowconfigure(1, weight=1)
        
        self._create_control_panel()
        self._create_display_panel()
        self._create_status_panel()
        self._create_results_panel()
    
    def _create_control_panel(self):
        control_frame = ttk.LabelFrame(self.main_frame, text="控制面板", padding="10")
        control_frame.grid(row=0, column=0, rowspan=2, sticky=(tk.W, tk.E, tk.N, tk.S), padx=(0, 10))
        
        input_frame = ttk.LabelFrame(control_frame, text="输入源", padding="5")
        input_frame.pack(fill=tk.X, pady=5)
        
        ttk.Button(input_frame, text="选择图片", command=self._select_image).pack(fill=tk.X, pady=2)
        ttk.Button(input_frame, text="选择视频", command=self._select_video).pack(fill=tk.X, pady=2)
        ttk.Button(input_frame, text="启动摄像头", command=self._start_camera).pack(fill=tk.X, pady=2)
        ttk.Button(input_frame, text="停止", command=self._stop_detection).pack(fill=tk.X, pady=2)
        
        params_frame = ttk.LabelFrame(control_frame, text="模型参数", padding="5")
        params_frame.pack(fill=tk.X, pady=5)
        
        ttk.Label(params_frame, text="置信度阈值:").pack(anchor=tk.W)
        self.conf_var = tk.DoubleVar(value=Config.CONF_THRESHOLD)
        self.conf_scale = ttk.Scale(params_frame, from_=0.1, to=1.0, variable=self.conf_var, orient=tk.HORIZONTAL)
        self.conf_scale.pack(fill=tk.X, pady=2)
        self.conf_label = ttk.Label(params_frame, text=f"{self.conf_var.get():.2f}")
        self.conf_label.pack(anchor=tk.W)
        self.conf_scale.configure(command=self._update_conf_label)
        
        ttk.Label(params_frame, text="IOU阈值:").pack(anchor=tk.W, pady=(10, 0))
        self.iou_var = tk.DoubleVar(value=Config.IOU_THRESHOLD)
        self.iou_scale = ttk.Scale(params_frame, from_=0.1, to=1.0, variable=self.iou_var, orient=tk.HORIZONTAL)
        self.iou_scale.pack(fill=tk.X, pady=2)
        self.iou_label = ttk.Label(params_frame, text=f"{self.iou_var.get():.2f}")
        self.iou_label.pack(anchor=tk.W)
        self.iou_scale.configure(command=self._update_iou_label)
        
        ttk.Label(params_frame, text="图像尺寸:").pack(anchor=tk.W, pady=(10, 0))
        self.imgsz_var = tk.IntVar(value=Config.IMGSZ)
        imgsz_combo = ttk.Combobox(params_frame, textvariable=self.imgsz_var, values=[320, 416, 512, 640, 800], state="readonly")
        imgsz_combo.pack(fill=tk.X, pady=2)
        
        model_frame = ttk.LabelFrame(control_frame, text="模型设置", padding="5")
        model_frame.pack(fill=tk.X, pady=5)
        
        ttk.Label(model_frame, text="模型路径:").pack(anchor=tk.W)
        self.model_var = tk.StringVar(value=Config.YOLO_MODEL)
        model_frame_inner = ttk.Frame(model_frame)
        model_frame_inner.pack(fill=tk.X, pady=2)
        ttk.Entry(model_frame_inner, textvariable=self.model_var).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 5))
        ttk.Button(model_frame_inner, text="浏览", command=self._select_model).pack(side=tk.RIGHT)
        
        ttk.Button(model_frame, text="重新加载模型", command=self._load_model).pack(fill=tk.X, pady=5)
        
        output_frame = ttk.LabelFrame(control_frame, text="输出设置", padding="5")
        output_frame.pack(fill=tk.X, pady=5)
        
        self.save_output_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(output_frame, text="保存检测结果", variable=self.save_output_var).pack(anchor=tk.W)
        
        self.show_live_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(output_frame, text="实时显示", variable=self.show_live_var).pack(anchor=tk.W)
        
        ttk.Button(output_frame, text="打开输出目录", command=self._open_output_dir).pack(fill=tk.X, pady=5)
    
    def _create_display_panel(self):
        display_frame = ttk.LabelFrame(self.main_frame, text="检测画面", padding="10")
        display_frame.grid(row=0, column=1, sticky=(tk.W, tk.E, tk.N, tk.S))
        display_frame.columnconfigure(0, weight=1)
        display_frame.rowconfigure(0, weight=1)
        
        self.canvas = tk.Canvas(display_frame, bg='black', highlightthickness=0)
        self.canvas.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        self.canvas.bind('<Configure>', self._on_canvas_resize)
    
    def _create_status_panel(self):
        status_frame = ttk.LabelFrame(self.main_frame, text="状态信息", padding="10")
        status_frame.grid(row=1, column=1, sticky=(tk.W, tk.E), pady=(10, 0))
        status_frame.columnconfigure(0, weight=1)
        
        self.status_var = tk.StringVar(value="系统就绪")
        ttk.Label(status_frame, textvariable=self.status_var, font=('Arial', 10)).pack(anchor=tk.W)
        
        info_frame = ttk.Frame(status_frame)
        info_frame.pack(fill=tk.X, pady=5)
        
        ttk.Label(info_frame, text="检测到的目标:").pack(anchor=tk.W)
        self.detections_text = tk.Text(info_frame, height=4, width=50, font=('Consolas', 9))
        self.detections_text.pack(fill=tk.X, pady=2)
    
    def _create_results_panel(self):
        results_frame = ttk.LabelFrame(self.main_frame, text="保存的结果", padding="10")
        results_frame.grid(row=2, column=0, columnspan=2, sticky=(tk.W, tk.E, tk.N, tk.S), pady=(10, 0))
        results_frame.columnconfigure(0, weight=1)
        results_frame.rowconfigure(1, weight=1)
        
        toolbar = ttk.Frame(results_frame)
        toolbar.pack(fill=tk.X, pady=5)
        
        ttk.Button(toolbar, text="刷新列表", command=self._refresh_results_list).pack(side=tk.LEFT, padx=2)
        ttk.Button(toolbar, text="打开选中文件", command=self._open_selected_result).pack(side=tk.LEFT, padx=2)
        
        columns = ('type', 'filename', 'size', 'modified')
        self.results_tree = ttk.Treeview(results_frame, columns=columns, show='headings', height=5)
        
        self.results_tree.heading('type', text='类型')
        self.results_tree.heading('filename', text='文件名')
        self.results_tree.heading('size', text='大小')
        self.results_tree.heading('modified', text='修改时间')
        
        self.results_tree.column('type', width=80)
        self.results_tree.column('filename', width=400)
        self.results_tree.column('size', width=100)
        self.results_tree.column('modified', width=150)
        
        scrollbar = ttk.Scrollbar(results_frame, orient=tk.VERTICAL, command=self.results_tree.yview)
        self.results_tree.configure(yscrollcommand=scrollbar.set)
        
        self.results_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        self._refresh_results_list()
    
    def _update_conf_label(self, value):
        self.conf_label.configure(text=f"{float(value):.2f}")
    
    def _update_iou_label(self, value):
        self.iou_label.configure(text=f"{float(value):.2f}")
    
    def _load_model(self):
        try:
            self.status_var.set(f"正在加载模型: {self.model_var.get()}...")
            self.root.update()
            
            self.detector = ClothingDetector(model_path=self.model_var.get())
            self.status_var.set("模型加载成功，系统就绪")
        except Exception as e:
            self.status_var.set(f"模型加载失败: {str(e)}")
            messagebox.showerror("错误", f"模型加载失败:\n{str(e)}")
    
    def _select_image(self):
        file_path = filedialog.askopenfilename(
            title="选择图片",
            filetypes=[("图片文件", "*.jpg *.jpeg *.png *.bmp *.tiff"), ("所有文件", "*.*")]
        )
        if file_path:
            self._detect_image(file_path)
    
    def _select_video(self):
        file_path = filedialog.askopenfilename(
            title="选择视频",
            filetypes=[("视频文件", "*.mp4 *.avi *.mov *.mkv *.wmv"), ("所有文件", "*.*")]
        )
        if file_path:
            self._detect_video(file_path)
    
    def _select_model(self):
        file_path = filedialog.askopenfilename(
            title="选择模型文件",
            filetypes=[("PyTorch模型", "*.pt *.pth"), ("所有文件", "*.*")]
        )
        if file_path:
            self.model_var.set(file_path)
    
    def _on_canvas_resize(self, event):
        if self.current_annotated_image is not None:
            self._display_image(self.current_annotated_image)
    
    def _display_image(self, cv_image):
        self.current_annotated_image = cv_image
        
        canvas_width = self.canvas.winfo_width()
        canvas_height = self.canvas.winfo_height()
        
        if canvas_width <= 1 or canvas_height <= 1:
            return
        
        img_rgb = cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(img_rgb)
        
        img_ratio = img_pil.width / img_pil.height
        canvas_ratio = canvas_width / canvas_height
        
        if img_ratio > canvas_ratio:
            new_width = canvas_width
            new_height = int(canvas_width / img_ratio)
        else:
            new_height = canvas_height
            new_width = int(canvas_height * img_ratio)
        
        img_resized = img_pil.resize((new_width, new_height), Image.Resampling.LANCZOS)
        img_tk = ImageTk.PhotoImage(img_resized)
        
        self.canvas.delete("all")
        x = (canvas_width - new_width) // 2
        y = (canvas_height - new_height) // 2
        self.canvas.create_image(x, y, anchor=tk.NW, image=img_tk)
        self.canvas.image = img_tk
    
    def _detect_image(self, image_path):
        if self.detector is None:
            messagebox.showerror("错误", "请先加载模型")
            return
        
        try:
            self.status_var.set(f"正在检测图片: {os.path.basename(image_path)}...")
            self.root.update()
            
            result = self.detector.detect_image(
                image_path,
                conf_threshold=self.conf_var.get(),
                iou_threshold=self.iou_var.get(),
                save_output=self.save_output_var.get()
            )
            
            self._display_image(result['annotated_image'])
            self._update_detections_info(result['detections'])
            
            if self.save_output_var.get():
                save_detection_log(result['detections'], 'image', image_path)
            
            self.status_var.set(f"图片检测完成，检测到 {len(result['detections'])} 个目标")
            self._refresh_results_list()
            
        except Exception as e:
            self.status_var.set(f"检测失败: {str(e)}")
            messagebox.showerror("错误", f"图片检测失败:\n{str(e)}")
    
    def _detect_video(self, video_path):
        if self.detector is None:
            messagebox.showerror("错误", "请先加载模型")
            return
        
        self.is_running = True
        self.status_var.set(f"正在检测视频: {os.path.basename(video_path)}...")
        
        self.video_thread = threading.Thread(
            target=self._video_detection_thread,
            args=(video_path,),
            daemon=True
        )
        self.video_thread.start()
    
    def _video_detection_thread(self, video_path):
        try:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                self.root.after(0, lambda: messagebox.showerror("错误", f"无法打开视频: {video_path}"))
                return
            
            fps = int(cap.get(cv2.CAP_PROP_FPS))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            
            out = None
            output_path = None
            if self.save_output_var.get():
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
            
            while self.is_running:
                ret, frame = cap.read()
                if not ret:
                    break
                
                results = self.detector.detect(
                    frame,
                    conf_threshold=self.conf_var.get(),
                    iou_threshold=self.iou_var.get()
                )
                annotated_frame = self.detector.draw_detections(frame, results)
                detection_info = self.detector.get_detection_info(results)
                
                all_detections.append({
                    'frame': frame_count,
                    'detections': detection_info
                })
                
                if out:
                    out.write(annotated_frame)
                
                if self.show_live_var.get():
                    self.root.after(0, lambda img=annotated_frame.copy(): self._display_image(img))
                    self.root.after(0, lambda dets=detection_info: self._update_detections_info(dets))
                
                frame_count += 1
            
            cap.release()
            if out:
                out.release()
            
            all_flat_detections = []
            for frame_data in all_detections:
                all_flat_detections.extend(frame_data['detections'])
            
            if self.save_output_var.get() and output_path:
                save_detection_log(all_flat_detections, 'video', video_path)
            
            self.root.after(0, lambda: self._video_detection_complete(frame_count, output_path, all_flat_detections))
            
        except Exception as e:
            self.root.after(0, lambda: self.status_var.set(f"视频检测失败: {str(e)}"))
            self.root.after(0, lambda: messagebox.showerror("错误", f"视频检测失败:\n{str(e)}"))
    
    def _video_detection_complete(self, frame_count, output_path, detections):
        self.is_running = False
        self.status_var.set(f"视频检测完成，处理了 {frame_count} 帧，检测到 {len(detections)} 个目标")
        self._refresh_results_list()
        
        if output_path:
            messagebox.showinfo("完成", f"视频检测完成!\n输出文件: {output_path}")
    
    def _start_camera(self):
        if self.detector is None:
            messagebox.showerror("错误", "请先加载模型")
            return
        
        self.is_running = True
        self.status_var.set("正在启动摄像头...")
        
        self.video_thread = threading.Thread(
            target=self._camera_detection_thread,
            daemon=True
        )
        self.video_thread.start()
    
    def _camera_detection_thread(self):
        try:
            cap = cv2.VideoCapture(Config.CAMERA_INDEX)
            if not cap.isOpened():
                self.root.after(0, lambda: messagebox.showerror("错误", "无法打开摄像头"))
                return
            
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, Config.CAMERA_WIDTH)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, Config.CAMERA_HEIGHT)
            
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            
            out = None
            output_path = None
            if self.save_output_var.get():
                os.makedirs(Config.OUTPUT_DIR, exist_ok=True)
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                output_filename = f'camera_{timestamp}.mp4'
                output_path = os.path.join(Config.OUTPUT_DIR, output_filename)
                
                fourcc = cv2.VideoWriter_fourcc(*Config.VIDEO_CODEC)
                out = cv2.VideoWriter(output_path, fourcc, Config.VIDEO_FPS, (width, height))
            
            frame_count = 0
            all_detections = []
            
            self.root.after(0, lambda: self.status_var.set("摄像头已启动，按停止按钮结束检测"))
            
            while self.is_running:
                ret, frame = cap.read()
                if not ret:
                    break
                
                results = self.detector.detect(
                    frame,
                    conf_threshold=self.conf_var.get(),
                    iou_threshold=self.iou_var.get()
                )
                annotated_frame = self.detector.draw_detections(frame, results)
                detection_info = self.detector.get_detection_info(results)
                
                all_detections.append({
                    'frame': frame_count,
                    'detections': detection_info
                })
                
                if out:
                    out.write(annotated_frame)
                
                self.root.after(0, lambda img=annotated_frame.copy(): self._display_image(img))
                self.root.after(0, lambda dets=detection_info: self._update_detections_info(dets))
                
                frame_count += 1
            
            cap.release()
            if out:
                out.release()
            
            all_flat_detections = []
            for frame_data in all_detections:
                all_flat_detections.extend(frame_data['detections'])
            
            if self.save_output_var.get() and output_path:
                save_detection_log(all_flat_detections, 'camera', f'Camera {Config.CAMERA_INDEX}')
            
            self.root.after(0, lambda: self._camera_detection_complete(frame_count, output_path, all_flat_detections))
            
        except Exception as e:
            self.root.after(0, lambda: self.status_var.set(f"摄像头检测失败: {str(e)}"))
            self.root.after(0, lambda: messagebox.showerror("错误", f"摄像头检测失败:\n{str(e)}"))
    
    def _camera_detection_complete(self, frame_count, output_path, detections):
        self.is_running = False
        self.status_var.set(f"摄像头检测完成，处理了 {frame_count} 帧，检测到 {len(detections)} 个目标")
        self._refresh_results_list()
        
        if output_path:
            messagebox.showinfo("完成", f"摄像头检测完成!\n输出文件: {output_path}")
    
    def _stop_detection(self):
        self.is_running = False
        self.status_var.set("检测已停止")
    
    def _update_detections_info(self, detections):
        self.detections_text.delete(1.0, tk.END)
        
        if not detections:
            self.detections_text.insert(tk.END, "未检测到任何目标\n")
            return
        
        class_counts = {}
        for det in detections:
            cls_name = det['class_name']
            if cls_name not in class_counts:
                class_counts[cls_name] = 0
            class_counts[cls_name] += 1
        
        info = f"总共检测到 {len(detections)} 个目标\n"
        info += f"类别统计: {', '.join([f'{k}={v}' for k, v in class_counts.items()])}\n"
        info += "-" * 50 + "\n"
        
        for i, det in enumerate(detections[:10], 1):
            info += f"{i}. {det['class_name']} ({det['confidence']:.2%})\n"
        
        if len(detections) > 10:
            info += f"... 还有 {len(detections) - 10} 个目标\n"
        
        self.detections_text.insert(tk.END, info)
    
    def _refresh_results_list(self):
        for item in self.results_tree.get_children():
            self.results_tree.delete(item)
        
        results = list_saved_results()
        
        for result in results:
            size_str = f"{result['size']/1024:.1f}KB" if result['size'] < 1024*1024 else f"{result['size']/1024/1024:.1f}MB"
            self.results_tree.insert('', tk.END, values=(
                result['type'],
                result['filename'],
                size_str,
                result['modified']
            ), iid=result['path'])
    
    def _open_selected_result(self):
        selected = self.results_tree.selection()
        if not selected:
            messagebox.showwarning("提示", "请先选择一个文件")
            return
        
        file_path = selected[0]
        if os.path.exists(file_path):
            os.startfile(file_path)
        else:
            messagebox.showerror("错误", f"文件不存在: {file_path}")
    
    def _open_output_dir(self):
        if os.path.exists(Config.OUTPUT_DIR):
            os.startfile(Config.OUTPUT_DIR)
        else:
            messagebox.showinfo("提示", "输出目录尚不存在，将在首次保存结果时创建")
    
    def run(self):
        self.root.mainloop()

if __name__ == '__main__':
    app = ClothingDetectionGUI()
    app.run()
