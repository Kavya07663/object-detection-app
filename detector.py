"""
Object Detection Desktop App
==============================
Uses YOLOv8 (ultralytics) + OpenCV + Tkinter
Supports: Image upload detection & Live Webcam detection

Requirements (install once):
    Windows:-
    pip install ultralytics opencv-python pillow

    linux:-
    pip3 install ultralytics opencv-python pillow

    'If pip3 not found, run this first:
        sudo apt update && sudo apt install python3-pip -y'

    Mac:-
    pip3 install ultralytics opencv-python pillow

    'If pip3 not found, run this first:
        brew install python'

Run:
    python detector.py
"""


import tkinter as tk
from tkinter import filedialog, messagebox
import cv2
import threading
import time
from PIL import Image, ImageTk
import os
from pathlib import Path

# Import YOLOv8
try:
    from ultralytics import YOLO
except ImportError:
    print("ERROR: ultralytics not installed")
    print("Run: pip install ultralytics opencv-python pillow")
    exit(1)


# ============================================================================
# CONFIG
# ============================================================================

class Config:
    # Colors
    DARK_BG = "#0f1419"
    LIGHT_BG = "#1c2128"
    CARD_BG = "#262d36"
    ACCENT_COLOR = "#3fb950"
    DANGER_COLOR = "#f85149"
    TEXT_PRIMARY = "#c9d1d9"
    TEXT_SECONDARY = "#8b949e"
    
    # App settings
    WINDOW_WIDTH = 1300
    WINDOW_HEIGHT = 800
    MIN_WIDTH = 1000
    MIN_HEIGHT = 700
    
    # Detection settings
    DEFAULT_CONFIDENCE = 0.45
    DEFAULT_MODEL = "yolov8n.pt"


# ============================================================================
# DETECTION ENGINE
# ============================================================================

class YOLODetector:
    """Handles all object detection operations"""
    
    def __init__(self):
        self.model = None
        self.is_loaded = False
        self.confidence = Config.DEFAULT_CONFIDENCE
        self.model_name = Config.DEFAULT_MODEL
        
    def load_model(self):
        """Load YOLO model from disk or download"""
        try:
            print(f"Loading {self.model_name}...")
            self.model = YOLO(self.model_name)
            self.is_loaded = True
            return True
        except Exception as e:
            print(f"Failed to load model: {e}")
            return False
    
    def detect_objects(self, frame):
        """
        Run detection on a frame
        Returns: annotated_frame, list_of_detections
        """
        if not self.is_loaded:
            return frame, []
        
        # Run inference
        results = self.model(frame, conf=self.confidence, verbose=False)[0]
        detections = []
        annotated = frame.copy()
        
        # Draw boxes and labels
        for detection in results.boxes:
            class_id = int(detection.cls[0])
            confidence = float(detection.conf[0])
            label = results.names[class_id]
            
            # Get box coordinates
            x1, y1, x2, y2 = map(int, detection.xyxy[0])
            
            # Pick color based on class
            color = self._get_box_color(class_id)
            
            # Draw bounding box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            
            # Draw label with background
            label_text = f"{label} {confidence:.0%}"
            text_size = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)[0]
            
            cv2.rectangle(
                annotated,
                (x1, y1 - text_size[1] - 8),
                (x1 + text_size[0] + 8, y1),
                color,
                -1
            )
            cv2.putText(
                annotated,
                label_text,
                (x1 + 4, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 0),
                1,
                cv2.LINE_AA
            )
            
            # Store detection info
            detections.append({
                "label": label,
                "confidence": confidence,
                "box": (x1, y1, x2, y2)
            })
        
        return annotated, detections
    
    @staticmethod
    def _get_box_color(class_id):
        """Generate consistent colors for each class"""
        colors = [
            (52, 211, 153),   # green
            (59, 130, 246),   # blue
            (139, 92, 246),   # purple
            (236, 72, 153),   # pink
            (251, 146, 60),   # orange
            (34, 197, 94),    # emerald
            (225, 29, 72),    # rose
            (7, 89, 133),     # sky
        ]
        return colors[class_id % len(colors)]


# ============================================================================
# MAIN APPLICATION
# ============================================================================

class ObjectDetectionApp(tk.Tk):
    """Main application window"""
    
    def __init__(self):
        super().__init__()
        
        # Window setup
        self.title("ObjectVision - Object Detection")
        self.geometry(f"{Config.WINDOW_WIDTH}x{Config.WINDOW_HEIGHT}")
        self.minsize(Config.MIN_WIDTH, Config.MIN_HEIGHT)
        self.configure(bg=Config.DARK_BG)
        
        # Initialize detector
        self.detector = YOLODetector()
        
        # State variables
        self.current_image = None
        self.result_image = None
        self.webcam_running = False
        self.webcam_cap = None
        self.last_fps_update = time.time()
        self.frame_count = 0
        
        # Build UI
        self._setup_ui()
        
        # Load model in background
        self._load_model_async()
        
        # Handle window close
        self.protocol("WM_DELETE_WINDOW", self._on_closing)
    
    # ========================================================================
    # UI SETUP
    # ========================================================================
    
    def _setup_ui(self):
        """Build the entire user interface"""
        
        # Header
        self._create_header()
        
        # Main content area
        main_container = tk.Frame(self, bg=Config.DARK_BG)
        main_container.pack(fill="both", expand=True, padx=10, pady=10)
        
        # Left sidebar
        self._create_sidebar(main_container)
        
        # Center canvas
        self._create_canvas_area(main_container)
        
        # Right panel
        self._create_results_panel(main_container)
    
    def _create_header(self):
        """Top header bar"""
        header = tk.Frame(self, bg=Config.LIGHT_BG, height=60)
        header.pack(side="top", fill="x")
        header.pack_propagate(False)
        
        # Title
        title = tk.Label(
            header,
            text="🎯 ObjectVision",
            font=("Segoe UI", 16, "bold"),
            fg=Config.ACCENT_COLOR,
            bg=Config.LIGHT_BG
        )
        title.pack(side="left", padx=15, pady=10)
        
        # Status label
        self.status_label = tk.Label(
            header,
            text="Loading model...",
            font=("Segoe UI", 10),
            fg=Config.TEXT_SECONDARY,
            bg=Config.LIGHT_BG
        )
        self.status_label.pack(side="right", padx=15, pady=10)
    
    def _create_sidebar(self, parent):
        """Left control sidebar"""
        sidebar = tk.Frame(parent, bg=Config.LIGHT_BG, width=250)
        sidebar.pack(side="left", fill="y", padx=(0, 10))
        sidebar.pack_propagate(False)
        
        # Image controls section
        self._add_section_title(sidebar, "📷 Image")
        self.btn_open = self._add_button(
            sidebar, "Open Image", self._open_image, Config.ACCENT_COLOR
        )
        self.btn_detect = self._add_button(
            sidebar, "Run Detection", self._run_detection, Config.ACCENT_COLOR
        )
        self.btn_save = self._add_button(
            sidebar, "Save Result", self._save_result, "#1f6feb"
        )
        
        self._add_separator(sidebar)
        
        # Webcam controls section
        self._add_section_title(sidebar, "🎥 Webcam")
        self.btn_webcam = self._add_button(
            sidebar, "► Start Webcam", self._toggle_webcam, Config.DANGER_COLOR
        )
        
        self._add_separator(sidebar)
        
        # Settings section
        self._add_section_title(sidebar, "⚙️ Settings")
        
        # Confidence threshold
        tk.Label(
            sidebar,
            text="Confidence Threshold",
            font=("Segoe UI", 9),
            fg=Config.TEXT_PRIMARY,
            bg=Config.LIGHT_BG
        ).pack(anchor="w", padx=12, pady=(8, 4))
        
        self.conf_var = tk.DoubleVar(value=Config.DEFAULT_CONFIDENCE)
        self.conf_label = tk.Label(
            sidebar,
            text=f"{int(Config.DEFAULT_CONFIDENCE * 100)}%",
            font=("Segoe UI", 10, "bold"),
            fg=Config.ACCENT_COLOR,
            bg=Config.LIGHT_BG
        )
        self.conf_label.pack(anchor="w", padx=12, pady=(0, 4))
        
        conf_scale = tk.Scale(
            sidebar,
            from_=0.1,
            to=0.95,
            resolution=0.05,
            orient="horizontal",
            variable=self.conf_var,
            bg=Config.CARD_BG,
            fg=Config.ACCENT_COLOR,
            troughcolor=Config.DARK_BG,
            highlightthickness=0,
            showvalue=False,
            command=self._update_confidence
        )
        conf_scale.pack(fill="x", padx=12, pady=(0, 12))
        
        # Model selector
        self._add_separator(sidebar)
        self._add_section_title(sidebar, "🤖 Model")
        
        self.model_var = tk.StringVar(value="yolov8n.pt")
        
        models = [
            ("Nano (Fast)", "yolov8n.pt"),
            ("Small (Balanced)", "yolov8s.pt"),
            ("Medium (Accurate)", "yolov8m.pt"),
        ]
        
        for label, value in models:
            tk.Radiobutton(
                sidebar,
                text=label,
                variable=self.model_var,
                value=value,
                font=("Segoe UI", 9),
                fg=Config.TEXT_SECONDARY,
                bg=Config.LIGHT_BG,
                selectcolor=Config.CARD_BG,
                activebackground=Config.LIGHT_BG,
                command=self._change_model
            ).pack(anchor="w", padx=18, pady=2)
        
        # Stats at bottom
        self._add_separator(sidebar)
        self.fps_label = tk.Label(
            sidebar,
            text="FPS: —",
            font=("Segoe UI", 9),
            fg=Config.TEXT_SECONDARY,
            bg=Config.LIGHT_BG
        )
        self.fps_label.pack(anchor="w", padx=12, pady=6)
    
    def _create_canvas_area(self, parent):
        """Center canvas for displaying images"""
        canvas_container = tk.Frame(parent, bg=Config.DARK_BG)
        canvas_container.pack(side="left", fill="both", expand=True, padx=(0, 10))
        
        # Title
        tk.Label(
            canvas_container,
            text="Preview",
            font=("Segoe UI", 11, "bold"),
            fg=Config.TEXT_PRIMARY,
            bg=Config.DARK_BG
        ).pack(anchor="w", pady=(0, 8))
        
        # Canvas
        canvas_frame = tk.Frame(
            canvas_container,
            bg=Config.CARD_BG,
            highlightbackground=Config.ACCENT_COLOR,
            highlightthickness=1
        )
        canvas_frame.pack(fill="both", expand=True)
        
        self.canvas = tk.Canvas(
            canvas_frame,
            bg=Config.CARD_BG,
            highlightthickness=0,
            cursor="crosshair"
        )
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", self._on_canvas_resize)
    
    def _create_results_panel(self, parent):
        """Right panel for detection results"""
        results_container = tk.Frame(parent, bg=Config.LIGHT_BG, width=280)
        results_container.pack(side="right", fill="y")
        results_container.pack_propagate(False)
        
        # Title
        tk.Label(
            results_container,
            text="Detections",
            font=("Segoe UI", 11, "bold"),
            fg=Config.TEXT_PRIMARY,
            bg=Config.LIGHT_BG
        ).pack(anchor="w", padx=12, pady=(12, 8))
        
        self._add_separator(results_container)
        
        # Object count
        self.obj_count_label = tk.Label(
            results_container,
            text="Objects: 0",
            font=("Segoe UI", 12, "bold"),
            fg=Config.ACCENT_COLOR,
            bg=Config.LIGHT_BG
        )
        self.obj_count_label.pack(anchor="w", padx=12, pady=(8, 12))
        
        # Detections list
        list_frame = tk.Frame(results_container, bg=Config.LIGHT_BG)
        list_frame.pack(fill="both", expand=True, padx=8, pady=0)
        
        scrollbar = tk.Scrollbar(list_frame, bg=Config.CARD_BG)
        scrollbar.pack(side="right", fill="y")
        
        self.detections_list = tk.Listbox(
            list_frame,
            bg=Config.CARD_BG,
            fg=Config.TEXT_PRIMARY,
            font=("Segoe UI", 9),
            selectbackground=Config.ACCENT_COLOR,
            selectforeground=Config.DARK_BG,
            borderwidth=0,
            highlightthickness=0,
            yscrollcommand=scrollbar.set
        )
        self.detections_list.pack(side="left", fill="both", expand=True)
        scrollbar.config(command=self.detections_list.yview)
        
        # Summary
        self._add_separator(results_container)
        self.summary_label = tk.Label(
            results_container,
            text="",
            font=("Segoe UI", 8),
            fg=Config.TEXT_SECONDARY,
            bg=Config.LIGHT_BG,
            wraplength=260,
            justify="left"
        )
        self.summary_label.pack(anchor="w", padx=12, pady=8)
    
    # ========================================================================
    # HELPER METHODS
    # ========================================================================
    
    def _add_section_title(self, parent, text):
        """Add a section title"""
        tk.Label(
            parent,
            text=text,
            font=("Segoe UI", 10, "bold"),
            fg=Config.TEXT_PRIMARY,
            bg=Config.LIGHT_BG
        ).pack(anchor="w", padx=12, pady=(12, 6))
    
    def _add_button(self, parent, text, command, color):
        """Create a styled button"""
        btn = tk.Button(
            parent,
            text=text,
            command=command,
            bg=Config.CARD_BG,
            fg=Config.TEXT_PRIMARY,
            activebackground=color,
            activeforeground="white",
            font=("Segoe UI", 9, "bold"),
            relief="flat",
            bd=0,
            padx=10,
            pady=8,
            cursor="hand2"
        )
        btn.pack(fill="x", padx=12, pady=3)
        
        # Hover effect
        def on_hover(e):
            btn.config(bg=color, fg="white")
        
        def on_leave(e):
            btn.config(bg=Config.CARD_BG, fg=Config.TEXT_PRIMARY)
        
        btn.bind("<Enter>", on_hover)
        btn.bind("<Leave>", on_leave)
        
        return btn
    
    def _add_separator(self, parent):
        """Add a separator line"""
        tk.Frame(
            parent,
            bg=Config.CARD_BG,
            height=1
        ).pack(fill="x", padx=8, pady=8)
    
    def _update_confidence(self, value):
        """Update confidence threshold"""
        val = float(value)
        self.detector.confidence = val
        self.conf_label.config(text=f"{int(val * 100)}%")
    
    def _change_model(self):
        """Change YOLO model"""
        if self.webcam_running:
            messagebox.showwarning("Warning", "Stop webcam before changing model")
            return
        
        self.detector.model_name = self.model_var.get()
        self.detector.is_loaded = False
        self._update_status("Reloading model...", "warning")
        self._load_model_async()
    
    def _update_status(self, msg, status_type="info"):
        """Update status label"""
        colors = {
            "info": Config.TEXT_SECONDARY,
            "success": Config.ACCENT_COLOR,
            "warning": "#f0883e",
            "error": Config.DANGER_COLOR
        }
        self.status_label.config(text=msg, fg=colors.get(status_type, Config.TEXT_SECONDARY))
    
    # ========================================================================
    # IMAGE DETECTION
    # ========================================================================
    
    def _open_image(self):
        """Open image file dialog"""
        file_types = [
            ("Images", "*.jpg *.jpeg *.png *.bmp *.webp"),
            ("All Files", "*.*")
        ]
        path = filedialog.askopenfilename(title="Open Image", filetypes=file_types)
        
        if not path:
            return
        
        # Load image
        img = cv2.imread(path)
        if img is None:
            messagebox.showerror("Error", "Could not read image file")
            return
        
        self.current_image = img
        self._display_image(img)
        self._update_status(f"Loaded: {Path(path).name}", "success")
        self._clear_detections()
    
    def _run_detection(self):
        """Run detection on current image"""
        if self.current_image is None:
            messagebox.showinfo("Info", "Please open an image first")
            return
        
        if not self.detector.is_loaded:
            messagebox.showinfo("Info", "Model is still loading, please wait")
            return
        
        self._update_status("Detecting...", "warning")
        self.update_idletasks()
        
        # Run detection
        start_time = time.time()
        result_img, detections = self.detector.detect_objects(self.current_image)
        elapsed = time.time() - start_time
        
        # Update UI
        self.result_image = result_img
        self._display_image(result_img)
        self._update_detections(detections)
        self._update_status(
            f"Done - {len(detections)} objects detected in {elapsed:.2f}s",
            "success"
        )
    
    def _save_result(self):
        """Save detection result"""
        if self.result_image is None:
            messagebox.showinfo("Info", "Please run detection first")
            return
        
        path = filedialog.asksaveasfilename(
            defaultextension=".jpg",
            filetypes=[("JPEG", "*.jpg"), ("PNG", "*.png")]
        )
        
        if path:
            cv2.imwrite(path, self.result_image)
            messagebox.showinfo("Success", f"Saved to:\n{path}")
    
    # ========================================================================
    # WEBCAM
    # ========================================================================
    
    def _toggle_webcam(self):
        """Start or stop webcam"""
        if self.webcam_running:
            self._stop_webcam()
        else:
            self._start_webcam()
    
    def _start_webcam(self):
        """Start webcam stream"""
        if not self.detector.is_loaded:
            messagebox.showinfo("Info", "Model is still loading")
            return
        
        self.webcam_cap = cv2.VideoCapture(0)
        if not self.webcam_cap.isOpened():
            messagebox.showerror("Error", "Cannot access webcam")
            return
        
        self.webcam_running = True
        self.btn_webcam.config(text="■ Stop Webcam")
        self._update_status("Webcam running...", "success")
        
        # Start webcam thread
        thread = threading.Thread(target=self._webcam_loop, daemon=True)
        thread.start()
    
    def _stop_webcam(self):
        """Stop webcam stream"""
        self.webcam_running = False
        
        if self.webcam_cap:
            self.webcam_cap.release()
            self.webcam_cap = None
        
        self.btn_webcam.config(text="► Start Webcam")
        self._update_status("Webcam stopped", "info")
        self._clear_detections()
    
    def _webcam_loop(self):
        """Webcam processing loop"""
        while self.webcam_running:
            ret, frame = self.webcam_cap.read()
            if not ret:
                break
            
            # Run detection
            result, detections = self.detector.detect_objects(frame)
            
            # Update UI
            self.after(0, self._display_image, result)
            self.after(0, self._update_detections, detections)
            
            # Update FPS
            self.frame_count += 1
            now = time.time()
            if now - self.last_fps_update >= 1.0:
                fps = self.frame_count / (now - self.last_fps_update)
                self.after(0, self.fps_label.config, {"text": f"FPS: {fps:.1f}"})
                self.last_fps_update = now
                self.frame_count = 0
    
    # ========================================================================
    # DISPLAY
    # ========================================================================
    
    def _display_image(self, bgr_frame):
        """Display image on canvas"""
        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb_frame)
        
        # Get canvas size
        canvas_w = self.canvas.winfo_width()
        canvas_h = self.canvas.winfo_height()
        
        if canvas_w < 50 or canvas_h < 50:
            canvas_w, canvas_h = 800, 600
        
        # Scale image to fit canvas
        img_w, img_h = pil_img.size
        scale = min(canvas_w / img_w, canvas_h / img_h, 1.0)
        new_w = int(img_w * scale)
        new_h = int(img_h * scale)
        
        pil_img = pil_img.resize((new_w, new_h), Image.Resampling.LANCZOS)
        
        # Create PhotoImage
        photo = ImageTk.PhotoImage(pil_img)
        self._current_photo = photo  # Keep reference
        
        # Display on canvas
        self.canvas.delete("all")
        x = (canvas_w - new_w) // 2
        y = (canvas_h - new_h) // 2
        self.canvas.create_image(x, y, anchor="nw", image=photo)
    
    def _on_canvas_resize(self, event):
        """Handle canvas resize"""
        if self.current_image is not None:
            self._display_image(self.current_image if self.result_image is None else self.result_image)
    
    def _update_detections(self, detections):
        """Update detection results panel"""
        self.detections_list.delete(0, "end")
        self.obj_count_label.config(text=f"Objects: {len(detections)}")
        
        # Count by type
        counts = {}
        for det in detections:
            label = det["label"]
            counts[label] = counts.get(label, 0) + 1
            
            # Add to list
            entry = f"{label.ljust(16)} {det['confidence']:.0%}"
            self.detections_list.insert("end", entry)
        
        # Summary
        if counts:
            summary = " • ".join(f"{v}× {k}" for k, v in sorted(counts.items()))
        else:
            summary = "No objects detected"
        
        self.summary_label.config(text=summary)
    
    def _clear_detections(self):
        """Clear detection panel"""
        self.detections_list.delete(0, "end")
        self.obj_count_label.config(text="Objects: 0")
        self.summary_label.config(text="")
    
    # ========================================================================
    # MODEL LOADING
    # ========================================================================
    
    def _load_model_async(self):
        """Load model in background thread"""
        def load():
            if self.detector.load_model():
                self.after(0, self._update_status, "Ready", "success")
            else:
                self.after(0, self._update_status, "Failed to load model", "error")
        
        thread = threading.Thread(target=load, daemon=True)
        thread.start()
    
    # ========================================================================
    # CLEANUP
    # ========================================================================
    
    def _on_closing(self):
        """Handle window closing"""
        self.webcam_running = False
        if self.webcam_cap:
            self.webcam_cap.release()
        self.destroy()


# ============================================================================
# ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    app = ObjectDetectionApp()
    app.mainloop()