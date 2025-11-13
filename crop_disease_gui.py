"""
Crop Disease Detection GUI Application
User-friendly Tkinter interface for testing the AI model with image uploads
Enhanced with Grad-CAM visual explanations
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
from PIL import Image, ImageTk
import sys
import os
import json
import threading
import time
from pathlib import Path

# Try to import required packages with error handling
try:
    import numpy as np
    NUMPY_AVAILABLE = True
except ImportError as e:
    print(f"Warning: NumPy not available: {e}")
    NUMPY_AVAILABLE = False

try:
    import matplotlib.pyplot as plt
    import matplotlib.cm as cm
    MATPLOTLIB_AVAILABLE = True
except ImportError as e:
    print(f"Warning: Matplotlib not available: {e}")
    MATPLOTLIB_AVAILABLE = False

try:
    import cv2
    OPENCV_AVAILABLE = True
except ImportError as e:
    print(f"Warning: OpenCV not available: {e}")
    OPENCV_AVAILABLE = False

# Try to import PyTorch components with error handling
try:
    import torch
    import torch.nn.functional as F
    import torchvision.transforms as transforms
    TORCH_AVAILABLE = True
except ImportError as e:
    print(f"Warning: PyTorch not available: {e}")
    print("The GUI will start but model functionality will be limited.")
    TORCH_AVAILABLE = False

# Add src to path for imports
sys.path.append('src')

class CropDiseaseGUI:
    """Main GUI application for crop disease detection"""
    
    def __init__(self, root):
        self.root = root
        self.root.title("CropGuard AI - Professional Disease Detection System")
        self.root.geometry("1600x900")
        
        # Modern color palette - Professional green and white theme
        self.colors = {
            'primary': '#10B981',      # Modern green
            'primary_dark': '#059669',  # Darker green
            'primary_light': '#D1FAE5', # Light green
            'secondary': '#3B82F6',     # Modern blue
            'accent': '#F59E0B',        # Amber for warnings
            'success': '#10B981',       # Green
            'warning': '#F59E0B',       # Amber
            'error': '#EF4444',         # Red
            'bg_main': '#F9FAFB',       # Very light gray
            'bg_card': '#FFFFFF',       # Pure white
            'bg_dark': '#1F2937',       # Dark gray
            'text_primary': '#111827',  # Almost black
            'text_secondary': '#6B7280',# Medium gray
            'text_light': '#9CA3AF',    # Light gray
            'border': '#E5E7EB',        # Light border
            'shadow': '#00000015'       # Subtle shadow
        }
        
        self.root.configure(bg=self.colors['bg_main'])
        
        # Initialize variables
        self.model = None
        self.class_names = []
        self.device = None
        self.current_image = None
        self.current_image_path = None
        self.disease_info = {}
        self.grad_cam = None  # For Grad-CAM explanations
        
        # Progress tracking variables
        self.progress_steps = [
            "🔄 Initializing analysis...",
            "🖼️ Processing image...", 
            "🧠 Running AI prediction...",
            "🔥 Generating heatmap...",
            "🎨 Creating overlay...",
            "📊 Analyzing attention...",
            "✅ Analysis complete!"
        ]
        self.current_step = 0
        
        # Load disease info first
        self.load_disease_info()
        
        # Create GUI
        self.create_widgets()
        
        # Load model after GUI is created (delayed start)
        self.root.after(100, self.load_model_async)
        
    def load_model_async(self):
        """Load model in background thread"""
        def load_model():
            try:
                # Check if GUI components are initialized
                if not hasattr(self, 'status_label') or not self.status_label:
                    return
                    
                if not TORCH_AVAILABLE:
                    self.root.after(0, lambda: self.status_label.config(
                        text="❌ PyTorch not available - Model functionality disabled", 
                        fg='red'
                    ))
                    return
                
                if not NUMPY_AVAILABLE:
                    self.root.after(0, lambda: self.status_label.config(
                        text="❌ NumPy not available - Model functionality disabled", 
                        fg='red'
                    ))
                    return
                
                from src.model import CropDiseaseResNet50
                
                # Try to import Grad-CAM with error handling
                try:
                    from src.explain import GradCAM
                    GRADCAM_AVAILABLE = True
                except ImportError as e:
                    print(f"Warning: Grad-CAM not available: {e}")
                    GRADCAM_AVAILABLE = False
                
                # Class names (updated for V3 model: Pepper, Potato, Tomato)
                self.class_names = [
                    'Pepper__bell___Bacterial_spot',
                    'Pepper__bell___healthy',
                    'Potato___Early_blight',
                    'Potato___healthy',
                    'Potato___Late_blight',
                    'Tomato__Target_Spot',
                    'Tomato__Tomato_mosaic_virus',
                    'Tomato__Tomato_YellowLeaf__Curl_Virus',
                    'Tomato_Bacterial_spot',
                    'Tomato_Early_blight',
                    'Tomato_healthy',
                    'Tomato_Late_blight',
                    'Tomato_Leaf_Mold',
                    'Tomato_Septoria_leaf_spot',
                    'Tomato_Spider_mites_Two_spotted_spider_mite'
                ]
                
                self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
                
                # Load the specified model
                model_path = 'models/crop_disease_v3_model.pth'
                
                # Check if model file is a Git LFS pointer (< 1KB = placeholder)
                is_lfs_pointer = False
                if os.path.exists(model_path):
                    file_size = os.path.getsize(model_path)
                    if file_size < 1024:  # Less than 1KB means it's a Git LFS pointer
                        is_lfs_pointer = True
                        error_msg = "⚠️ Model files not downloaded! Git LFS pointer detected."
                        print(f"\n{'='*60}")
                        print("ERROR: Model files are Git LFS pointers (not actual models)")
                        print(f"{'='*60}")
                        print("\nTo download the trained models (~100MB):")
                        print("1. Install Git LFS: https://git-lfs.github.com/")
                        print("2. Clone the repository properly:")
                        print("   git lfs install")
                        print("   git lfs pull")
                        print("\nOR download models directly from GitHub releases.")
                        print(f"{'='*60}\n")
                        
                        if hasattr(self, 'status_label') and self.status_label:
                            self.root.after(0, lambda: self.status_label.config(
                                text=error_msg + " See console for instructions.", 
                                fg='orange'
                            ))
                
                if os.path.exists(model_path) and not is_lfs_pointer:
                    try:
                        self.model = CropDiseaseResNet50(num_classes=len(self.class_names), pretrained=False)
                        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
                        
                        # Handle checkpoint format from crop_disease_v3_model.pth
                        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                            state_dict = checkpoint['model_state_dict']
                            # Also load class names from checkpoint if available
                            if 'class_names' in checkpoint:
                                saved_class_names = checkpoint['class_names']
                                if len(saved_class_names) != len(self.class_names):
                                    print(f"Warning: Class count mismatch. Saved: {len(saved_class_names)}, Current: {len(self.class_names)}")
                                self.class_names = saved_class_names  # Use class names from model
                        elif isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
                            state_dict = checkpoint['state_dict']
                        else:
                            state_dict = checkpoint
                        
                        self.model.load_state_dict(state_dict, strict=True)  # Changed to strict=True for better error detection
                        self.model.to(self.device)
                        self.model.eval()
                        
                        # Initialize Grad-CAM if available
                        if GRADCAM_AVAILABLE:
                            from src.explain import CropDiseaseExplainer
                            self.grad_cam = CropDiseaseExplainer(self.model, self.class_names, self.device)
                            status_msg = f"✅ Model and Grad-CAM loaded from {os.path.basename(model_path)}"
                        else:
                            status_msg = f"✅ Model loaded from {os.path.basename(model_path)} (Grad-CAM unavailable)"
                        
                        # Update status
                        if hasattr(self, 'status_label') and self.status_label:
                            self.root.after(0, lambda: self.status_label.config(
                                text=status_msg, 
                                fg='green'
                            ))
                        
                    except Exception as e:
                        error_msg = f"❌ Error loading model: {str(e)}"
                        if hasattr(self, 'status_label') and self.status_label:
                            self.root.after(0, lambda: self.status_label.config(
                                text=error_msg, 
                                fg='red'
                            ))
                elif not is_lfs_pointer:
                    error_msg = f"❌ Model file not found: {model_path}"
                    if hasattr(self, 'status_label') and self.status_label:
                        self.root.after(0, lambda: self.status_label.config(
                            text=error_msg, 
                            fg='red'
                        ))
                
                # Enable predict button
                if hasattr(self, 'predict_button') and self.predict_button:
                    self.root.after(0, lambda: self.predict_button.config(state='normal'))
                
            except Exception as e:
                # Check if GUI components are initialized before updating
                if hasattr(self, 'status_label') and self.status_label:
                    self.root.after(0, lambda: self.status_label.config(
                        text=f"❌ Error loading model: {str(e)}", 
                        fg='red'
                    ))
        
        # Start loading in background
        threading.Thread(target=load_model, daemon=True).start()
    
    def show_progress(self, step_index=None, message=None):
        """Show progress indicator with current step"""
        # Hide heatmap display and show progress
        self.heatmap_label.pack_forget()
        self.progress_frame.pack(expand=True)
        
        if step_index is not None:
            self.current_step = step_index
            if step_index < len(self.progress_steps):
                message = self.progress_steps[step_index]
        
        if message:
            self.progress_label.config(text=message)
        
        # Draw animated progress bar
        self.draw_progress_animation()
        self.root.update_idletasks()
    
    def hide_progress(self):
        """Hide progress indicator and show heatmap area"""
        self.progress_frame.pack_forget()
        self.heatmap_label.pack(fill='both', expand=True)
        self.current_step = 0
    
    def draw_progress_animation(self):
        """Draw modern animated progress indicator"""
        self.progress_canvas.delete("all")
        
        # Calculate progress percentage
        progress = (self.current_step + 1) / len(self.progress_steps)
        progress_width = int(250 * progress)
        
        # Draw progress bar fill with modern styling
        if progress_width > 0:
            self.progress_canvas.create_rectangle(
                0, 0, progress_width, 4,
                fill=self.colors['primary'],
                outline=''
            )
        
        # Draw remaining progress bar (lighter)
        if progress_width < 250:
            self.progress_canvas.create_rectangle(
                progress_width, 0, 250, 4,
                fill=self.colors['border'],
                outline=''
            )
        
        # Update canvas
        self.root.update_idletasks()
    
    def load_disease_info(self):
        """Load disease information from knowledge base"""
        try:
            with open('knowledge_base/disease_info.json', 'r') as f:
                kb_data = json.load(f)
                for disease in kb_data['diseases']:
                    key = f"{disease['crop']}___{disease['disease']}"
                    self.disease_info[key] = disease
        except Exception as e:
            print(f"Warning: Could not load disease info: {e}")
    
    def create_widgets(self):
        """Create and arrange GUI widgets"""
        
        # Header with gradient effect simulation
        header_frame = tk.Frame(self.root, bg=self.colors['bg_dark'], height=120)
        header_frame.pack(fill='x', pady=0)
        header_frame.pack_propagate(False)
        
        # Logo and title section
        title_container = tk.Frame(header_frame, bg=self.colors['bg_dark'])
        title_container.pack(expand=True)
        
        # Main title with modern styling
        title_label = tk.Label(
            title_container, 
            text="CROPGUARD AI", 
            font=('Segoe UI', 32, 'bold'),
            bg=self.colors['bg_dark'],
            fg='#FFFFFF'
        )
        title_label.pack(pady=(10, 0))
        
        # Subtitle with accent
        subtitle_label = tk.Label(
            title_container,
            text="Advanced Crop Disease Detection with AI-Powered Visual Analysis",
            font=('Segoe UI', 11),
            bg=self.colors['bg_dark'],
            fg=self.colors['text_light']
        )
        subtitle_label.pack(pady=(5, 10))
        
        # Version badge
        version_label = tk.Label(
            title_container,
            text="v3.0 | ResNet50 AI Model",
            font=('Segoe UI', 9),
            bg=self.colors['bg_dark'],
            fg=self.colors['primary']
        )
        version_label.pack()
        
        # Main content frame with padding
        main_frame = tk.Frame(self.root, bg=self.colors['bg_main'])
        main_frame.pack(fill='both', expand=True, padx=30, pady=20)
        
        # Left panel - Image upload and display (Modern Card Style)
        left_frame = tk.Frame(
            main_frame, 
            bg=self.colors['bg_card'], 
            relief='flat',
            highlightbackground=self.colors['border'],
            highlightthickness=1
        )
        left_frame.pack(side='left', fill='both', expand=True, padx=(0, 10))
        
        # Card header
        left_header = tk.Frame(left_frame, bg=self.colors['primary_light'], height=50)
        left_header.pack(fill='x')
        left_header.pack_propagate(False)
        
        left_title = tk.Label(
            left_header,
            text="Upload & Analyze",
            font=('Segoe UI', 14, 'bold'),
            bg=self.colors['primary_light'],
            fg=self.colors['primary_dark']
        )
        left_title.pack(side='left', padx=20, pady=12)
        
        # Upload section
        upload_frame = tk.Frame(left_frame, bg=self.colors['bg_card'])
        upload_frame.pack(pady=20)
        
        upload_button = tk.Button(
            upload_frame,
            text="Choose Leaf Image",
            command=self.upload_image,
            font=('Segoe UI', 12, 'bold'),
            bg=self.colors['primary'],
            fg='white',
            padx=40,
            pady=12,
            cursor='hand2',
            relief='flat',
            activebackground=self.colors['primary_dark'],
            activeforeground='white',
            bd=0
        )
        upload_button.pack(pady=5)
        
        # Image display section
        image_container = tk.Frame(left_frame, bg=self.colors['bg_card'])
        image_container.pack(fill='both', expand=True, padx=20, pady=(10, 20))
        
        # Image label header
        img_header = tk.Label(
            image_container,
            text="Original Image",
            font=('Segoe UI', 11, 'bold'),
            bg=self.colors['bg_card'],
            fg=self.colors['text_secondary']
        )
        img_header.pack(anchor='w', pady=(0, 8))
        
        self.image_frame = tk.Frame(
            image_container,
            bg=self.colors['bg_main'],
            highlightbackground=self.colors['border'],
            highlightthickness=1
        )
        self.image_frame.pack(fill='both', expand=True)
        
        self.image_label = tk.Label(
            self.image_frame,
            text="No image selected\n\nUpload a crop leaf image\nto begin analysis",
            font=('Segoe UI', 11),
            bg=self.colors['bg_main'],
            fg=self.colors['text_light'],
            relief='flat'
        )
        self.image_label.pack(fill='both', expand=True, padx=40, pady=40)
        
        # Analyze button - Modern design
        button_frame = tk.Frame(left_frame, bg=self.colors['bg_card'])
        button_frame.pack(fill='x', padx=20, pady=(0, 20))
        
        self.predict_button = tk.Button(
            button_frame,
            text="Start Analysis",
            command=self.predict_disease,
            font=('Segoe UI', 13, 'bold'),
            bg=self.colors['secondary'],
            fg='white',
            padx=40,
            pady=14,
            cursor='hand2',
            relief='flat',
            activebackground='#2563EB',
            activeforeground='white',
            state='disabled',
            bd=0
        )
        self.predict_button.pack(fill='x')
        
        # Middle panel - Heatmap visualization (Modern Card)
        middle_frame = tk.Frame(
            main_frame,
            bg=self.colors['bg_card'],
            relief='flat',
            highlightbackground=self.colors['border'],
            highlightthickness=1
        )
        middle_frame.pack(side='left', fill='both', expand=True, padx=(0, 10))
        
        # Card header
        middle_header = tk.Frame(middle_frame, bg=self.colors['accent'], height=50)
        middle_header.pack(fill='x')
        middle_header.pack_propagate(False)
        
        middle_title = tk.Label(
            middle_header,
            text="AI Visual Explanation",
            font=('Segoe UI', 14, 'bold'),
            bg=self.colors['accent'],
            fg='white'
        )
        middle_title.pack(side='left', padx=20, pady=12)
        
        # Heatmap display area
        self.heatmap_frame = tk.Frame(middle_frame, bg=self.colors['bg_card'])
        self.heatmap_frame.pack(fill='both', expand=True, padx=20, pady=20)
        
        # Progress indicators (initially hidden)
        self.progress_frame = tk.Frame(self.heatmap_frame, bg=self.colors['bg_card'])
        self.progress_frame.pack(expand=True)
        
        self.progress_label = tk.Label(
            self.progress_frame,
            text="",
            font=('Segoe UI', 11, 'bold'),
            bg=self.colors['bg_card'],
            fg=self.colors['primary']
        )
        self.progress_label.pack(pady=15)
        
        # Modern progress bar canvas
        self.progress_canvas = tk.Canvas(
            self.progress_frame,
            width=250,
            height=4,
            bg=self.colors['bg_card'],
            highlightthickness=0
        )
        self.progress_canvas.pack(pady=5)
        
        # Hide progress frame initially
        self.progress_frame.pack_forget()

        self.heatmap_label = tk.Label(
            self.heatmap_frame,
            text="Grad-CAM Heatmap\n\nAI attention visualization will appear here\n\nShowing which regions the model\nfocuses on for disease detection",
            font=('Segoe UI', 11),
            bg=self.colors['bg_main'],
            fg=self.colors['text_light'],
            relief='flat',
            highlightbackground=self.colors['border'],
            highlightthickness=1
        )
        self.heatmap_label.pack(fill='both', expand=True, padx=0, pady=0)
        
        # Modern legend with icons
        legend_frame = tk.Frame(middle_frame, bg=self.colors['bg_card'])
        legend_frame.pack(fill='x', padx=20, pady=(0, 20))
        
        legend_title = tk.Label(
            legend_frame,
            text="Heat Map Legend:",
            font=('Segoe UI', 9, 'bold'),
            bg=self.colors['bg_card'],
            fg=self.colors['text_secondary']
        )
        legend_title.pack(anchor='w', pady=(0, 5))
        
        # Legend items
        legend_items = tk.Frame(legend_frame, bg=self.colors['bg_card'])
        legend_items.pack(fill='x')
        
        for color, label in [('#EF4444', 'High'), ('#F59E0B', 'Medium'), ('#3B82F6', 'Low')]:
            item_frame = tk.Frame(legend_items, bg=self.colors['bg_card'])
            item_frame.pack(side='left', padx=(0, 15))
            
            color_box = tk.Label(
                item_frame,
                text="  ",
                bg=color,
                font=('Arial', 1),
                relief='flat',
                width=2
            )
            color_box.pack(side='left', padx=(0, 5))
            
            text_label = tk.Label(
                item_frame,
                text=f"{label} Attention",
                font=('Segoe UI', 9),
                bg=self.colors['bg_card'],
                fg=self.colors['text_secondary']
            )
            text_label.pack(side='left')
        
        # Right panel - Results (Modern Card)
        right_frame = tk.Frame(
            main_frame,
            bg=self.colors['bg_card'],
            relief='flat',
            highlightbackground=self.colors['border'],
            highlightthickness=1
        )
        right_frame.pack(side='right', fill='both', expand=True, padx=0)
        
        # Card header
        right_header = tk.Frame(right_frame, bg=self.colors['secondary'], height=50)
        right_header.pack(fill='x')
        right_header.pack_propagate(False)
        
        results_header = tk.Label(
            right_header,
            text="Detection Results",
            font=('Segoe UI', 14, 'bold'),
            bg=self.colors['secondary'],
            fg='white'
        )
        results_header.pack(side='left', padx=20, pady=12)
        
        # Results display area
        self.results_frame = tk.Frame(right_frame, bg=self.colors['bg_card'])
        self.results_frame.pack(fill='both', expand=True, padx=0, pady=0)
        
        # Modern scrollable text area for results
        self.results_text = scrolledtext.ScrolledText(
            self.results_frame,
            wrap=tk.WORD,
            font=('Segoe UI', 10),
            bg=self.colors['bg_card'],
            fg=self.colors['text_primary'],
            relief='flat',
            bd=0,
            padx=20,
            pady=20,
            height=25,
            width=45
        )
        self.results_text.pack(fill='both', expand=True)
        
        # Initial welcome message with modern formatting
        welcome_text = """Welcome to CropGuard AI

Your Professional Disease Detection System

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Getting Started:

1. Upload Image
   Choose a clear photo of a crop leaf

2. Start Analysis  
   Let AI analyze the leaf for diseases

3. View Results
   Get detailed diagnosis & treatment

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

System Capabilities:

✓ 15 Disease Classes
✓ 3 Crop Types (Pepper, Potato, Tomato)
✓ ResNet50 AI Architecture
✓ Visual Explanation (Grad-CAM)
✓ Treatment Recommendations
✓ Risk Assessment

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Ready to analyze your crops!"""
        
        self.results_text.insert('1.0', welcome_text)
        self.results_text.config(state='disabled')
        
        # Modern Status bar
        status_frame = tk.Frame(self.root, bg=self.colors['bg_dark'], height=40)
        status_frame.pack(side='bottom', fill='x')
        status_frame.pack_propagate(False)
        
        # Status container
        status_container = tk.Frame(status_frame, bg=self.colors['bg_dark'])
        status_container.pack(fill='both', expand=True, padx=20)
        
        self.status_label = tk.Label(
            status_container,
            text="Loading AI model...",
            font=('Segoe UI', 9),
            bg=self.colors['bg_dark'],
            fg=self.colors['text_light'],
            anchor='w'
        )
        self.status_label.pack(side='left', pady=10)
        
        # Device info with modern styling
        if TORCH_AVAILABLE and NUMPY_AVAILABLE:
            device_type = 'GPU' if torch.cuda.is_available() else 'CPU'
            device_color = self.colors['success'] if device_type == 'GPU' else self.colors['secondary']
            device_info = f"Device: {device_type}"
        else:
            missing_packages = []
            if not TORCH_AVAILABLE:
                missing_packages.append("PyTorch")
            if not NUMPY_AVAILABLE:
                missing_packages.append("NumPy")
            device_info = f"Missing: {', '.join(missing_packages)}"
            device_color = self.colors['error']
        
        device_label = tk.Label(
            status_container,
            text=device_info,
            font=('Segoe UI', 9),
            bg=self.colors['bg_dark'],
            fg=device_color,
            anchor='e'
        )
        device_label.pack(side='right', pady=10)
        
        # Version info
        version_info = tk.Label(
            status_container,
            text="v3.0",
            font=('Segoe UI', 9),
            bg=self.colors['bg_dark'],
            fg=self.colors['text_light'],
            anchor='e'
        )
        version_info.pack(side='right', padx=(0, 20), pady=10)
    
    def upload_image(self):
        """Handle image upload"""
        file_types = [
            ('Image files', '*.jpg *.jpeg *.png *.bmp *.tiff *.tif'),
            ('JPEG files', '*.jpg *.jpeg'),
            ('PNG files', '*.png'),
            ('All files', '*.*')
        ]
        
        file_path = filedialog.askopenfilename(
            title="Select Crop Leaf Image",
            filetypes=file_types
        )
        
        if file_path:
            try:
                # Load and display image
                image = Image.open(file_path)
                self.current_image = image
                self.current_image_path = file_path
                
                # Resize image for display
                display_size = (300, 300)
                image_display = image.copy()
                image_display.thumbnail(display_size, Image.Resampling.LANCZOS)
                
                # Convert to PhotoImage
                photo = ImageTk.PhotoImage(image_display)
                
                # Update image label
                self.image_label.config(image=photo, text="")
                self.image_label.image = photo  # Keep a reference
                
                # Update status with modern styling
                filename = os.path.basename(file_path)
                self.status_label.config(
                    text=f"Image loaded: {filename}",
                    fg=self.colors['success']
                )
                
                # Clear previous results with modern formatting
                self.results_text.config(state='normal')
                self.results_text.delete('1.0', tk.END)
                
                modern_info = f"""Image Upload Successful

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

File Information:

• Filename: {filename}
• Dimensions: {image.size[0]} × {image.size[1]} px
• Color Mode: {image.mode}
• Status: Ready for Analysis

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Next Step:

Click 'Start Analysis' button to begin
AI-powered disease detection.

The system will:
✓ Analyze the leaf image
✓ Identify potential diseases
✓ Generate attention heatmap
✓ Provide treatment recommendations"""
                
                self.results_text.insert('1.0', modern_info)
                self.results_text.config(state='disabled')
                
                # Clear previous heatmap with modern text
                self.heatmap_label.config(
                    image='',
                    text="Grad-CAM Heatmap\n\nAI attention visualization will appear here\n\nShowing which regions the model\nfocuses on for disease detection",
                    bg=self.colors['bg_main'],
                    fg=self.colors['text_light']
                )
                
            except Exception as e:
                messagebox.showerror("Error", f"Failed to load image:\n{str(e)}")
    
    def generate_gradcam_heatmap(self, input_tensor, predicted_class_idx):
        """Generate Grad-CAM heatmap for the predicted class"""
        try:
            if self.grad_cam is None:
                return None
            
            # Generate Grad-CAM
            cam, _, _ = self.grad_cam.generate_cam(input_tensor, predicted_class_idx)
            return cam
            
        except Exception as e:
            print(f"Error generating Grad-CAM: {e}")
            return None
    
    def create_heatmap_overlay(self, original_image, cam, alpha=0.4):
        """Create heatmap overlay on original image"""
        try:
            if not OPENCV_AVAILABLE or not MATPLOTLIB_AVAILABLE or not NUMPY_AVAILABLE:
                print("Warning: Required packages not available for heatmap overlay")
                return original_image
            
            # Resize CAM to match original image size
            original_size = original_image.size
            cam_resized = cv2.resize(cam, original_size)
            
            # Convert to heatmap using jet colormap
            heatmap = cm.jet(cam_resized)[:, :, :3]  # Remove alpha channel
            heatmap = (heatmap * 255).astype(np.uint8)
            
            # Convert original image to numpy
            original_np = np.array(original_image)
            
            # Ensure both images have the same number of channels
            if len(original_np.shape) == 3 and original_np.shape[2] == 3:
                # RGB image
                overlay = cv2.addWeighted(original_np, 1-alpha, heatmap, alpha, 0)
            else:
                # Convert grayscale to RGB if needed
                if len(original_np.shape) == 2:
                    original_np = cv2.cvtColor(original_np, cv2.COLOR_GRAY2RGB)
                overlay = cv2.addWeighted(original_np, 1-alpha, heatmap, alpha, 0)
            
            return Image.fromarray(overlay)
            
        except Exception as e:
            print(f"Error creating heatmap overlay: {e}")
            return original_image
    
    def display_heatmap(self, heatmap_image):
        """Display the heatmap in the GUI"""
        try:
            # Resize heatmap for display
            display_size = (280, 280)
            heatmap_display = heatmap_image.copy()
            heatmap_display.thumbnail(display_size, Image.Resampling.LANCZOS)
            
            # Convert to PhotoImage
            heatmap_photo = ImageTk.PhotoImage(heatmap_display)
            
            # Update heatmap label
            self.heatmap_label.config(image=heatmap_photo, text="")
            self.heatmap_label.image = heatmap_photo  # Keep a reference
            
        except Exception as e:
            print(f"Error displaying heatmap: {e}")
            self.heatmap_label.config(
                text=f"Error displaying heatmap:\n{str(e)}",
                image=''
            )
    
    def predict_disease_threaded(self):
        """Run prediction in a separate thread to avoid blocking UI"""
        try:
            start_time = time.time()
            
            # Step 1: Initialize
            self.root.after(0, lambda: self.show_progress(0))
            time.sleep(0.5)  # Brief pause for user to see step
            
            # Step 2: Process image
            self.root.after(0, lambda: self.show_progress(1))
            
            # Preprocess image
            img_tensor = self.preprocess_image(self.current_image_path)
            if img_tensor is None:
                self.root.after(0, lambda: self.show_error("Failed to preprocess image"))
                return
            
            # Step 3: Run prediction
            self.root.after(0, lambda: self.show_progress(2))
            time.sleep(0.3)
            
            # Get prediction
            self.model.eval()
            with torch.no_grad():
                outputs = self.model(img_tensor)
                probabilities = torch.nn.functional.softmax(outputs, dim=1)
                predicted_idx = torch.argmax(probabilities, dim=1).item()
                confidence = probabilities[0][predicted_idx].item()
                
                predicted_class = self.class_names[predicted_idx]
            
            # Step 4: Generate heatmap
            self.root.after(0, lambda: self.show_progress(3))
            time.sleep(0.3)
            
            # Generate Grad-CAM heatmap
            try:
                if self.grad_cam is None:
                    from src.explain import CropDiseaseExplainer
                    self.grad_cam = CropDiseaseExplainer(self.model, self.class_names, self.device)
                
                # Step 5: Create overlay
                self.root.after(0, lambda: self.show_progress(4))
                
                heatmap_data = self.grad_cam.explain_prediction(
                    self.current_image_path, 
                    return_base64=True
                )
                
                if heatmap_data and 'overlay_base64' in heatmap_data:
                    # Step 6: Analyze attention
                    self.root.after(0, lambda: self.show_progress(5))
                    time.sleep(0.2)
                    
                    # Decode and display heatmap
                    import base64
                    from io import BytesIO
                    
                    overlay_data = base64.b64decode(heatmap_data['overlay_base64'])
                    overlay_image = Image.open(BytesIO(overlay_data))
                    
                    # Step 7: Complete
                    elapsed_time = time.time() - start_time
                    self.root.after(0, lambda: self.show_progress(6))
                    time.sleep(0.3)
                    
                    # Update UI with results
                    self.root.after(0, lambda: self.display_results(
                        predicted_class, confidence, overlay_image, elapsed_time
                    ))
                else:
                    self.root.after(0, lambda: self.display_results(
                        predicted_class, confidence, None, time.time() - start_time
                    ))
                    
            except Exception as e:
                print(f"Grad-CAM error: {e}")
                # Still show prediction without heatmap
                elapsed_time = time.time() - start_time
                self.root.after(0, lambda: self.display_results(
                    predicted_class, confidence, None, elapsed_time
                ))
                
        except Exception as e:
            error_msg = f"Prediction failed: {str(e)}"
            print(error_msg)
            self.root.after(0, lambda: self.show_error(error_msg))
    
    def predict_disease(self):
        """Start prediction process with progress tracking"""
        if self.current_image_path is None:
            self.show_error("Please select an image first")
            return
        
        if self.model is None:
            self.show_error("Model not loaded. Please restart the application.")
            return
        
        # Clear previous results
        self.clear_results()
        
        # Start prediction in background thread
        import threading
        thread = threading.Thread(target=self.predict_disease_threaded)
        thread.daemon = True
        thread.start()
    
    def display_results(self, predicted_class, confidence, heatmap_image=None, elapsed_time=0):
        """Display prediction results and heatmap"""
        # Hide progress and show results
        self.hide_progress()
        
        # Display heatmap if available
        if heatmap_image:
            # Resize heatmap to fit the frame
            display_size = (400, 300)
            heatmap_image = heatmap_image.resize(display_size, Image.Resampling.LANCZOS)
            heatmap_photo = ImageTk.PhotoImage(heatmap_image)
            
            self.heatmap_label.config(
                image=heatmap_photo,
                text="",
                compound='center'
            )
            self.heatmap_label.image = heatmap_photo  # Keep reference
        else:
            self.heatmap_label.config(
                image="",
                text="Heatmap generation failed\n\nPrediction available in results panel →",
                font=('Arial', 11),
                bg='#fff3cd',
                fg='#856404'
            )
        
        # Update prediction results with modern formatting
        risk_level = self.determine_risk_level(predicted_class)
        
        # Format disease name for display
        disease_display = predicted_class.replace('___', ' - ').replace('__', ' - ').replace('_', ' ')
        
        # Determine risk emoji and color
        if 'healthy' in predicted_class.lower():
            risk_emoji = "✓"
            risk_status = "HEALTHY"
        elif 'High' in risk_level:
            risk_emoji = "⚠"
            risk_status = "HIGH RISK"
        else:
            risk_emoji = "•"
            risk_status = "MONITOR"
        
        # Build modern result text
        result_text = f"""DETECTION RESULTS

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Detected Condition:
{disease_display}

Confidence Level:
{confidence:.1%}

Risk Assessment:
{risk_emoji} {risk_status}

Analysis Time:
{elapsed_time:.2f} seconds

Visual Explanation:
{'✓ Generated Successfully' if heatmap_image else '✗ Not Available'}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

"""
        
        # Add disease information with modern formatting
        disease_info = self.disease_info.get(predicted_class, {})
        if disease_info:
            result_text += "DETAILED INFORMATION\n\n"
            
            if 'description' in disease_info:
                result_text += "Description:\n"
                description = disease_info['description']
                # Better word wrapping
                words = description.split()
                wrapped = ""
                line = ""
                for word in words:
                    if len(line + word) > 45:
                        wrapped += line.strip() + "\n"
                        line = word + " "
                    else:
                        line += word + " "
                wrapped += line.strip()
                result_text += wrapped + "\n\n"
            
            if 'symptoms' in disease_info:
                result_text += "Key Symptoms:\n"
                for i, symptom in enumerate(disease_info['symptoms'][:5], 1):
                    result_text += f"• {symptom}\n"
                result_text += "\n"
            
            if 'treatment' in disease_info or 'solutions' in disease_info:
                result_text += "Treatment & Management:\n"
                treatment_text = disease_info.get('treatment', disease_info.get('solutions', ['Contact agricultural expert'])[0])
                if isinstance(treatment_text, list):
                    for solution in treatment_text[:3]:
                        result_text += f"• {solution}\n"
                else:
                    words = treatment_text.split()
                    wrapped = ""
                    line = ""
                    for word in words:
                        if len(line + word) > 45:
                            wrapped += line.strip() + "\n"
                            line = word + " "
                        else:
                            line += word + " "
                    wrapped += line.strip()
                    result_text += wrapped + "\n"
                result_text += "\n"
                
            if 'prevention' in disease_info:
                result_text += "Prevention Measures:\n"
                for i, prevention in enumerate(disease_info['prevention'][:3], 1):
                    result_text += f"• {prevention}\n"
                result_text += "\n"
        else:
            result_text += "DETAILED INFORMATION\n\n"
            result_text += "Extended information not available.\n"
            result_text += "Consult with agricultural experts\n"
            result_text += "for comprehensive guidance.\n\n"
        
        result_text += "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n\n"
        
        # Modern disclaimer
        result_text += "IMPORTANT NOTICE\n\n"
        result_text += "This AI analysis is provided for reference\n"
        result_text += "purposes only. Always consult qualified\n"
        result_text += "agricultural professionals for accurate\n"
        result_text += "diagnosis and treatment recommendations."
        
        # Show success message in status bar with modern styling
        disease_short = predicted_class.split('_')[0] if '_' in predicted_class else predicted_class
        status_msg = f"Analysis complete: {disease_short} ({confidence:.0%} confidence)"
        self.status_label.config(text=status_msg, fg=self.colors['success'])
        
        # Update result display
        self.results_text.config(state='normal')
        self.results_text.delete(1.0, tk.END)
        self.results_text.insert(tk.END, result_text)
        self.results_text.config(state='disabled')
    
    def show_error(self, message):
        """Show error message and hide progress with modern styling"""
        self.hide_progress()
        self.status_label.config(text=f"Error: {message}", fg=self.colors['error'])
        
        # Show error in heatmap area with modern colors
        self.heatmap_label.config(
            image="",
            text=f"Analysis Error\n\n{message}",
            font=('Segoe UI', 11),
            bg='#FEE2E2',
            fg=self.colors['error']
        )
    
    def clear_results(self):
        """Clear previous results with modern styling"""
        self.results_text.config(state='normal')
        self.results_text.delete(1.0, tk.END)
        self.results_text.config(state='disabled')
        self.status_label.config(text="Ready for analysis...", fg=self.colors['text_light'])

    def determine_risk_level(self, predicted_class):
        """Determine risk level based on disease prediction"""
        if 'healthy' in predicted_class.lower():
            return "🟢 Low Risk - Healthy Plant"
        elif any(term in predicted_class.lower() for term in ['blight', 'spot', 'rust', 'mold']):
            return "🔴 High Risk - Disease Detected"
        else:
            return "🟡 Medium Risk - Monitor Closely"

    def preprocess_image(self, image_path):
        """Preprocess image for model prediction"""
        try:
            if not TORCH_AVAILABLE:
                return None
                
            import torchvision.transforms as transforms
            
            # Load and preprocess image
            image = Image.open(image_path).convert('RGB')
            
            transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
            
            return transform(image).unsqueeze(0).to(self.device)
            
        except Exception as e:
            print(f"Error preprocessing image: {e}")
            return None


def main():
    """Main function to run the GUI application"""
    
    # Create main window
    root = tk.Tk()
    
    # Set window icon (if available)
    try:
        root.iconbitmap('icon.ico')  # Add icon file if available
    except:
        pass
    
    # Create application
    app = CropDiseaseGUI(root)
    
    # Center window on screen
    root.update_idletasks()
    width = root.winfo_width()
    height = root.winfo_height()
    x = (root.winfo_screenwidth() // 2) - (width // 2)
    y = (root.winfo_screenheight() // 2) - (height // 2)
    root.geometry(f'{width}x{height}+{x}+{y}')
    
    # Configure window resizing with modern dimensions
    root.minsize(1400, 800)  # Minimum size for proper display
    
    # Start GUI event loop
    root.mainloop()

if __name__ == "__main__":
    try:
        print("🚀 Starting Crop Disease Detection GUI with Visual Explanations...")
        print("🔥 Features: AI Disease Detection + Grad-CAM Heatmaps")
    except UnicodeEncodeError:
        print("Starting Crop Disease Detection GUI with Visual Explanations...")
        print("Features: AI Disease Detection + Grad-CAM Heatmaps")
    main()
