# 🌱 Crop Disease Detection AI

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1.0-red.svg)](https://pytorch.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.104.1-green.svg)](https://fastapi.tiangolo.com)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An AI-powered crop disease detection system using deep learning to identify diseases in pepper, potato, and tomato crops from leaf images. The system provides accurate disease classification, risk assessment, visual explanations, and treatment recommendations.

> **🧹 Recently Cleaned & Optimized**: This project has been streamlined for local development without Docker dependencies. All duplicate files, old model versions, and temporary outputs have been removed for a cleaner codebase.

## 🎯 Project Overview

This project implements a comprehensive crop disease detection pipeline that:
- **Detects 15 different diseases** across pepper, potato, and tomato crops
- **Provides visual explanations** using Grad-CAM heatmaps
- **Offers treatment recommendations** from an integrated knowledge base
- **Calculates risk levels** based on confidence and environmental factors
- **Supports multiple interfaces**: GUI application, REST API, and batch processing

### 🏆 Key Features

- **🤖 AI Model**: ResNet50-based transfer learning with 26.1M parameters
- **📊 Disease Classes**: 17 classes including healthy variants for each crop
- **🎨 Visual Explanations**: Grad-CAM heatmaps highlighting infected regions
- **📚 Knowledge Base**: Comprehensive disease information with symptoms and treatments
- **⚡ Real-time Processing**: Fast inference with GPU/CPU support
- **🌐 REST API**: FastAPI backend with comprehensive endpoints
- **🖥️ GUI Application**: User-friendly Tkinter interface
- **📈 Risk Assessment**: Multi-factor risk calculation including weather data

## 📁 Project Structure

```
AiCropDiseasesDetection/
├── 📂 api/                     # FastAPI backend
│   ├── main.py                 # API server with endpoints
│   ├── requirements.txt        # API dependencies
│   └── __init__.py             # Package marker
├── 📂 data/                    # Dataset (train/val/test splits)
│   ├── train/                 # Training images
│   ├── val/                   # Validation images
│   └── test/                  # Test images
├── 📂 knowledge_base/          # Disease information
│   └── disease_info.json      # Symptoms, treatments, prevention
├── 📂 models/                  # Trained model weights
│   ├── crop_disease_v3_model.pth      # Latest V3 model (recommended)
│   └── README.txt              # Model information
├── 📂 notebooks/               # Jupyter notebooks
│   └── train_resnet50.ipynb   # Training notebook
├── 📂 outputs/                 # Results and visualizations
│   ├── heatmaps/              # Grad-CAM visualizations
│   └── *.json                 # Evaluation results
├── 📂 src/                     # Core source code
│   ├── dataset.py             # Data loading and preprocessing
│   ├── model.py               # ResNet50 architecture
│   ├── train.py               # Training pipeline
│   ├── evaluate.py            # Model evaluation
│   ├── explain.py             # Grad-CAM explanations
│   ├── risk_level.py          # Risk assessment logic
│   └── predict_cli.py         # CLI predictor
├── 📂 tests/                   # Unit tests
├── crop_disease_gui.py         # Tkinter GUI application
├── requirements.txt            # Main dependencies
└── TRAINING_REPORT.md          # Performance analysis
```

## 🛠️ Technology Stack

### Core Technologies
- **Deep Learning**: PyTorch 2.1.0, torchvision 0.16.0
- **Model Architecture**: ResNet50 with transfer learning
- **Computer Vision**: OpenCV, PIL/Pillow
- **API Framework**: FastAPI 0.104.1 with Uvicorn
- **GUI Framework**: Tkinter (built-in Python)

### Dependencies
- **Data Science**: NumPy, scikit-learn, matplotlib, seaborn
- **Image Processing**: OpenCV-Python, Pillow
- **Web Framework**: FastAPI, Uvicorn, python-multipart
- **Authentication**: python-jose, passlib
- **Visualization**: matplotlib, seaborn

### Development Tools
- **Environment**: Python 3.8+
- **Notebooks**: Jupyter/Google Colab support
- **Version Control**: Git
- **Local Development**: Optimized for Windows PowerShell

## 🚀 Installation & Setup

### Prerequisites
- Python 3.8 or higher
- pip package manager
- (Optional) CUDA-compatible GPU for faster training

### 1. Clone Repository
```bash
git clone https://github.com/vivek12coder/AiCropDiseasesDetection.git
cd AiCropDiseasesDetection
```

### 2. Create Virtual Environment
```powershell
# Windows PowerShell (recommended)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Alternative for Command Prompt
python -m venv .venv
.venv\Scripts\activate.bat

# macOS/Linux
python -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies
```powershell
# Install main dependencies
pip install -r requirements.txt

# For API development (optional)
pip install -r api/requirements.txt
```

### 4. Pre-trained Model
The repository includes the latest pre-trained model:
- `models/crop_disease_v3_model.pth` - Latest V3 model (recommended)

> **Note**: Older model versions have been removed to keep the project clean. Only the latest, best-performing model is included.

### 5. Verify Installation
```bash
python -c "import torch; print(f'PyTorch: {torch.__version__}')"
python -c "import torchvision; print(f'TorchVision: {torchvision.__version__}')"
```

## 📖 Usage Guide

### 🖥️ GUI Application (Recommended for End Users)

Launch the user-friendly GUI application:

```powershell
python crop_disease_gui.py
```

**Features:**
- 📁 **Image Upload**: Browse and select crop leaf images
- 🔍 **AI Analysis**: One-click disease detection
- 📊 **Results Display**: Detailed predictions with confidence scores
- 📚 **Disease Information**: Symptoms, treatments, and prevention tips
- 🎯 **Risk Assessment**: Color-coded risk levels

**Supported Image Formats**: JPG, JPEG, PNG, BMP, TIFF

### 🌐 REST API Server

Start the FastAPI server for programmatic access:

```powershell
# Start API server (recommended)
python -m api.main

# Alternative using uvicorn directly
uvicorn api.main:app --host 127.0.0.1 --port 8000
```

**API Endpoints:**
- `POST /predict` - Single image disease prediction
- `POST /batch_predict` - Multiple image processing
- `GET /health` - API health check
- `GET /classes` - List supported disease classes
- `GET /disease_info/{crop}/{disease}` - Disease information

**API Documentation**: http://127.0.0.1:8000/docs

### 📊 Model Training & Evaluation

Train and evaluate your own model with custom data:

```powershell
# Evaluate existing model
python -m src.evaluate

# Train new model
python -m src.train

# Generate visual explanations
python -m src.explain
```

### 🔍 CLI Prediction Tool

Quick single-image prediction via command line:

```powershell
# Predict disease for a single image
python -m src.predict_cli -i test_leaf_sample.jpg -m models\crop_disease_v3_model.pth

# With custom class names file
python -m src.predict_cli -i your_image.jpg --classes custom_classes.json
```

### 🔬 Jupyter Notebooks

Explore the training process interactively:

```powershell
jupyter notebook notebooks/train_resnet50.ipynb
```

## 💡 Usage Examples

### Python API Usage

```python
import requests

# Single image prediction
with open('leaf_image.jpg', 'rb') as f:
    response = requests.post(
        'http://127.0.0.1:8000/predict',
        files={'file': f},
        data={'include_explanation': True}
    )

result = response.json()
print(f"Disease: {result['disease']}")
print(f"Confidence: {result['confidence']:.2%}")
print(f"Risk Level: {result['risk_level']}")
```

### Command Line Usage

```powershell
# Evaluate model performance
python -m src.evaluate

# Single image CLI prediction
python -m src.predict_cli -i test_leaf_sample.jpg -m models\crop_disease_v3_model.pth
```

### GUI Application Workflow

1. **Launch Application**: `python crop_disease_gui.py`
2. **Upload Image**: Click "📁 Select Image" button
3. **Analyze**: Click "🔍 Analyze Disease" button
4. **View Results**: See detailed analysis in results panel

## 🎯 Model Performance

### Current Performance (V3 Model)
- **Model Architecture**: ResNet50 with custom classifier layers
- **Parameters**: 26.1M total parameters
- **Input Size**: 224x224 RGB images
- **Classes**: 15 disease classes across 3 crops
- **Inference Speed**: ~0.1 seconds per image on CPU

### Supported Disease Classes

**Pepper Diseases:**
- Bell Pepper Bacterial Spot
- Bell Pepper Healthy

**Potato Diseases:**
- Early Blight
- Late Blight
- Healthy

**Tomato Diseases:**
- Target Spot
- Tomato Mosaic Virus
- Tomato Yellow Leaf Curl Virus
- Bacterial Spot
- Early Blight
- Late Blight
- Leaf Mold
- Septoria Leaf Spot
- Spider Mites (Two-spotted)
- Healthy

> **Note**: The model has been trained on limited data. For production use, consider collecting more training samples per class.

## 🔧 Configuration

### Environment Variables
```powershell
# Optional: Set device preference
$env:TORCH_DEVICE="cuda"  # or 'cpu'

# Optional: Set model path
$env:MODEL_PATH="models/crop_disease_v3_model.pth"
```

### API Configuration
Edit `api/main.py` for production settings:
- CORS origins
- Authentication
- Rate limiting
- Logging levels

## 🚀 Deployment

### Local Development
```powershell
# GUI Application
python crop_disease_gui.py

# API Server
python -m api.main

# CLI Prediction
python -m src.predict_cli -i test_leaf_sample.jpg
```

### Local (Non-Docker) Quick Start

Use these steps on Windows PowerShell to run locally without Docker:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
# Optional: API extras
pip install -r api/requirements.txt

# Evaluate model
python -m src.evaluate

# Run API
python -m api.main

# Single-image CLI prediction
python -m src.predict_cli -i test_leaf_sample.jpg -m models\crop_disease_v3_model.pth
```

### Cloud Deployment
The API is ready for deployment on:
- **AWS**: EC2, Lambda, ECS
- **Google Cloud**: Cloud Run, Compute Engine
- **Azure**: Container Instances, App Service
- **Heroku**: Container deployment

## 🤝 Contributing

### Development Setup
1. Fork the repository
2. Create feature branch: `git checkout -b feature/new-feature`
3. Make changes and test thoroughly
4. Submit pull request with detailed description

### Contribution Guidelines
- Follow PEP 8 style guidelines
- Add unit tests for new features
- Update documentation for API changes
- Ensure backward compatibility

### Areas for Contribution
- **Data Collection**: Expand disease image dataset
- **Model Improvements**: Experiment with new architectures
- **Feature Enhancement**: Add new crops/diseases
- **Performance Optimization**: Speed and accuracy improvements
- **Documentation**: Tutorials and examples

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 👥 Authors & Acknowledgments

**Project Team:**
- **Lead Developer**: [Your Name]
- **AI/ML Engineer**: [Team Member]
- **Data Scientist**: [Team Member]

**Acknowledgments:**
- PlantVillage dataset for training data
- PyTorch team for deep learning framework
- FastAPI team for web framework
- Open source community for various tools

## 📞 Support & Contact

### Getting Help
- **Documentation**: Check this README and code comments
- **Issues**: Create GitHub issue for bugs/feature requests
- **Discussions**: Use GitHub discussions for questions

### Contact Information
- **GitHub Repository**: https://github.com/vivek12coder/AiCropDiseasesDetection
- **Issues**: Create GitHub issue for bugs/feature requests
- **Project Owner**: @vivek12coder

## 🔮 Future Roadmap

### Phase 1: Data Enhancement (Weeks 1-2)
- [ ] Collect 1000+ images per disease class
- [ ] Implement advanced data augmentation
- [ ] Create balanced train/val/test splits

### Phase 2: Model Optimization (Weeks 3-4)
- [ ] Experiment with EfficientNet, MobileNet
- [ ] Implement ensemble methods
- [ ] Add uncertainty estimation

### Phase 3: Feature Expansion (Weeks 5-6)
- [ ] Add more crop types (rice, wheat, etc.)
- [ ] Implement real-time video processing
- [ ] Mobile app development

### Phase 4: Production Enhancement (Weeks 7-8)
- [ ] Cloud deployment with auto-scaling
- [ ] Monitoring and logging system
- [ ] User analytics and feedback system

---

## 📊 Quick Start Checklist

- [ ] Install Python 3.8+
- [ ] Clone repository
- [ ] Install dependencies: `pip install -r requirements.txt`
- [ ] Test GUI: `python crop_disease_gui.py`
- [ ] Test API: `python -m api.main`
- [ ] Test CLI: `python -m src.predict_cli -i test_leaf_sample.jpg`
- [ ] Upload test image and verify results
- [ ] Explore API documentation at http://127.0.0.1:8000/docs

**🎉 Ready to detect crop diseases with AI!**
