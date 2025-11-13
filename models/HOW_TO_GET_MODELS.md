# How to Get the Trained Model Files

## ⚠️ Problem: Git LFS Pointers Instead of Actual Models

If you see errors about model files or predictions are always wrong, it's because the `.pth` files in this directory are **Git LFS pointers** (only ~134 bytes each) instead of the actual trained models (~100 MB each).

## 🎯 Solution Options

### Option 1: Download with Git LFS (Recommended)

1. **Install Git LFS**
   ```bash
   # Download from: https://git-lfs.github.com/
   # Or install via package manager:
   
   # Windows (with Chocolatey)
   choco install git-lfs
   
   # macOS
   brew install git-lfs
   
   # Linux (Ubuntu/Debian)
   sudo apt-get install git-lfs
   ```

2. **Initialize Git LFS and Pull Files**
   ```bash
   git lfs install
   git lfs pull
   ```
   
   This will download the actual model files (~100 MB each).

### Option 2: Re-clone Repository with Git LFS

If you haven't already, install Git LFS first (see Option 1), then:

```bash
# Navigate to parent directory
cd ..

# Remove current folder
rm -rf AiCropDiseasesDetection

# Clone properly with Git LFS
git lfs clone https://github.com/vivek12coder/AiCropDiseasesDetection.git
cd AiCropDiseasesDetection
```

### Option 3: Manual Download from GitHub

1. Visit: https://github.com/vivek12coder/AiCropDiseasesDetection
2. Navigate to the `models/` folder
3. Click on each `.pth` file
4. Click "Download" button
5. Place the downloaded files in this `models/` directory

### Option 4: Use the Download Script

We've provided a helper script:

```bash
python download_models.py
```

Follow the prompts to attempt automatic download.

### Option 5: Train Your Own Model

If you have the dataset and time (several hours with GPU):

```bash
# Ensure dataset is in data/ folder
python -m src.train
```

This will create a new trained model in the `models/` directory.

## ✅ Verification

After getting the models, verify they're correct:

```bash
# Windows PowerShell
Get-Item models\*.pth | Select Name, Length

# macOS/Linux
ls -lh models/*.pth
```

**Expected output:**
- `crop_disease_v2_model.pth` - ~100-110 MB
- `crop_disease_v3_model.pth` - ~100-110 MB

**If files are only ~134 bytes, they're still Git LFS pointers!**

## 🚀 After Getting Models

Once you have the actual model files:

```bash
python crop_disease_gui.py
```

The application should now:
- ✅ Load the model successfully
- ✅ Make accurate predictions
- ✅ Generate Grad-CAM heatmaps correctly

## 📞 Still Having Issues?

1. Check the console output for specific error messages
2. Ensure Python dependencies are installed: `pip install -r requirements.txt`
3. Verify PyTorch is working: `python -c "import torch; print(torch.__version__)"`
4. Try using v2 model instead of v3 if one doesn't work

## 📚 Model Details

- **Architecture**: ResNet50 with transfer learning
- **Input Size**: 224x224 RGB images
- **Classes**: 15 disease classes (Pepper, Potato, Tomato)
- **Format**: PyTorch `.pth` checkpoint
- **Size**: ~100 MB each (105 million bytes)

