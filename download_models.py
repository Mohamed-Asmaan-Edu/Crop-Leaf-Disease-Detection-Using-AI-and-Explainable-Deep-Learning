"""
Download trained model files from GitHub repository
This script helps download the actual model files (not Git LFS pointers)
"""

import requests
import os
from pathlib import Path

def download_file(url, destination):
    """Download a file with progress indication"""
    print(f"Downloading to {destination}...")
    
    response = requests.get(url, stream=True)
    total_size = int(response.headers.get('content-length', 0))
    
    if total_size == 0:
        print("Warning: Could not determine file size")
    
    downloaded = 0
    chunk_size = 8192
    
    os.makedirs(os.path.dirname(destination), exist_ok=True)
    
    with open(destination, 'wb') as f:
        for chunk in response.iter_content(chunk_size=chunk_size):
            if chunk:
                f.write(chunk)
                downloaded += len(chunk)
                if total_size > 0:
                    progress = (downloaded / total_size) * 100
                    print(f"\rProgress: {progress:.1f}% ({downloaded}/{total_size} bytes)", end='')
    
    print(f"\n[SUCCESS] Downloaded successfully: {destination}")
    print(f"   File size: {os.path.getsize(destination):,} bytes\n")

def main():
    """Main download function"""
    print("="*70)
    print("Crop Disease Detection - Model Downloader")
    print("="*70)
    print()
    
    # GitHub repository raw file URLs
    # Note: Replace with actual URLs if models are hosted elsewhere
    base_url = "https://github.com/vivek12coder/AiCropDiseasesDetection/raw/main/models/"
    
    models = {
        'crop_disease_v3_model.pth': base_url + 'crop_disease_v3_model.pth',
        'crop_disease_v2_model.pth': base_url + 'crop_disease_v2_model.pth',
    }
    
    print("WARNING - IMPORTANT INFORMATION:")
    print("="*70)
    print("The model files are stored using Git LFS (Large File Storage).")
    print("This script will attempt to download them from the GitHub repository.")
    print()
    print("If downloads fail, you have two options:")
    print()
    print("Option 1: Use Git LFS (Recommended)")
    print("  1. Install Git LFS: https://git-lfs.github.com/")
    print("  2. Re-clone the repository:")
    print("     git clone https://github.com/vivek12coder/AiCropDiseasesDetection.git")
    print()
    print("Option 2: Manual Download")
    print("  1. Visit: https://github.com/vivek12coder/AiCropDiseasesDetection")
    print("  2. Navigate to models/ folder")
    print("  3. Click on each .pth file and download")
    print("  4. Place files in the 'models/' directory")
    print()
    print("Option 3: Train Your Own Model")
    print("  Run: python -m src.train")
    print("  (This will take several hours with GPU, longer with CPU)")
    print("="*70)
    print()
    
    proceed = input("Do you want to attempt downloading? (y/n): ").lower().strip()
    
    if proceed != 'y':
        print("Download cancelled. Please follow the manual instructions above.")
        return
    
    print("\nAttempting to download model files...")
    print("This may take several minutes (each file is ~100 MB)...")
    print()
    
    for filename, url in models.items():
        destination = os.path.join('models', filename)
        
        # Check if file already exists and is not a Git LFS pointer
        if os.path.exists(destination):
            file_size = os.path.getsize(destination)
            if file_size > 1024:  # Larger than 1KB, probably a real model
                print(f"[OK] {filename} already exists ({file_size:,} bytes), skipping...")
                continue
            else:
                print(f"[WARNING] {filename} is a Git LFS pointer ({file_size} bytes), replacing...")
        
        try:
            download_file(url, destination)
        except Exception as e:
            print(f"[ERROR] Error downloading {filename}: {e}")
            print(f"   Please download manually from: {url}")
            print()
    
    print("="*70)
    print("Download process complete!")
    print("="*70)
    print()
    print("Next steps:")
    print("1. Verify model files in 'models/' directory are ~100 MB each")
    print("2. Run the application: python crop_disease_gui.py")
    print("3. If issues persist, try re-cloning with Git LFS")
    print()

if __name__ == "__main__":
    main()

