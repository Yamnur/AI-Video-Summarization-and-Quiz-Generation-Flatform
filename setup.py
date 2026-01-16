#!/usr/bin/env python3
"""
Setup script for AI Video Notes Quiz app.
This script ensures all dependencies and NLTK data are properly installed.
"""

import subprocess
import sys
import nltk
import os

def install_requirements():
    """Install required packages"""
    print("Installing required packages...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✓ Requirements installed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ Failed to install requirements: {e}")
        return False

def download_nltk_data():
    """Download required NLTK data"""
    print("Downloading NLTK data...")
    try:
        nltk.download('punkt', quiet=True)
        nltk.download('punkt_tab', quiet=True)
        nltk.download('stopwords', quiet=True)
        nltk.download('averaged_perceptron_tagger', quiet=True)
        print("✓ NLTK data downloaded successfully!")
        return True
    except Exception as e:
        print(f"✗ Failed to download NLTK data: {e}")
        return False

def create_directories():
    """Create necessary directories"""
    print("Creating directories...")
    try:
        directories = ['uploads', 'outputs']
        for directory in directories:
            os.makedirs(directory, exist_ok=True)
        print("✓ Directories created successfully!")
        return True
    except Exception as e:
        print(f"✗ Failed to create directories: {e}")
        return False

def test_imports():
    """Test if all required modules can be imported"""
    print("Testing imports...")
    try:
        import flask
        import yt_dlp
        import faster_whisper
        import torch
        import transformers
        import sklearn
        import numpy
        from nltk.tokenize import sent_tokenize
        from nltk.corpus import stopwords
        print("✓ All imports successful!")
        return True
    except ImportError as e:
        print(f"✗ Import failed: {e}")
        return False

def main():
    """Run setup"""
    print("Setting up AI Video Notes Quiz app...\n")
    
    success_count = 0
    total_steps = 4
    
    if install_requirements():
        success_count += 1
    
    if download_nltk_data():
        success_count += 1
    
    if create_directories():
        success_count += 1
    
    if test_imports():
        success_count += 1
    
    print(f"\n{'='*50}")
    print(f"Setup Results: {success_count}/{total_steps} steps completed successfully")
    
    if success_count == total_steps:
        print("✓ Setup completed successfully! You can now run the app with: python app.py")
    else:
        print("✗ Setup incomplete. Please check the error messages above.")
    
    return success_count == total_steps

if __name__ == "__main__":
    main()
