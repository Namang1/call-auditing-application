#!/usr/bin/env python3
"""
Setup script for OpenAI Diarize project

This script helps users set up the project environment and dependencies.
"""

import os
import subprocess
import sys
from pathlib import Path

def run_command(command, description):
    """Run a command and handle errors"""
    print(f"🔄 {description}...")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} completed")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed: {e}")
        if e.stdout:
            print(f"stdout: {e.stdout}")
        if e.stderr:
            print(f"stderr: {e.stderr}")
        return False

def check_python_version():
    """Check if Python version is compatible"""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 11):
        print(f"❌ Python 3.11 or higher is required. Current version: {version.major}.{version.minor}")
        return False
    print(f"✅ Python version {version.major}.{version.minor} is compatible")
    return True

def check_ffmpeg():
    """Check if FFmpeg is installed"""
    try:
        result = subprocess.run(['ffmpeg', '-version'], capture_output=True, text=True)
        print("✅ FFmpeg is installed")
        return True
    except FileNotFoundError:
        print("❌ FFmpeg not found. Please install FFmpeg:")
        print("  - Windows: Download from https://ffmpeg.org/download.html")
        print("  - macOS: brew install ffmpeg")
        print("  - Ubuntu/Debian: sudo apt install ffmpeg")
        return False

def setup_environment():
    """Set up environment file"""
    env_example = Path(".env.example")
    env_file = Path(".env")
    
    if not env_file.exists() and env_example.exists():
        print("🔧 Setting up environment file...")
        env_file.write_text(env_example.read_text())
        print("✅ Created .env file from template")
        print("⚠️  Please edit .env and add your API keys:")
        print("   - OPENAI_API_KEY")
        print("   - HUGGINGFACE_API_KEY")
    else:
        print("ℹ️  Environment file already exists or template not found")

def install_dependencies(method="pip"):
    """Install project dependencies"""
    if method == "poetry":
        # Install OpenAI pipeline dependencies
        print("🔧 Installing OpenAI pipeline dependencies with Poetry...")
        os.chdir("openai")
        if not run_command("poetry install", "OpenAI pipeline Poetry install"):
            return False
        os.chdir("..")
        
        # Install PyAnnote pipeline dependencies
        print("🔧 Installing PyAnnote pipeline dependencies with Poetry...")
        os.chdir("pyannote")
        if not run_command("poetry install", "PyAnnote pipeline Poetry install"):
            return False
        os.chdir("..")
        
    else:  # pip method
        print("🔧 Installing dependencies with pip...")
        if not run_command("pip install -r requirements.txt", "pip install"):
            return False
    
    return True

def create_directories():
    """Create necessary directories"""
    directories = [
        "data/audio",
        "data/video", 
        "output/openai",
        "output/pyannote"
    ]
    
    for dir_path in directories:
        Path(dir_path).mkdir(parents=True, exist_ok=True)
    
    print("✅ Created project directories")

def main():
    """Main setup function"""
    print("🚀 OpenAI Diarize Project Setup")
    print("=" * 40)
    
    # Check prerequisites
    if not check_python_version():
        sys.exit(1)
    
    if not check_ffmpeg():
        print("⚠️  FFmpeg is required but not found. Please install it before proceeding.")
        # Continue setup but warn user
    
    # Setup environment
    setup_environment()
    
    # Create directories
    create_directories()
    
    # Ask user for installation method
    print("\n📦 Dependency Installation")
    print("Choose installation method:")
    print("1. pip (recommended for most users)")
    print("2. Poetry (for development)")
    
    choice = input("Enter choice (1 or 2): ").strip()
    
    if choice == "2":
        # Check if Poetry is installed
        try:
            subprocess.run(['poetry', '--version'], capture_output=True, check=True)
            install_dependencies("poetry")
        except (FileNotFoundError, subprocess.CalledProcessError):
            print("❌ Poetry not found. Install Poetry first or use pip method.")
            install_dependencies("pip")
    else:
        install_dependencies("pip")
    
    print("\n✅ Setup complete!")
    print("\n📋 Next steps:")
    print("1. Edit .env file and add your API keys")
    print("2. Place your audio/video files in the data/ directory")
    print("3. Run the pipelines:")
    print("   OpenAI: python openai/openai_pipeline.py --input data/your-file.mp4")
    print("   PyAnnote: python pyannote/diarize.py --input data/your-file.mp4")
    print("            python pyannote/transcribe.py")

if __name__ == "__main__":
    main()