#!/usr/bin/env python3
"""
Test script for GPU acceleration in the OCR pipeline
"""

import time
from parse_clues import NonogramOCR

def test_gpu_performance():
    """Test performance comparison between GPU and CPU"""
    
    print("=== GPU Acceleration Test ===\n")
    
    # Create OCR instance with GPU enabled
    print("Initializing OCR with GPU support...")
    ocr = NonogramOCR(debug=False)
    
    print(f"GPU Available: {ocr.use_gpu}")
    print(f"Device: {ocr.device}")
    print(f"OpenCV GPU: {ocr.opencv_gpu}")
    
    if not ocr.use_gpu:
        print("\nWarning: GPU not available. Install PyTorch with CUDA:")
        print("pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118")
        
    if not ocr.opencv_gpu:
        print("\nWarning: OpenCV GPU not available. Install OpenCV with CUDA:")
        print("pip install opencv-contrib-python")
        
    # Test TrOCR GPU usage
    if ocr.use_gpu:
        print("\n=== Testing TrOCR GPU Acceleration ===")
        import torch
        print(f"PyTorch CUDA Version: {torch.version.cuda}")
        print(f"GPU Memory Before: {torch.cuda.memory_allocated()/1024/1024:.2f} MB")
        
        # Run OCR to test GPU usage
        try:
            start_time = time.time()
            row_clues, col_clues = ocr.run()
            end_time = time.time()
            
            print(f"GPU Memory After: {torch.cuda.memory_allocated()/1024/1024:.2f} MB")
            print(f"Processing time: {end_time - start_time:.2f} seconds")
            print(f"Total clues extracted: {len([c for r in row_clues for c in r]) + len([c for r in col_clues for c in r])}")
            
        except Exception as e:
            print(f"Error during GPU processing: {e}")
    else:
        print("\n=== CPU-Only Mode ===")
        try:
            start_time = time.time()
            row_clues, col_clues = ocr.run()
            end_time = time.time()
            
            print(f"Processing time: {end_time - start_time:.2f} seconds")
            print(f"Total clues extracted: {len([c for r in row_clues for c in r]) + len([c for r in col_clues for c in r])}")
            
        except Exception as e:
            print(f"Error during CPU processing: {e}")

def check_gpu_environment():
    """Check GPU environment and dependencies"""
    
    print("=== GPU Environment Check ===\n")
    
    # Check PyTorch GPU
    try:
        import torch
        print(f"PyTorch version: {torch.__version__}")
        print(f"CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"CUDA version: {torch.version.cuda}")
            print(f"GPU count: {torch.cuda.device_count()}")
            for i in range(torch.cuda.device_count()):
                print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
                props = torch.cuda.get_device_properties(i)
                print(f"  Memory: {props.total_memory / 1024**3:.1f} GB")
                print(f"  Compute capability: {props.major}.{props.minor}")
    except ImportError:
        print("PyTorch not installed")
    
    # Check OpenCV GPU
    print("\n--- OpenCV GPU Support ---")
    try:
        import cv2
        print(f"OpenCV version: {cv2.__version__}")
        try:
            count = cv2.cuda.getCudaEnabledDeviceCount()
            print(f"CUDA-enabled devices: {count}")
            if count > 0:
                print("OpenCV GPU acceleration available!")
            else:
                print("OpenCV compiled without CUDA support")
        except AttributeError:
            print("OpenCV not compiled with CUDA support")
    except ImportError:
        print("OpenCV not installed")
    
    # Check Transformers
    print("\n--- Transformers GPU Support ---")
    try:
        from transformers import __version__ as transformers_version
        print(f"Transformers version: {transformers_version}")
    except ImportError:
        print("Transformers not installed")

if __name__ == "__main__":
    check_gpu_environment()
    print("\n" + "="*60 + "\n")
    test_gpu_performance()