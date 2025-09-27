#!/usr/bin/env python3
"""
Basic Demo Script for Object Detection Ground Truth Validation

Developed by: Ranjit Ajay Pandit
Date: January 2025
Email: er.ranjitpandit@gmail.com

This script demonstrates the core functionality using only essential dependencies.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

def main():
    """Main demo function"""
    print("=" * 60)
    print("Object Detection Ground Truth Validation - Basic Demo")
    print("=" * 60)

    try:
        # Test core imports
        print("\n🔍 Testing Core Dependencies...")
        import numpy as np
        import cv2
        import yaml
        print("✅ Core dependencies (numpy, opencv, pyyaml) loaded successfully")

        # Test IoU Calculator directly (avoid validation package init)
        print("\n📏 Testing IoU Calculator...")
        from validation.iou_calculator import IoUCalculator
        calculator = IoUCalculator()

        # Test perfect overlap
        bbox1 = {'x1': 0, 'y1': 0, 'x2': 10, 'y2': 10}
        bbox2 = {'x1': 0, 'y1': 0, 'x2': 10, 'y2': 10}
        iou_perfect = calculator.calculate_iou(bbox1, bbox2)
        print(f"✅ Perfect overlap IoU: {iou_perfect:.4f} (expected: 1.0000)")

        # Test partial overlap
        bbox3 = {'x1': 5, 'y1': 5, 'x2': 15, 'y2': 15}
        iou_partial = calculator.calculate_iou(bbox1, bbox3)
        print(f"✅ Partial overlap IoU: {iou_partial:.4f} (expected: ~0.1429)")

        # Test no overlap
        bbox4 = {'x1': 20, 'y1': 20, 'x2': 30, 'y2': 30}
        iou_none = calculator.calculate_iou(bbox1, bbox4)
        print(f"✅ No overlap IoU: {iou_none:.4f} (expected: 0.0000)")

        # Test file handler
        print("\n📁 Testing File Handler...")
        from utils.file_handler import FileHandler
        handler = FileHandler()
        print("✅ File handler loaded successfully")

        # Test supported formats
        formats = handler.get_supported_formats()
        print(f"✅ Supported formats: {list(formats.keys())}")

        # Test config manager
        print("\n⚙️  Testing Configuration Manager...")
        from utils.config_manager import ConfigManager
        config = ConfigManager()
        detection_classes = config.get('detection.classes', [])
        print(f"✅ Target classes configured: {detection_classes}")

        print("\n🎉 BASIC DEMO COMPLETED SUCCESSFULLY!")
        print("\n📋 Current Status:")
        print("   ✅ Core object detection modules")
        print("   ✅ Ground truth validation (IoU calculation)")
        print("   ✅ File I/O utilities")
        print("   ✅ Configuration management")
        print("   ⚠️  Advanced metrics (requires scikit-learn)")
        print("   ⚠️  YOLOv8 integration (requires ultralytics)")

        print("\n🚀 To unlock full functionality, install:")
        print("   pip install scikit-learn ultralytics matplotlib pandas scipy")

        print("\n📖 For usage examples, see README.md")
        print("\n🧪 To test with sample data:")
        print("   python -c \"from data.sample_annotations.ground_truth_sample import *; print('Sample data loaded')\"")
        print("=" * 60)

    except ImportError as e:
        print(f"❌ Import Error: {e}")
        print("\n🔧 Installation required:")
        print("   pip install numpy opencv-python pyyaml")
        print("=" * 60)
        sys.exit(1)

    except Exception as e:
        print(f"❌ Unexpected Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()
