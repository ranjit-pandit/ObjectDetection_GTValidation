"""
Object Detection Module

This module provides YOLOv8-based object detection functionality
for the specified object classes.
"""

from .detector import ObjectDetector
from .yolo_model import YOLOModel
from .post_processor import PostProcessor

__all__ = [
    "ObjectDetector",
    "YOLOModel", 
    "PostProcessor"
]
