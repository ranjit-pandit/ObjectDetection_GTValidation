"""
Object Detection Ground Truth Validation Package
"""

__version__ = "1.0.0"
__author__ = "Computer Vision Engineer"
__email__ = "cv.engineer@example.com"

from .detection import ObjectDetector
from .validation import GroundTruthValidator
from .utils import ConfigManager, FileHandler

__all__ = [
    "ObjectDetector",
    "GroundTruthValidator", 
    "ConfigManager",
    "FileHandler"
]
