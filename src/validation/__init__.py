"""
Ground Truth Validation Module

This module provides comprehensive validation functionality for object detection
results against ground truth annotations.
"""

# Optional imports to avoid hard dependencies
try:
    from .validator import GroundTruthValidator
    VALIDATOR_AVAILABLE = True
except ImportError:
    VALIDATOR_AVAILABLE = False

try:
    from .metrics import MetricsCalculator
    METRICS_AVAILABLE = True
except ImportError:
    METRICS_AVAILABLE = False

from .iou_calculator import IoUCalculator

__all__ = ["IoUCalculator"]

if VALIDATOR_AVAILABLE:
    __all__.append("GroundTruthValidator")

if METRICS_AVAILABLE:
    __all__.append("MetricsCalculator")
