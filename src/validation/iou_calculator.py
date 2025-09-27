"""
IoU (Intersection over Union) Calculator Module

Developed by: Ranjit Ajay Pandit
Date: January 2025
Email: er.ranjitpandit@gmail.com

This module provides efficient IoU calculation for bounding boxes
in various formats and coordinate systems.
"""

import numpy as np
from typing import Dict, List, Tuple, Union

# Optional imports
try:
    from loguru import logger
    LOGURU_AVAILABLE = True
except ImportError:
    LOGURU_AVAILABLE = False

# Optional sklearn import for advanced metrics
try:
    from sklearn.metrics import average_precision_score
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

def _log_info(msg):
    """Simple logging function"""
    if LOGURU_AVAILABLE:
        logger.info(msg)
    else:
        print(f"[INFO] {msg}")

def _log_error(msg):
    """Simple error logging function"""
    if LOGURU_AVAILABLE:
        logger.error(msg)
    else:
        print(f"[ERROR] {msg}")

def _log_warning(msg):
    """Simple warning logging function"""
    if LOGURU_AVAILABLE:
        logger.warning(msg)
    else:
        print(f"[WARNING] {msg}")


class IoUCalculator:
    """
    Calculate Intersection over Union (IoU) between bounding boxes
    """
    
    def __init__(self):
        """Initialize IoUCalculator"""
        _log_info("IoUCalculator initialized")
        if not SKLEARN_AVAILABLE:
            _log_warning("scikit-learn not available. Some advanced metrics will be disabled.")
    
    def calculate_iou(self, bbox1: Dict[str, float], bbox2: Dict[str, float]) -> float:
        """
        Calculate IoU between two bounding boxes
        
        Args:
            bbox1: First bounding box with keys 'x1', 'y1', 'x2', 'y2'
            bbox2: Second bounding box with keys 'x1', 'y1', 'x2', 'y2'
            
        Returns:
            IoU value between 0 and 1
        """
        try:
            # Extract coordinates
            x1_1, y1_1, x2_1, y2_1 = bbox1['x1'], bbox1['y1'], bbox1['x2'], bbox1['y2']
            x1_2, y1_2, x2_2, y2_2 = bbox2['x1'], bbox2['y1'], bbox2['x2'], bbox2['y2']
            
            # Calculate intersection area
            x1_inter = max(x1_1, x1_2)
            y1_inter = max(y1_1, y1_2)
            x2_inter = min(x2_1, x2_2)
            y2_inter = min(y2_1, y2_2)
            
            # Check if there's no intersection
            if x1_inter >= x2_inter or y1_inter >= y2_inter:
                return 0.0
            
            intersection_area = (x2_inter - x1_inter) * (y2_inter - y1_inter)
            
            # Calculate union area
            bbox1_area = (x2_1 - x1_1) * (y2_1 - y1_1)
            bbox2_area = (x2_2 - x1_2) * (y2_2 - y1_2)
            union_area = bbox1_area + bbox2_area - intersection_area
            
            # Calculate IoU
            if union_area == 0:
                return 0.0
            
            iou = intersection_area / union_area
            return max(0.0, min(1.0, iou))  # Clamp to [0, 1]
            
        except KeyError as e:
            _log_error(f"Missing bbox coordinate: {e}")
            return 0.0
        except Exception as e:
            _log_error(f"Error calculating IoU: {str(e)}")
            return 0.0
    
    def calculate_iou_matrix(self, bboxes1: List[Dict[str, float]], bboxes2: List[Dict[str, float]]) -> np.ndarray:
        """
        Calculate IoU matrix between two sets of bounding boxes
        
        Args:
            bboxes1: List of first set of bounding boxes
            bboxes2: List of second set of bounding boxes
            
        Returns:
            IoU matrix of shape (len(bboxes1), len(bboxes2))
        """
        if not bboxes1 or not bboxes2:
            return np.zeros((len(bboxes1), len(bboxes2)))
        
        iou_matrix = np.zeros((len(bboxes1), len(bboxes2)))
        
        for i, bbox1 in enumerate(bboxes1):
            for j, bbox2 in enumerate(bboxes2):
                iou_matrix[i, j] = self.calculate_iou(bbox1, bbox2)
        
        return iou_matrix
    
    def calculate_giou(self, bbox1: Dict[str, float], bbox2: Dict[str, float]) -> float:
        """
        Calculate Generalized IoU (GIoU) between two bounding boxes
        
        GIoU = IoU - (C - U) / C, where C is the smallest enclosing convex object
        
        Args:
            bbox1: First bounding box
            bbox2: Second bounding box
            
        Returns:
            GIoU value between -1 and 1
        """
        # Calculate IoU
        iou = self.calculate_iou(bbox1, bbox2)
        
        # Calculate smallest enclosing box
        x1_1, y1_1, x2_1, y2_1 = bbox1['x1'], bbox1['y1'], bbox1['x2'], bbox1['y2']
        x1_2, y1_2, x2_2, y2_2 = bbox2['x1'], bbox2['y1'], bbox2['x2'], bbox2['y2']
        
        x1_c = min(x1_1, x1_2)
        y1_c = min(y1_1, y1_2)
        x2_c = max(x2_1, x2_2)
        y2_c = max(y2_1, y2_2)
        
        # Area of smallest enclosing box
        c_area = (x2_c - x1_c) * (y2_c - y1_c)
        
        if c_area == 0:
            return iou
        
        # Calculate union area
        bbox1_area = (x2_1 - x1_1) * (y2_1 - y1_1)
        bbox2_area = (x2_2 - x1_2) * (y2_2 - y1_2)
        
        # Calculate intersection area
        x1_inter = max(x1_1, x1_2)
        y1_inter = max(y1_1, y1_2)
        x2_inter = min(x2_1, x2_2)
        y2_inter = min(y2_1, y2_2)
        
        intersection_area = max(0, (x2_inter - x1_inter) * (y2_inter - y1_inter))
        union_area = bbox1_area + bbox2_area - intersection_area
        
        # Calculate GIoU
        giou = iou - (c_area - union_area) / c_area
        
        return max(-1.0, min(1.0, giou))  # Clamp to [-1, 1]
    
    def calculate_diou(self, bbox1: Dict[str, float], bbox2: Dict[str, float]) -> float:
        """
        Calculate Distance IoU (DIoU) between two bounding boxes
        
        DIoU = IoU - ρ²(b, b_gt) / c², where ρ is Euclidean distance and c is diagonal length
        
        Args:
            bbox1: First bounding box
            bbox2: Second bounding box
            
        Returns:
            DIoU value between -1 and 1
        """
        # Calculate IoU
        iou = self.calculate_iou(bbox1, bbox2)
        
        # Calculate centers
        center1_x = (bbox1['x1'] + bbox1['x2']) / 2
        center1_y = (bbox1['y1'] + bbox1['y2']) / 2
        center2_x = (bbox2['x1'] + bbox2['x2']) / 2
        center2_y = (bbox2['y1'] + bbox2['y2']) / 2
        
        # Calculate Euclidean distance between centers
        center_distance = np.sqrt((center1_x - center2_x) ** 2 + (center1_y - center2_y) ** 2)
        
        # Calculate diagonal length of smallest enclosing box
        x1_1, y1_1, x2_1, y2_1 = bbox1['x1'], bbox1['y1'], bbox1['x2'], bbox1['y2']
        x1_2, y1_2, x2_2, y2_2 = bbox2['x1'], bbox2['y1'], bbox2['x2'], bbox2['y2']
        
        x1_c = min(x1_1, x1_2)
        y1_c = min(y1_1, y1_2)
        x2_c = max(x2_1, x2_2)
        y2_c = max(y2_1, y2_2)
        
        diagonal_length = np.sqrt((x2_c - x1_c) ** 2 + (y2_c - y1_c) ** 2)
        
        if diagonal_length == 0:
            return iou
        
        # Calculate DIoU
        diou = iou - (center_distance ** 2) / (diagonal_length ** 2)
        
        return max(-1.0, min(1.0, diou))  # Clamp to [-1, 1]
    
    def calculate_ciou(self, bbox1: Dict[str, float], bbox2: Dict[str, float]) -> float:
        """
        Calculate Complete IoU (CIoU) between two bounding boxes
        
        CIoU = DIoU - α * v, where v measures aspect ratio consistency
        
        Args:
            bbox1: First bounding box
            bbox2: Second bounding box
            
        Returns:
            CIoU value between -1 and 1
        """
        # Calculate DIoU
        diou = self.calculate_diou(bbox1, bbox2)
        
        # Calculate aspect ratio consistency
        w1 = bbox1['x2'] - bbox1['x1']
        h1 = bbox1['y2'] - bbox1['y1']
        w2 = bbox2['x2'] - bbox2['x1']
        h2 = bbox2['y2'] - bbox2['y1']
        
        # Avoid division by zero
        if w1 == 0 or h1 == 0 or w2 == 0 or h2 == 0:
            return diou
        
        # Calculate aspect ratios
        aspect_ratio1 = w1 / h1
        aspect_ratio2 = w2 / h2
        
        # Calculate v (aspect ratio consistency)
        v = 4 / (np.pi ** 2) * (np.arctan(aspect_ratio1) - np.arctan(aspect_ratio2)) ** 2
        
        # Calculate α
        alpha = v / (1 - diou + v)
        
        # Calculate CIoU
        ciou = diou - alpha * v
        
        return max(-1.0, min(1.0, ciou))  # Clamp to [-1, 1]
    
    def bbox_from_center_wh(self, center_x: float, center_y: float, width: float, height: float) -> Dict[str, float]:
        """
        Convert center-width-height format to x1-y1-x2-y2 format
        
        Args:
            center_x: Center x coordinate
            center_y: Center y coordinate
            width: Box width
            height: Box height
            
        Returns:
            Bounding box in x1-y1-x2-y2 format
        """
        x1 = center_x - width / 2
        y1 = center_y - height / 2
        x2 = center_x + width / 2
        y2 = center_y + height / 2
        
        return {'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2}
    
    def bbox_to_center_wh(self, bbox: Dict[str, float]) -> Tuple[float, float, float, float]:
        """
        Convert x1-y1-x2-y2 format to center-width-height format
        
        Args:
            bbox: Bounding box in x1-y1-x2-y2 format
            
        Returns:
            Tuple of (center_x, center_y, width, height)
        """
        center_x = (bbox['x1'] + bbox['x2']) / 2
        center_y = (bbox['y1'] + bbox['y2']) / 2
        width = bbox['x2'] - bbox['x1']
        height = bbox['y2'] - bbox['y1']
        
        return center_x, center_y, width, height
    
    def normalize_bbox(self, bbox: Dict[str, float], image_width: int, image_height: int) -> Dict[str, float]:
        """
        Normalize bounding box coordinates to [0, 1] range
        
        Args:
            bbox: Bounding box in absolute coordinates
            image_width: Image width in pixels
            image_height: Image height in pixels
            
        Returns:
            Normalized bounding box
        """
        return {
            'x1': bbox['x1'] / image_width,
            'y1': bbox['y1'] / image_height,
            'x2': bbox['x2'] / image_width,
            'y2': bbox['y2'] / image_height
        }
    
    def denormalize_bbox(self, bbox: Dict[str, float], image_width: int, image_height: int) -> Dict[str, float]:
        """
        Denormalize bounding box coordinates from [0, 1] to absolute coordinates
        
        Args:
            bbox: Bounding box in normalized coordinates
            image_width: Image width in pixels
            image_height: Image height in pixels
            
        Returns:
            Denormalized bounding box
        """
        return {
            'x1': bbox['x1'] * image_width,
            'y1': bbox['y1'] * image_height,
            'x2': bbox['x2'] * image_width,
            'y2': bbox['y2'] * image_height
        }
    
    def get_iou_statistics(self, iou_values: List[float]) -> Dict[str, float]:
        """
        Calculate statistics for a list of IoU values
        
        Args:
            iou_values: List of IoU values
            
        Returns:
            Dictionary containing IoU statistics
        """
        if not iou_values:
            return {}
        
        iou_array = np.array(iou_values)
        
        return {
            'mean': np.mean(iou_array),
            'median': np.median(iou_array),
            'std': np.std(iou_array),
            'min': np.min(iou_array),
            'max': np.max(iou_array),
            '25th_percentile': np.percentile(iou_array, 25),
            '75th_percentile': np.percentile(iou_array, 75)
        }
