"""
File Handler Module

Developed by: Ranjit Ajay Pandit
Date: January 2025
Email: er.ranjitpandit@gmail.com

This module provides utilities for handling various file formats and input/output operations
for object detection and validation tasks.
"""

import cv2
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Union, Tuple, Optional, Any
import numpy as np

# Optional imports
try:
    import pandas as pd
    PANDAS_AVAILABLE = True
except ImportError:
    PANDAS_AVAILABLE = False

try:
    from loguru import logger
    LOGURU_AVAILABLE = True
except ImportError:
    LOGURU_AVAILABLE = False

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


class FileHandler:
    """
    Handle various file formats for object detection and validation
    """
    
    def __init__(self):
        """Initialize FileHandler"""
        _log_info("FileHandler initialized")
    
    def load_image(self, image_path: str) -> Tuple[np.ndarray, Tuple[int, int, int]]:
        """
        Load an image from file
        
        Args:
            image_path: Path to image file
            
        Returns:
            Tuple of (image_array, image_shape)
        """
        try:
            image = cv2.imread(image_path)
            if image is None:
                raise ValueError(f"Could not load image: {image_path}")
            
            return image, image.shape
        except Exception as e:
            logger.error(f"Error loading image {image_path}: {str(e)}")
            raise
    
    def save_image(self, image: np.ndarray, output_path: str) -> None:
        """
        Save image to file
        
        Args:
            image: Image array
            output_path: Output path
        """
        try:
            # Create output directory if it doesn't exist
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(output_path, image)
            logger.info(f"Image saved to: {output_path}")
        except Exception as e:
            logger.error(f"Error saving image to {output_path}: {str(e)}")
            raise
    
    def load_video_properties(self, video_path: str) -> Dict[str, Any]:
        """
        Get video properties without loading the entire video
        
        Args:
            video_path: Path to video file
            
        Returns:
            Dictionary containing video properties
        """
        try:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                raise ValueError(f"Could not open video: {video_path}")
            
            properties = {
                'fps': int(cap.get(cv2.CAP_PROP_FPS)),
                'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                'total_frames': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
                'duration': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) / int(cap.get(cv2.CAP_PROP_FPS)),
                'fourcc': int(cap.get(cv2.CAP_PROP_FOURCC))
            }
            
            cap.release()
            return properties
            
        except Exception as e:
            logger.error(f"Error getting video properties for {video_path}: {str(e)}")
            raise
    
    def load_json(self, json_path: str) -> Union[Dict, List]:
        """
        Load JSON file
        
        Args:
            json_path: Path to JSON file
            
        Returns:
            JSON data as dict or list
        """
        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            logger.info(f"JSON loaded from: {json_path}")
            return data
        except Exception as e:
            logger.error(f"Error loading JSON from {json_path}: {str(e)}")
            raise
    
    def save_json(self, data: Union[Dict, List], json_path: str, indent: int = 2) -> None:
        """
        Save data to JSON file
        
        Args:
            data: Data to save
            json_path: Output path
            indent: JSON indentation
        """
        try:
            Path(json_path).parent.mkdir(parents=True, exist_ok=True)
            with open(json_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=indent, ensure_ascii=False)
            logger.info(f"JSON saved to: {json_path}")
        except Exception as e:
            logger.error(f"Error saving JSON to {json_path}: {str(e)}")
            raise
    
    def load_coco_annotations(self, coco_path: str) -> Dict[str, List[Dict]]:
        """
        Load COCO format annotations
        
        Args:
            coco_path: Path to COCO JSON file
            
        Returns:
            Dictionary mapping image IDs to annotation lists
        """
        try:
            coco_data = self.load_json(coco_path)
            
            # Create mapping from image_id to annotations
            annotations_by_image = {}
            
            for annotation in coco_data.get('annotations', []):
                image_id = str(annotation['image_id'])
                if image_id not in annotations_by_image:
                    annotations_by_image[image_id] = []
                
                # Convert COCO bbox format [x, y, width, height] to [x1, y1, x2, y2]
                bbox = annotation['bbox']
                x1, y1, x2, y2 = bbox[0], bbox[1], bbox[0] + bbox[2], bbox[1] + bbox[3]
                
                # Get category name
                category_id = annotation['category_id']
                category_name = self._get_coco_category_name(coco_data, category_id)
                
                annotations_by_image[image_id].append({
                    'id': annotation['id'],
                    'class_id': category_id,
                    'class_name': category_name,
                    'bbox': {
                        'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2,
                        'width': bbox[2], 'height': bbox[3]
                    },
                    'area': annotation.get('area', bbox[2] * bbox[3]),
                    'iscrowd': annotation.get('iscrowd', 0)
                })
            
            logger.info(f"Loaded COCO annotations for {len(annotations_by_image)} images")
            return annotations_by_image
            
        except Exception as e:
            logger.error(f"Error loading COCO annotations from {coco_path}: {str(e)}")
            raise
    
    def load_yolo_annotations(self, yolo_dir: str, image_names: List[str] = None) -> Dict[str, List[Dict]]:
        """
        Load YOLO format annotations (.txt files)
        
        Args:
            yolo_dir: Directory containing YOLO .txt files
            image_names: List of image names (without extension) to load
            
        Returns:
            Dictionary mapping image names to annotation lists
        """
        try:
            yolo_path = Path(yolo_dir)
            annotations_by_image = {}
            
            # Target classes mapping (reverse of detector mapping)
            target_classes = {
                0: "person",      # Person
                1: "bicycle",     # Bicycle  
                2: "car",         # Car
                3: "motorcycle",  # Motorcycle
                5: "bus",         # Bus
                7: "truck"        # Truck
            }
            
            txt_files = list(yolo_path.glob('*.txt'))
            
            for txt_file in txt_files:
                image_name = txt_file.stem
                
                # Skip if specific image names provided and not in list
                if image_names and image_name not in image_names:
                    continue
                
                annotations = []
                with open(txt_file, 'r') as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) >= 5:
                            class_id = int(parts[0])
                            
                            # Only include target classes
                            if class_id in target_classes:
                                # YOLO format: class_id center_x center_y width height (normalized)
                                center_x, center_y, width, height = map(float, parts[1:5])
                                
                                # Convert normalized YOLO to absolute coordinates (assuming 1x1 image)
                                # These will need to be scaled by actual image dimensions later
                                annotations.append({
                                    'class_id': class_id,
                                    'class_name': target_classes[class_id],
                                    'bbox_normalized': {
                                        'center_x': center_x,
                                        'center_y': center_y,
                                        'width': width,
                                        'height': height
                                    }
                                })
                
                if annotations:
                    annotations_by_image[image_name] = annotations
            
            logger.info(f"Loaded YOLO annotations for {len(annotations_by_image)} images")
            return annotations_by_image
            
        except Exception as e:
            logger.error(f"Error loading YOLO annotations from {yolo_dir}: {str(e)}")
            raise
    
    def load_pascal_voc_annotations(self, voc_dir: str) -> Dict[str, List[Dict]]:
        """
        Load Pascal VOC format annotations (.xml files)
        
        Args:
            voc_dir: Directory containing Pascal VOC .xml files
            
        Returns:
            Dictionary mapping image names to annotation lists
        """
        try:
            voc_path = Path(voc_dir)
            annotations_by_image = {}
            
            xml_files = list(voc_path.glob('*.xml'))
            
            for xml_file in xml_files:
                image_name = xml_file.stem
                
                tree = ET.parse(xml_file)
                root = tree.getroot()
                
                # Get image size
                size = root.find('size')
                if size is None:
                    continue
                    
                width = int(size.find('width').text)
                height = int(size.find('height').text)
                
                annotations = []
                for obj in root.findall('object'):
                    class_name = obj.find('name').text
                    
                    # Check if class is in our target classes
                    target_classes = ['person', 'car', 'motorcycle', 'bus', 'truck', 'bicycle']
                    if class_name.lower() in target_classes:
                        bndbox = obj.find('bndbox')
                        x1 = float(bndbox.find('xmin').text)
                        y1 = float(bndbox.find('ymin').text)
                        x2 = float(bndbox.find('xmax').text)
                        y2 = float(bndbox.find('ymax').text)
                        
                        annotations.append({
                            'class_name': class_name.lower(),
                            'bbox': {
                                'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2,
                                'width': x2 - x1, 'height': y2 - y1
                            }
                        })
                
                if annotations:
                    annotations_by_image[image_name] = annotations
            
            logger.info(f"Loaded Pascal VOC annotations for {len(annotations_by_image)} images")
            return annotations_by_image
            
        except Exception as e:
            logger.error(f"Error loading Pascal VOC annotations from {voc_dir}: {str(e)}")
            raise
    
    def save_detections_json(self, detections: Dict, output_path: str) -> None:
        """
        Save detection results in standardized JSON format
        
        Args:
            detections: Detection results dictionary
            output_path: Output path
        """
        try:
            # Convert numpy types to native Python types
            def convert_numpy(obj):
                if isinstance(obj, np.ndarray):
                    return obj.tolist()
                elif isinstance(obj, np.integer):
                    return int(obj)
                elif isinstance(obj, np.floating):
                    return float(obj)
                elif isinstance(obj, dict):
                    return {key: convert_numpy(value) for key, value in obj.items()}
                elif isinstance(obj, list):
                    return [convert_numpy(item) for item in obj]
                else:
                    return obj
            
            converted_detections = convert_numpy(detections)
            self.save_json(converted_detections, output_path)
            
        except Exception as e:
            logger.error(f"Error saving detections to {output_path}: {str(e)}")
            raise
    
    def save_validation_results_csv(self, results: Dict, output_path: str) -> None:
        """
        Save validation results as CSV
        
        Args:
            results: Validation results dictionary
            output_path: Output path
        """
        try:
            # Flatten nested results for CSV
            rows = []
            
            for image_id, image_results in results.get('per_image_results', {}).items():
                for threshold_key, threshold_results in image_results.get('per_threshold_results', {}).items():
                    row = {
                        'image_id': image_id,
                        'iou_threshold': threshold_results.get('iou_threshold', 0.5),
                        'precision': threshold_results.get('precision', 0.0),
                        'recall': threshold_results.get('recall', 0.0),
                        'f1_score': threshold_results.get('f1_score', 0.0),
                        'average_precision': threshold_results.get('average_precision', 0.0),
                        'true_positives': threshold_results.get('true_positives', 0),
                        'false_positives': threshold_results.get('false_positives', 0),
                        'false_negatives': threshold_results.get('false_negatives', 0)
                    }
                    rows.append(row)
            
            if rows:
                df = pd.DataFrame(rows)
                Path(output_path).parent.mkdir(parents=True, exist_ok=True)
                df.to_csv(output_path, index=False)
                logger.info(f"Validation results saved to CSV: {output_path}")
            
        except Exception as e:
            logger.error(f"Error saving validation results to CSV {output_path}: {str(e)}")
            raise
    
    def _get_coco_category_name(self, coco_data: Dict, category_id: int) -> str:
        """
        Get category name from COCO categories
        
        Args:
            coco_data: COCO data dictionary
            category_id: Category ID
            
        Returns:
            Category name
        """
        categories = coco_data.get('categories', [])
        for category in categories:
            if category['id'] == category_id:
                return category['name']
        return f"category_{category_id}"
    
    def get_supported_formats(self) -> Dict[str, List[str]]:
        """
        Get supported input/output formats
        
        Returns:
            Dictionary of supported formats by category
        """
        return {
            'image': ['jpg', 'jpeg', 'png', 'bmp', 'tiff', 'tif'],
            'video': ['mp4', 'avi', 'mov', 'wmv', 'mkv'],
            'annotation': ['json', 'txt', 'xml'],
            'output': ['json', 'csv', 'txt']
        }
