"""
Main Object Detection Module using YOLOv8

Developed by: Ranjit Ajay Pandit
Date: January 2025
Email: er.ranjitpandit@gmail.com

This module handles object detection for the following classes:
1. Person, 2. Car, 3. Bike, 4. Bus, 5. Truck, 6. Motorcycle, 7. Bicycle
"""

import cv2
import numpy as np
from pathlib import Path
from typing import List, Dict, Union, Tuple, Optional
from ultralytics import YOLO
import json
from loguru import logger

from ..utils.file_handler import FileHandler
from ..utils.config_manager import ConfigManager


class ObjectDetector:
    """
    YOLOv8-based object detector for specified classes
    """
    
    # Target classes mapping (COCO class IDs)
    TARGET_CLASSES = {
        0: "person",      # Person
        2: "car",         # Car  
        3: "motorcycle",  # Motorcycle
        5: "bus",         # Bus
        7: "truck",       # Truck
        1: "bicycle"      # Bicycle (using bicycle for bike)
    }
    
    def __init__(self, model_path: Optional[str] = None, config_path: Optional[str] = None):
        """
        Initialize the ObjectDetector
        
        Args:
            model_path: Path to YOLOv8 model weights
            config_path: Path to configuration file
        """
        self.config = ConfigManager(config_path) if config_path else ConfigManager()
        self.file_handler = FileHandler()
        
        # Initialize YOLO model
        model_path = model_path or self.config.get('model.path', 'yolov8n.pt')
        self.model = YOLO(model_path)
        
        # Detection parameters
        self.conf_threshold = self.config.get('detection.confidence_threshold', 0.5)
        self.iou_threshold = self.config.get('detection.iou_threshold', 0.45)
        
        logger.info(f"ObjectDetector initialized with model: {model_path}")
        logger.info(f"Target classes: {list(self.TARGET_CLASSES.values())}")
    
    def detect_image(self, image_path: str, output_path: Optional[str] = None) -> Dict:
        """
        Detect objects in a single image
        
        Args:
            image_path: Path to input image
            output_path: Path to save annotated image (optional)
            
        Returns:
            Dictionary containing detection results
        """
        try:
            # Load image
            image = cv2.imread(image_path)
            if image is None:
                raise ValueError(f"Could not load image: {image_path}")
            
            # Run detection
            results = self.model(image, conf=self.conf_threshold, iou=self.iou_threshold)
            
            # Process results
            detections = self._process_results(results[0], image.shape)
            
            # Save annotated image if output path provided
            if output_path:
                annotated_image = self._draw_detections(image.copy(), detections)
                cv2.imwrite(output_path, annotated_image)
                logger.info(f"Annotated image saved to: {output_path}")
            
            return {
                'image_path': image_path,
                'image_shape': image.shape,
                'detections': detections,
                'detection_count': len(detections)
            }
            
        except Exception as e:
            logger.error(f"Error detecting objects in image {image_path}: {str(e)}")
            raise
    
    def detect_video(self, video_path: str, output_path: Optional[str] = None) -> Dict:
        """
        Detect objects in a video file
        
        Args:
            video_path: Path to input video
            output_path: Path to save annotated video (optional)
            
        Returns:
            Dictionary containing detection results for all frames
        """
        try:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                raise ValueError(f"Could not open video: {video_path}")
            
            # Get video properties
            fps = int(cap.get(cv2.CAP_PROP_FPS))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            # Initialize video writer if output path provided
            writer = None
            if output_path:
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
            
            frame_results = []
            frame_count = 0
            
            logger.info(f"Processing video: {video_path} ({total_frames} frames)")
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Run detection on frame
                results = self.model(frame, conf=self.conf_threshold, iou=self.iou_threshold)
                detections = self._process_results(results[0], frame.shape)
                
                # Store frame results
                frame_results.append({
                    'frame_number': frame_count,
                    'timestamp': frame_count / fps,
                    'detections': detections
                })
                
                # Draw detections and write frame if output video requested
                if writer:
                    annotated_frame = self._draw_detections(frame.copy(), detections)
                    writer.write(annotated_frame)
                
                frame_count += 1
                
                # Log progress every 100 frames
                if frame_count % 100 == 0:
                    logger.info(f"Processed {frame_count}/{total_frames} frames")
            
            # Cleanup
            cap.release()
            if writer:
                writer.release()
                logger.info(f"Annotated video saved to: {output_path}")
            
            return {
                'video_path': video_path,
                'video_properties': {
                    'fps': fps,
                    'width': width,
                    'height': height,
                    'total_frames': total_frames,
                    'duration': total_frames / fps
                },
                'frame_results': frame_results,
                'total_detections': sum(len(f['detections']) for f in frame_results)
            }
            
        except Exception as e:
            logger.error(f"Error detecting objects in video {video_path}: {str(e)}")
            raise
    
    def detect_batch(self, input_dir: str, output_dir: str) -> Dict:
        """
        Detect objects in a batch of images/videos
        
        Args:
            input_dir: Directory containing input files
            output_dir: Directory to save results
            
        Returns:
            Dictionary containing batch processing results
        """
        input_path = Path(input_dir)
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Supported file extensions
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
        video_extensions = {'.mp4', '.avi', '.mov', '.wmv', '.mkv'}
        
        results = {
            'processed_files': [],
            'failed_files': [],
            'summary': {
                'total_files': 0,
                'successful': 0,
                'failed': 0,
                'total_detections': 0
            }
        }
        
        # Process all supported files
        for file_path in input_path.iterdir():
            if not file_path.is_file():
                continue
                
            file_ext = file_path.suffix.lower()
            results['summary']['total_files'] += 1
            
            try:
                if file_ext in image_extensions:
                    # Process image
                    output_file = output_path / f"{file_path.stem}_detected{file_ext}"
                    result = self.detect_image(str(file_path), str(output_file))
                    
                elif file_ext in video_extensions:
                    # Process video
                    output_file = output_path / f"{file_path.stem}_detected.mp4"
                    result = self.detect_video(str(file_path), str(output_file))
                    
                else:
                    logger.warning(f"Unsupported file format: {file_path}")
                    continue
                
                results['processed_files'].append(result)
                results['summary']['successful'] += 1
                
                # Count detections
                if 'detections' in result:
                    results['summary']['total_detections'] += result['detection_count']
                elif 'total_detections' in result:
                    results['summary']['total_detections'] += result['total_detections']
                
            except Exception as e:
                logger.error(f"Failed to process {file_path}: {str(e)}")
                results['failed_files'].append({
                    'file_path': str(file_path),
                    'error': str(e)
                })
                results['summary']['failed'] += 1
        
        # Save batch results
        results_file = output_path / 'batch_detection_results.json'
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2)
        
        logger.info(f"Batch processing complete. Results saved to: {results_file}")
        return results
    
    def _process_results(self, result, image_shape: Tuple[int, int, int]) -> List[Dict]:
        """
        Process YOLO detection results
        
        Args:
            result: YOLO result object
            image_shape: Shape of the input image (H, W, C)
            
        Returns:
            List of detection dictionaries
        """
        detections = []
        
        if result.boxes is not None:
            boxes = result.boxes.xyxy.cpu().numpy()  # x1, y1, x2, y2
            confidences = result.boxes.conf.cpu().numpy()
            class_ids = result.boxes.cls.cpu().numpy().astype(int)
            
            for i, (box, conf, cls_id) in enumerate(zip(boxes, confidences, class_ids)):
                # Only include target classes
                if cls_id in self.TARGET_CLASSES:
                    x1, y1, x2, y2 = box
                    
                    detection = {
                        'id': i,
                        'class_id': int(cls_id),
                        'class_name': self.TARGET_CLASSES[cls_id],
                        'confidence': float(conf),
                        'bbox': {
                            'x1': float(x1),
                            'y1': float(y1),
                            'x2': float(x2),
                            'y2': float(y2),
                            'width': float(x2 - x1),
                            'height': float(y2 - y1)
                        },
                        'bbox_normalized': {
                            'x1': float(x1 / image_shape[1]),
                            'y1': float(y1 / image_shape[0]),
                            'x2': float(x2 / image_shape[1]),
                            'y2': float(y2 / image_shape[0]),
                            'width': float((x2 - x1) / image_shape[1]),
                            'height': float((y2 - y1) / image_shape[0])
                        }
                    }
                    detections.append(detection)
        
        return detections
    
    def _draw_detections(self, image: np.ndarray, detections: List[Dict]) -> np.ndarray:
        """
        Draw detection bounding boxes on image
        
        Args:
            image: Input image
            detections: List of detection dictionaries
            
        Returns:
            Annotated image
        """
        # Class colors (BGR format)
        colors = {
            'person': (255, 0, 0),      # Blue
            'car': (0, 255, 0),         # Green
            'motorcycle': (0, 0, 255),  # Red
            'bus': (255, 255, 0),       # Cyan
            'truck': (255, 0, 255),     # Magenta
            'bicycle': (0, 255, 255)    # Yellow
        }
        
        for detection in detections:
            bbox = detection['bbox']
            class_name = detection['class_name']
            confidence = detection['confidence']
            
            # Get color for class
            color = colors.get(class_name, (128, 128, 128))
            
            # Draw bounding box
            cv2.rectangle(image, 
                         (int(bbox['x1']), int(bbox['y1'])), 
                         (int(bbox['x2']), int(bbox['y2'])), 
                         color, 2)
            
            # Draw label
            label = f"{class_name}: {confidence:.2f}"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
            
            cv2.rectangle(image,
                         (int(bbox['x1']), int(bbox['y1']) - label_size[1] - 10),
                         (int(bbox['x1']) + label_size[0], int(bbox['y1'])),
                         color, -1)
            
            cv2.putText(image, label,
                       (int(bbox['x1']), int(bbox['y1']) - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        
        return image


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Object Detection using YOLOv8")
    parser.add_argument("--input", required=True, help="Input file or directory path")
    parser.add_argument("--output", required=True, help="Output file or directory path")
    parser.add_argument("--model", help="Path to YOLOv8 model weights")
    parser.add_argument("--config", help="Path to configuration file")
    parser.add_argument("--batch", action="store_true", help="Process directory in batch mode")
    
    args = parser.parse_args()
    
    # Initialize detector
    detector = ObjectDetector(model_path=args.model, config_path=args.config)
    
    if args.batch:
        # Batch processing
        results = detector.detect_batch(args.input, args.output)
        print(f"Batch processing complete. Processed {results['summary']['successful']} files.")
    else:
        # Single file processing
        input_path = Path(args.input)
        if input_path.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}:
            results = detector.detect_image(args.input, args.output)
            print(f"Image processing complete. Found {results['detection_count']} objects.")
        else:
            results = detector.detect_video(args.input, args.output)
            print(f"Video processing complete. Found {results['total_detections']} objects across all frames.")
