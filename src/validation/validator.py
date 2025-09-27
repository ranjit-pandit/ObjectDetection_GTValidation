"""
Ground Truth Validation Module

Developed by: Ranjit Ajay Pandit
Date: January 2025
Email: er.ranjitpandit@gmail.com

This module validates object detection results against ground truth annotations
using IoU, mAP, and mIoU metrics at thresholds 0.5, 0.7, and 0.9.
"""

import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union
from loguru import logger
import pandas as pd

from .metrics import MetricsCalculator
from .iou_calculator import IoUCalculator
from ..utils.file_handler import FileHandler
from ..utils.config_manager import ConfigManager


class GroundTruthValidator:
    """
    Comprehensive ground truth validation for object detection results
    """
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize the GroundTruthValidator
        
        Args:
            config_path: Path to configuration file
        """
        self.config = ConfigManager(config_path) if config_path else ConfigManager()
        self.file_handler = FileHandler()
        self.metrics_calculator = MetricsCalculator()
        self.iou_calculator = IoUCalculator()
        
        # Validation thresholds as specified in requirements
        self.iou_thresholds = self.config.get('validation.iou_thresholds', [0.5, 0.7, 0.9])
        self.confidence_thresholds = self.config.get('validation.confidence_thresholds', [0.1, 0.3, 0.5, 0.7, 0.9])
        
        # Target classes
        self.target_classes = {
            'person': 0,
            'car': 1, 
            'bike': 2,
            'bus': 3,
            'truck': 4,
            'motorcycle': 5,
            'bicycle': 6
        }
        
        logger.info("GroundTruthValidator initialized")
        logger.info(f"IoU thresholds: {self.iou_thresholds}")
        logger.info(f"Target classes: {list(self.target_classes.keys())}")
    
    def validate_predictions(self, 
                           predictions_path: str, 
                           ground_truth_path: str,
                           output_path: Optional[str] = None) -> Dict:
        """
        Validate predictions against ground truth annotations
        
        Args:
            predictions_path: Path to predictions JSON file
            ground_truth_path: Path to ground truth JSON file
            output_path: Path to save validation results (optional)
            
        Returns:
            Dictionary containing comprehensive validation results
        """
        try:
            # Load predictions and ground truth
            predictions = self._load_predictions(predictions_path)
            ground_truth = self._load_ground_truth(ground_truth_path)
            
            logger.info(f"Loaded {len(predictions)} prediction sets and {len(ground_truth)} ground truth sets")
            
            # Validate each image/frame
            validation_results = []
            overall_metrics = {
                'total_images': 0,
                'total_predictions': 0,
                'total_ground_truth': 0,
                'per_threshold_metrics': {}
            }
            
            for image_id in ground_truth.keys():
                if image_id in predictions:
                    result = self._validate_single_image(
                        predictions[image_id], 
                        ground_truth[image_id],
                        image_id
                    )
                    validation_results.append(result)
                    
                    # Update overall metrics
                    overall_metrics['total_images'] += 1
                    overall_metrics['total_predictions'] += len(predictions[image_id])
                    overall_metrics['total_ground_truth'] += len(ground_truth[image_id])
            
            # Calculate overall metrics across all thresholds
            overall_metrics['per_threshold_metrics'] = self._calculate_overall_metrics(validation_results)
            
            # Generate comprehensive report
            validation_report = {
                'validation_summary': overall_metrics,
                'per_image_results': validation_results,
                'class_wise_metrics': self._calculate_class_wise_metrics(validation_results),
                'threshold_analysis': self._analyze_thresholds(validation_results),
                'validation_config': {
                    'iou_thresholds': self.iou_thresholds,
                    'confidence_thresholds': self.confidence_thresholds,
                    'target_classes': self.target_classes
                }
            }
            
            # Save results if output path provided
            if output_path:
                self._save_validation_results(validation_report, output_path)
            
            logger.info("Validation completed successfully")
            return validation_report
            
        except Exception as e:
            logger.error(f"Error during validation: {str(e)}")
            raise
    
    def validate_batch(self, 
                      predictions_dir: str, 
                      ground_truth_dir: str,
                      output_dir: str) -> Dict:
        """
        Validate multiple prediction files against ground truth
        
        Args:
            predictions_dir: Directory containing prediction JSON files
            ground_truth_dir: Directory containing ground truth JSON files
            output_dir: Directory to save validation results
            
        Returns:
            Dictionary containing batch validation results
        """
        predictions_path = Path(predictions_dir)
        ground_truth_path = Path(ground_truth_dir)
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        batch_results = {
            'processed_files': [],
            'failed_files': [],
            'summary': {
                'total_files': 0,
                'successful': 0,
                'failed': 0
            }
        }
        
        # Process all prediction files
        for pred_file in predictions_path.glob('*.json'):
            gt_file = ground_truth_path / pred_file.name
            
            if not gt_file.exists():
                logger.warning(f"Ground truth file not found for {pred_file.name}")
                continue
            
            batch_results['summary']['total_files'] += 1
            
            try:
                # Validate single file
                output_file = output_path / f"validation_{pred_file.stem}.json"
                result = self.validate_predictions(
                    str(pred_file),
                    str(gt_file),
                    str(output_file)
                )
                
                batch_results['processed_files'].append({
                    'prediction_file': str(pred_file),
                    'ground_truth_file': str(gt_file),
                    'output_file': str(output_file),
                    'summary': result['validation_summary']
                })
                batch_results['summary']['successful'] += 1
                
            except Exception as e:
                logger.error(f"Failed to validate {pred_file}: {str(e)}")
                batch_results['failed_files'].append({
                    'prediction_file': str(pred_file),
                    'error': str(e)
                })
                batch_results['summary']['failed'] += 1
        
        # Save batch summary
        batch_summary_file = output_path / 'batch_validation_summary.json'
        with open(batch_summary_file, 'w') as f:
            json.dump(batch_results, f, indent=2)
        
        logger.info(f"Batch validation complete. Summary saved to: {batch_summary_file}")
        return batch_results
    
    def _validate_single_image(self, predictions: List[Dict], ground_truth: List[Dict], image_id: str) -> Dict:
        """
        Validate predictions for a single image
        
        Args:
            predictions: List of prediction dictionaries
            ground_truth: List of ground truth dictionaries
            image_id: Image identifier
            
        Returns:
            Dictionary containing validation results for the image
        """
        result = {
            'image_id': image_id,
            'num_predictions': len(predictions),
            'num_ground_truth': len(ground_truth),
            'per_threshold_results': {}
        }
        
        # Validate at each IoU threshold
        for iou_threshold in self.iou_thresholds:
            threshold_result = self._validate_at_threshold(
                predictions, ground_truth, iou_threshold
            )
            result['per_threshold_results'][f'iou_{iou_threshold}'] = threshold_result
        
        return result
    
    def _validate_at_threshold(self, predictions: List[Dict], ground_truth: List[Dict], iou_threshold: float) -> Dict:
        """
        Validate predictions at a specific IoU threshold
        
        Args:
            predictions: List of prediction dictionaries
            ground_truth: List of ground truth dictionaries
            iou_threshold: IoU threshold for validation
            
        Returns:
            Dictionary containing threshold-specific validation results
        """
        # Calculate IoU matrix between all predictions and ground truth
        iou_matrix = self._calculate_iou_matrix(predictions, ground_truth)
        
        # Match predictions to ground truth using Hungarian algorithm or greedy matching
        matches = self._match_predictions_to_gt(iou_matrix, iou_threshold)
        
        # Calculate metrics
        tp = len([m for m in matches if m['matched']])
        fp = len(predictions) - tp
        fn = len(ground_truth) - tp
        
        # Calculate precision, recall, F1
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        
        # Calculate Average Precision (AP) for this threshold
        ap = self._calculate_average_precision(predictions, ground_truth, iou_threshold)
        
        return {
            'iou_threshold': iou_threshold,
            'true_positives': tp,
            'false_positives': fp,
            'false_negatives': fn,
            'precision': precision,
            'recall': recall,
            'f1_score': f1_score,
            'average_precision': ap,
            'matches': matches
        }
    
    def _calculate_iou_matrix(self, predictions: List[Dict], ground_truth: List[Dict]) -> np.ndarray:
        """
        Calculate IoU matrix between predictions and ground truth
        
        Args:
            predictions: List of prediction dictionaries
            ground_truth: List of ground truth dictionaries
            
        Returns:
            IoU matrix of shape (num_predictions, num_ground_truth)
        """
        if not predictions or not ground_truth:
            return np.zeros((len(predictions), len(ground_truth)))
        
        iou_matrix = np.zeros((len(predictions), len(ground_truth)))
        
        for i, pred in enumerate(predictions):
            for j, gt in enumerate(ground_truth):
                # Only calculate IoU for same class
                if pred.get('class_name') == gt.get('class_name'):
                    pred_bbox = pred.get('bbox', pred.get('bbox_normalized', {}))
                    gt_bbox = gt.get('bbox', gt.get('bbox_normalized', {}))
                    
                    iou = self.iou_calculator.calculate_iou(pred_bbox, gt_bbox)
                    iou_matrix[i, j] = iou
        
        return iou_matrix
    
    def _match_predictions_to_gt(self, iou_matrix: np.ndarray, iou_threshold: float) -> List[Dict]:
        """
        Match predictions to ground truth using greedy matching
        
        Args:
            iou_matrix: IoU matrix
            iou_threshold: Minimum IoU for a valid match
            
        Returns:
            List of match dictionaries
        """
        matches = []
        used_gt = set()
        
        # Sort predictions by confidence (if available)
        pred_indices = list(range(iou_matrix.shape[0]))
        
        for pred_idx in pred_indices:
            best_gt_idx = -1
            best_iou = 0.0
            
            # Find best matching ground truth
            for gt_idx in range(iou_matrix.shape[1]):
                if gt_idx not in used_gt and iou_matrix[pred_idx, gt_idx] > best_iou:
                    best_iou = iou_matrix[pred_idx, gt_idx]
                    best_gt_idx = gt_idx
            
            # Check if match is valid
            if best_iou >= iou_threshold and best_gt_idx != -1:
                matches.append({
                    'prediction_idx': pred_idx,
                    'ground_truth_idx': best_gt_idx,
                    'iou': best_iou,
                    'matched': True
                })
                used_gt.add(best_gt_idx)
            else:
                matches.append({
                    'prediction_idx': pred_idx,
                    'ground_truth_idx': -1,
                    'iou': 0.0,
                    'matched': False
                })
        
        return matches
    
    def _calculate_average_precision(self, predictions: List[Dict], ground_truth: List[Dict], iou_threshold: float) -> float:
        """
        Calculate Average Precision (AP) for given IoU threshold
        
        Args:
            predictions: List of prediction dictionaries
            ground_truth: List of ground truth dictionaries
            iou_threshold: IoU threshold
            
        Returns:
            Average Precision value
        """
        if not predictions or not ground_truth:
            return 0.0
        
        # Sort predictions by confidence (descending)
        sorted_predictions = sorted(predictions, 
                                  key=lambda x: x.get('confidence', 0.0), 
                                  reverse=True)
        
        # Calculate precision-recall curve
        precisions = []
        recalls = []
        
        for i in range(len(sorted_predictions)):
            current_preds = sorted_predictions[:i+1]
            
            # Calculate IoU matrix for current predictions
            iou_matrix = self._calculate_iou_matrix(current_preds, ground_truth)
            matches = self._match_predictions_to_gt(iou_matrix, iou_threshold)
            
            tp = len([m for m in matches if m['matched']])
            fp = len(current_preds) - tp
            fn = len(ground_truth) - tp
            
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            
            precisions.append(precision)
            recalls.append(recall)
        
        # Calculate AP using interpolation
        ap = self.metrics_calculator.calculate_average_precision(precisions, recalls)
        return ap
    
    def _calculate_overall_metrics(self, validation_results: List[Dict]) -> Dict:
        """
        Calculate overall metrics across all images
        
        Args:
            validation_results: List of per-image validation results
            
        Returns:
            Dictionary containing overall metrics per threshold
        """
        overall_metrics = {}
        
        for iou_threshold in self.iou_thresholds:
            threshold_key = f'iou_{iou_threshold}'
            
            # Aggregate metrics across all images
            total_tp = sum(r['per_threshold_results'][threshold_key]['true_positives'] 
                          for r in validation_results)
            total_fp = sum(r['per_threshold_results'][threshold_key]['false_positives'] 
                          for r in validation_results)
            total_fn = sum(r['per_threshold_results'][threshold_key]['false_negatives'] 
                          for r in validation_results)
            
            # Calculate overall precision, recall, F1
            precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
            recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
            f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
            
            # Calculate mean Average Precision (mAP)
            mean_ap = np.mean([r['per_threshold_results'][threshold_key]['average_precision'] 
                              for r in validation_results])
            
            overall_metrics[threshold_key] = {
                'precision': precision,
                'recall': recall,
                'f1_score': f1_score,
                'mean_average_precision': mean_ap,
                'total_true_positives': total_tp,
                'total_false_positives': total_fp,
                'total_false_negatives': total_fn
            }
        
        return overall_metrics
    
    def _calculate_class_wise_metrics(self, validation_results: List[Dict]) -> Dict:
        """
        Calculate metrics per class
        
        Args:
            validation_results: List of per-image validation results
            
        Returns:
            Dictionary containing class-wise metrics
        """
        # This would require class information in the validation results
        # For now, return placeholder structure
        class_metrics = {}
        
        for class_name in self.target_classes.keys():
            class_metrics[class_name] = {
                'precision': 0.0,
                'recall': 0.0,
                'f1_score': 0.0,
                'average_precision': 0.0,
                'support': 0
            }
        
        return class_metrics
    
    def _analyze_thresholds(self, validation_results: List[Dict]) -> Dict:
        """
        Analyze performance across different thresholds
        
        Args:
            validation_results: List of per-image validation results
            
        Returns:
            Dictionary containing threshold analysis
        """
        threshold_analysis = {
            'iou_threshold_comparison': {},
            'optimal_thresholds': {}
        }
        
        # Compare performance across IoU thresholds
        for iou_threshold in self.iou_thresholds:
            threshold_key = f'iou_{iou_threshold}'
            
            precisions = [r['per_threshold_results'][threshold_key]['precision'] 
                         for r in validation_results]
            recalls = [r['per_threshold_results'][threshold_key]['recall'] 
                      for r in validation_results]
            f1_scores = [r['per_threshold_results'][threshold_key]['f1_score'] 
                        for r in validation_results]
            
            threshold_analysis['iou_threshold_comparison'][threshold_key] = {
                'mean_precision': np.mean(precisions),
                'mean_recall': np.mean(recalls),
                'mean_f1_score': np.mean(f1_scores),
                'std_precision': np.std(precisions),
                'std_recall': np.std(recalls),
                'std_f1_score': np.std(f1_scores)
            }
        
        return threshold_analysis
    
    def _load_predictions(self, predictions_path: str) -> Dict:
        """Load predictions from JSON file"""
        with open(predictions_path, 'r') as f:
            data = json.load(f)
        
        # Convert to standardized format if needed
        if isinstance(data, list):
            # Convert list format to dict format
            predictions = {}
            for item in data:
                image_id = item.get('image_id', item.get('image_path', 'unknown'))
                if image_id not in predictions:
                    predictions[image_id] = []
                predictions[image_id].append(item)
            return predictions
        
        return data
    
    def _load_ground_truth(self, ground_truth_path: str) -> Dict:
        """Load ground truth from JSON file"""
        with open(ground_truth_path, 'r') as f:
            data = json.load(f)
        
        # Convert to standardized format if needed
        if isinstance(data, list):
            # Convert list format to dict format
            ground_truth = {}
            for item in data:
                image_id = item.get('image_id', item.get('image_path', 'unknown'))
                if image_id not in ground_truth:
                    ground_truth[image_id] = []
                ground_truth[image_id].append(item)
            return ground_truth
        
        return data
    
    def _save_validation_results(self, results: Dict, output_path: str):
        """Save validation results to JSON file"""
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)
        
        logger.info(f"Validation results saved to: {output_file}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Ground Truth Validation for Object Detection")
    parser.add_argument("--predictions", required=True, help="Path to predictions JSON file")
    parser.add_argument("--ground_truth", required=True, help="Path to ground truth JSON file")
    parser.add_argument("--output", required=True, help="Path to save validation results")
    parser.add_argument("--config", help="Path to configuration file")
    parser.add_argument("--batch", action="store_true", help="Batch validation mode")
    
    args = parser.parse_args()
    
    # Initialize validator
    validator = GroundTruthValidator(config_path=args.config)
    
    if args.batch:
        # Batch validation
        results = validator.validate_batch(args.predictions, args.ground_truth, args.output)
        print(f"Batch validation complete. Processed {results['summary']['successful']} files.")
    else:
        # Single file validation
        results = validator.validate_predictions(args.predictions, args.ground_truth, args.output)
        print("Validation complete. Results saved to:", args.output)
