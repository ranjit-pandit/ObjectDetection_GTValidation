"""
Metrics Calculation Module

This module provides comprehensive metrics calculation for object detection validation
including precision, recall, F1-score, mAP, and other evaluation metrics.
"""

import numpy as np
from typing import List, Dict, Tuple, Optional
from sklearn.metrics import average_precision_score, precision_recall_curve
import matplotlib.pyplot as plt
from loguru import logger


class MetricsCalculator:
    """
    Calculate various object detection metrics
    """
    
    def __init__(self):
        """Initialize MetricsCalculator"""
        logger.info("MetricsCalculator initialized")
    
    def calculate_precision_recall_f1(self, tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
        """
        Calculate precision, recall, and F1-score
        
        Args:
            tp: True positives
            fp: False positives  
            fn: False negatives
            
        Returns:
            Tuple of (precision, recall, f1_score)
        """
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        
        return precision, recall, f1_score
    
    def calculate_average_precision(self, precisions: List[float], recalls: List[float]) -> float:
        """
        Calculate Average Precision (AP) using 11-point interpolation
        
        Args:
            precisions: List of precision values
            recalls: List of recall values
            
        Returns:
            Average Precision value
        """
        if not precisions or not recalls:
            return 0.0
        
        # Convert to numpy arrays
        precisions = np.array(precisions)
        recalls = np.array(recalls)
        
        # Sort by recall
        sorted_indices = np.argsort(recalls)
        recalls = recalls[sorted_indices]
        precisions = precisions[sorted_indices]
        
        # Use 11-point interpolation
        ap = 0.0
        for t in np.arange(0, 1.1, 0.1):
            # Find precisions for recalls >= t
            p_interp = np.max(precisions[recalls >= t]) if np.any(recalls >= t) else 0.0
            ap += p_interp / 11.0
        
        return ap
    
    def calculate_average_precision_sklearn(self, y_true: np.ndarray, y_scores: np.ndarray) -> float:
        """
        Calculate Average Precision using sklearn
        
        Args:
            y_true: Binary array of true labels
            y_scores: Array of confidence scores
            
        Returns:
            Average Precision value
        """
        if len(y_true) == 0 or len(y_scores) == 0:
            return 0.0
        
        try:
            ap = average_precision_score(y_true, y_scores)
            return ap
        except Exception as e:
            logger.warning(f"Error calculating AP with sklearn: {str(e)}")
            return 0.0
    
    def calculate_map(self, class_aps: Dict[str, float]) -> float:
        """
        Calculate mean Average Precision (mAP) across all classes
        
        Args:
            class_aps: Dictionary mapping class names to AP values
            
        Returns:
            Mean Average Precision value
        """
        if not class_aps:
            return 0.0
        
        return np.mean(list(class_aps.values()))
    
    def calculate_map_at_iou_range(self, class_aps_per_iou: Dict[float, Dict[str, float]]) -> float:
        """
        Calculate mAP@0.5:0.95 (average mAP across IoU thresholds 0.5 to 0.95)
        
        Args:
            class_aps_per_iou: Dictionary mapping IoU thresholds to class AP dictionaries
            
        Returns:
            mAP@0.5:0.95 value
        """
        if not class_aps_per_iou:
            return 0.0
        
        # Calculate mAP for each IoU threshold
        maps_per_iou = []
        for iou_threshold, class_aps in class_aps_per_iou.items():
            if 0.5 <= iou_threshold <= 0.95:
                map_value = self.calculate_map(class_aps)
                maps_per_iou.append(map_value)
        
        return np.mean(maps_per_iou) if maps_per_iou else 0.0
    
    def calculate_confusion_matrix_metrics(self, tp: int, fp: int, tn: int, fn: int) -> Dict[str, float]:
        """
        Calculate comprehensive metrics from confusion matrix
        
        Args:
            tp: True positives
            fp: False positives
            tn: True negatives
            fn: False negatives
            
        Returns:
            Dictionary containing various metrics
        """
        total = tp + fp + tn + fn
        
        metrics = {
            'accuracy': (tp + tn) / total if total > 0 else 0.0,
            'precision': tp / (tp + fp) if (tp + fp) > 0 else 0.0,
            'recall': tp / (tp + fn) if (tp + fn) > 0 else 0.0,
            'specificity': tn / (tn + fp) if (tn + fp) > 0 else 0.0,
            'false_positive_rate': fp / (fp + tn) if (fp + tn) > 0 else 0.0,
            'false_negative_rate': fn / (fn + tp) if (fn + tp) > 0 else 0.0,
            'negative_predictive_value': tn / (tn + fn) if (tn + fn) > 0 else 0.0
        }
        
        # Calculate F1-score
        if metrics['precision'] + metrics['recall'] > 0:
            metrics['f1_score'] = 2 * (metrics['precision'] * metrics['recall']) / (metrics['precision'] + metrics['recall'])
        else:
            metrics['f1_score'] = 0.0
        
        # Calculate F-beta scores
        for beta in [0.5, 2.0]:
            beta_squared = beta ** 2
            if (beta_squared * metrics['precision']) + metrics['recall'] > 0:
                metrics[f'f{beta}_score'] = (1 + beta_squared) * (metrics['precision'] * metrics['recall']) / ((beta_squared * metrics['precision']) + metrics['recall'])
            else:
                metrics[f'f{beta}_score'] = 0.0
        
        return metrics
    
    def calculate_iou_metrics(self, iou_values: List[float], thresholds: List[float] = None) -> Dict[str, float]:
        """
        Calculate IoU-based metrics
        
        Args:
            iou_values: List of IoU values
            thresholds: List of IoU thresholds to evaluate
            
        Returns:
            Dictionary containing IoU metrics
        """
        if not iou_values:
            return {}
        
        if thresholds is None:
            thresholds = [0.5, 0.7, 0.9]
        
        iou_array = np.array(iou_values)
        
        metrics = {
            'mean_iou': np.mean(iou_array),
            'median_iou': np.median(iou_array),
            'std_iou': np.std(iou_array),
            'min_iou': np.min(iou_array),
            'max_iou': np.max(iou_array)
        }
        
        # Calculate percentage of detections above each threshold
        for threshold in thresholds:
            above_threshold = np.sum(iou_array >= threshold)
            percentage = (above_threshold / len(iou_array)) * 100
            metrics[f'iou_above_{threshold}'] = percentage
        
        return metrics
    
    def calculate_confidence_metrics(self, confidences: List[float], is_correct: List[bool]) -> Dict[str, float]:
        """
        Calculate confidence-related metrics
        
        Args:
            confidences: List of confidence scores
            is_correct: List of boolean values indicating if detection is correct
            
        Returns:
            Dictionary containing confidence metrics
        """
        if not confidences or not is_correct:
            return {}
        
        conf_array = np.array(confidences)
        correct_array = np.array(is_correct)
        
        metrics = {
            'mean_confidence': np.mean(conf_array),
            'median_confidence': np.median(conf_array),
            'std_confidence': np.std(conf_array),
            'mean_confidence_correct': np.mean(conf_array[correct_array]) if np.any(correct_array) else 0.0,
            'mean_confidence_incorrect': np.mean(conf_array[~correct_array]) if np.any(~correct_array) else 0.0
        }
        
        # Calculate confidence calibration
        metrics['confidence_calibration'] = self._calculate_confidence_calibration(confidences, is_correct)
        
        return metrics
    
    def _calculate_confidence_calibration(self, confidences: List[float], is_correct: List[bool], num_bins: int = 10) -> Dict[str, float]:
        """
        Calculate confidence calibration metrics
        
        Args:
            confidences: List of confidence scores
            is_correct: List of boolean values indicating if detection is correct
            num_bins: Number of bins for calibration calculation
            
        Returns:
            Dictionary containing calibration metrics
        """
        if not confidences or not is_correct:
            return {'ece': 0.0, 'mce': 0.0}
        
        conf_array = np.array(confidences)
        correct_array = np.array(is_correct)
        
        # Create bins
        bin_boundaries = np.linspace(0, 1, num_bins + 1)
        bin_lowers = bin_boundaries[:-1]
        bin_uppers = bin_boundaries[1:]
        
        ece = 0.0  # Expected Calibration Error
        mce = 0.0  # Maximum Calibration Error
        
        for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
            # Find predictions in this bin
            in_bin = (conf_array > bin_lower) & (conf_array <= bin_upper)
            prop_in_bin = in_bin.mean()
            
            if prop_in_bin > 0:
                # Calculate accuracy and confidence for this bin
                accuracy_in_bin = correct_array[in_bin].mean()
                avg_confidence_in_bin = conf_array[in_bin].mean()
                
                # Calculate calibration error for this bin
                bin_error = abs(avg_confidence_in_bin - accuracy_in_bin)
                
                # Update ECE and MCE
                ece += bin_error * prop_in_bin
                mce = max(mce, bin_error)
        
        return {'ece': ece, 'mce': mce}
    
    def calculate_detection_rate_metrics(self, detections_per_image: List[int], ground_truth_per_image: List[int]) -> Dict[str, float]:
        """
        Calculate detection rate metrics
        
        Args:
            detections_per_image: List of detection counts per image
            ground_truth_per_image: List of ground truth counts per image
            
        Returns:
            Dictionary containing detection rate metrics
        """
        if not detections_per_image or not ground_truth_per_image:
            return {}
        
        det_array = np.array(detections_per_image)
        gt_array = np.array(ground_truth_per_image)
        
        metrics = {
            'mean_detections_per_image': np.mean(det_array),
            'mean_ground_truth_per_image': np.mean(gt_array),
            'detection_rate': np.mean(det_array / np.maximum(gt_array, 1)),  # Avoid division by zero
            'over_detection_rate': np.mean(np.maximum(det_array - gt_array, 0) / np.maximum(gt_array, 1)),
            'under_detection_rate': np.mean(np.maximum(gt_array - det_array, 0) / np.maximum(gt_array, 1))
        }
        
        return metrics
    
    def plot_precision_recall_curve(self, precisions: List[float], recalls: List[float], 
                                   save_path: Optional[str] = None, title: str = "Precision-Recall Curve") -> None:
        """
        Plot precision-recall curve
        
        Args:
            precisions: List of precision values
            recalls: List of recall values
            save_path: Path to save the plot (optional)
            title: Plot title
        """
        plt.figure(figsize=(10, 8))
        plt.plot(recalls, precisions, 'b-', linewidth=2)
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title(title)
        plt.grid(True, alpha=0.3)
        plt.xlim([0, 1])
        plt.ylim([0, 1])
        
        # Calculate and display AP
        ap = self.calculate_average_precision(precisions, recalls)
        plt.text(0.1, 0.9, f'AP = {ap:.3f}', fontsize=12, 
                bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.7))
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Precision-Recall curve saved to: {save_path}")
        
        plt.show()
    
    def plot_confidence_histogram(self, confidences: List[float], is_correct: List[bool],
                                 save_path: Optional[str] = None, title: str = "Confidence Distribution") -> None:
        """
        Plot confidence score histogram
        
        Args:
            confidences: List of confidence scores
            is_correct: List of boolean values indicating if detection is correct
            save_path: Path to save the plot (optional)
            title: Plot title
        """
        if not confidences or not is_correct:
            return
        
        conf_array = np.array(confidences)
        correct_array = np.array(is_correct)
        
        plt.figure(figsize=(12, 6))
        
        # Plot histogram for correct and incorrect detections
        plt.hist(conf_array[correct_array], bins=20, alpha=0.7, label='Correct', color='green')
        plt.hist(conf_array[~correct_array], bins=20, alpha=0.7, label='Incorrect', color='red')
        
        plt.xlabel('Confidence Score')
        plt.ylabel('Frequency')
        plt.title(title)
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Confidence histogram saved to: {save_path}")
        
        plt.show()
    
    def generate_metrics_summary(self, metrics_dict: Dict) -> str:
        """
        Generate a formatted summary of metrics
        
        Args:
            metrics_dict: Dictionary containing various metrics
            
        Returns:
            Formatted string summary
        """
        summary_lines = ["=" * 50]
        summary_lines.append("OBJECT DETECTION VALIDATION SUMMARY")
        summary_lines.append("=" * 50)
        
        for key, value in metrics_dict.items():
            if isinstance(value, dict):
                summary_lines.append(f"\n{key.upper()}:")
                for sub_key, sub_value in value.items():
                    if isinstance(sub_value, float):
                        summary_lines.append(f"  {sub_key}: {sub_value:.4f}")
                    else:
                        summary_lines.append(f"  {sub_key}: {sub_value}")
            else:
                if isinstance(value, float):
                    summary_lines.append(f"{key}: {value:.4f}")
                else:
                    summary_lines.append(f"{key}: {value}")
        
        summary_lines.append("=" * 50)
        
        return "\n".join(summary_lines)
