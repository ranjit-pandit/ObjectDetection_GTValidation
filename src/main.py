#!/usr/bin/env python3
"""
Object Detection Ground Truth Validation - Main Entry Point

Developed by: Ranjit Ajay Pandit
Date: January 2025
Email: er.ranjitpandit@gmail.com

This script provides a command-line interface for object detection and validation tasks.
"""

import argparse
import sys
from pathlib import Path
from typing import Optional

from .detection import ObjectDetector
from .validation import GroundTruthValidator
from .utils import setup_logger, ConfigManager
from loguru import logger


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description="Object Detection Ground Truth Validation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Detect objects in an image
  python -m src.main --detect --input image.jpg --output detections.json

  # Detect objects in a video
  python -m src.main --detect --input video.mp4 --output detections.json

  # Validate predictions against ground truth
  python -m src.main --validate --predictions detections.json --ground_truth gt.json

  # Batch processing
  python -m src.main --detect --batch --input ./images/ --output ./results/

  # Full pipeline: detect and validate
  python -m src.main --pipeline --input image.jpg --ground_truth gt.json --output ./results/
        """
    )
    
    # Main operation modes
    parser.add_argument('--detect', action='store_true', 
                       help='Run object detection')
    parser.add_argument('--validate', action='store_true',
                       help='Run ground truth validation')
    parser.add_argument('--pipeline', action='store_true',
                       help='Run full detection and validation pipeline')
    
    # Input/Output arguments
    parser.add_argument('--input', '-i', required=True,
                       help='Input file or directory path')
    parser.add_argument('--output', '-o', required=True,
                       help='Output file or directory path')
    parser.add_argument('--predictions', '-p',
                       help='Path to predictions JSON file (for validation)')
    parser.add_argument('--ground_truth', '-g',
                       help='Path to ground truth JSON file (for validation)')
    
    # Configuration
    parser.add_argument('--config', '-c',
                       help='Path to configuration file')
    parser.add_argument('--model',
                       help='Path to YOLO model weights')
    
    # Processing options
    parser.add_argument('--batch', action='store_true',
                       help='Process directory in batch mode')
    parser.add_argument('--visualize', action='store_true',
                       help='Generate visualization outputs')
    
    # Logging
    parser.add_argument('--verbose', '-v', action='store_true',
                       help='Enable verbose logging')
    parser.add_argument('--log-file',
                       help='Path to log file')
    
    args = parser.parse_args()
    
    # Setup logging
    log_level = 'DEBUG' if args.verbose else 'INFO'
    config = ConfigManager(args.config)
    config.set('logging.level', log_level)
    
    if args.log_file:
        config.set('logging.file', args.log_file)
    
    setup_logger(config)
    
    logger.info("Object Detection Ground Truth Validation started")
    logger.info(f"Arguments: {vars(args)}")
    
    try:
        if args.detect:
            run_detection(args, config)
        elif args.validate:
            run_validation(args, config)
        elif args.pipeline:
            run_pipeline(args, config)
        else:
            logger.error("No operation specified. Use --detect, --validate, or --pipeline")
            sys.exit(1)
            
        logger.info("Operation completed successfully")
        
    except Exception as e:
        logger.error(f"Operation failed: {str(e)}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)


def run_detection(args: argparse.Namespace, config: ConfigManager) -> None:
    """
    Run object detection
    
    Args:
        args: Parsed command line arguments
        config: Configuration manager instance
    """
    logger.info("Starting object detection...")
    
    # Initialize detector
    detector = ObjectDetector(
        model_path=args.model,
        config_path=args.config
    )
    
    if args.batch:
        # Batch processing
        logger.info(f"Processing directory: {args.input}")
        results = detector.detect_batch(args.input, args.output)
        logger.info(f"Batch detection completed: {results['summary']['successful']} files processed")
    else:
        # Single file processing
        input_path = Path(args.input)
        output_path = Path(args.output)
        
        if input_path.suffix.lower() in ['.mp4', '.avi', '.mov', '.wmv', '.mkv']:
            # Video processing
            logger.info(f"Processing video: {args.input}")
            results = detector.detect_video(args.input, str(output_path))
            logger.info(f"Video processing completed: {results['total_detections']} detections")
        else:
            # Image processing
            logger.info(f"Processing image: {args.input}")
            results = detector.detect_image(args.input, str(output_path))
            logger.info(f"Image processing completed: {results['detection_count']} detections")


def run_validation(args: argparse.Namespace, config: ConfigManager) -> None:
    """
    Run ground truth validation
    
    Args:
        args: Parsed command line arguments
        config: Configuration manager instance
    """
    logger.info("Starting ground truth validation...")
    
    if not args.predictions or not args.ground_truth:
        logger.error("--predictions and --ground_truth are required for validation")
        sys.exit(1)
    
    # Initialize validator
    validator = GroundTruthValidator(config_path=args.config)
    
    if args.batch:
        # Batch validation
        logger.info(f"Batch validation: predictions={args.predictions}, ground_truth={args.ground_truth}")
        results = validator.validate_batch(args.predictions, args.ground_truth, args.output)
        logger.info(f"Batch validation completed: {results['summary']['successful']} files processed")
    else:
        # Single file validation
        logger.info(f"Single validation: predictions={args.predictions}, ground_truth={args.ground_truth}")
        results = validator.validate_predictions(args.predictions, args.ground_truth, args.output)
        
        # Log summary metrics
        summary = results.get('validation_summary', {})
        for threshold_key, metrics in summary.get('per_threshold_metrics', {}).items():
            logger.info(f"{threshold_key}: Precision={metrics['precision']:.3f}, "
                       f"Recall={metrics['recall']:.3f}, F1={metrics['f1_score']:.3f}, "
                       f"mAP={metrics['mean_average_precision']:.3f}")


def run_pipeline(args: argparse.Namespace, config: ConfigManager) -> None:
    """
    Run full detection and validation pipeline
    
    Args:
        args: Parsed command line arguments
        config: Configuration manager instance
    """
    logger.info("Starting full detection and validation pipeline...")
    
    if not args.ground_truth:
        logger.error("--ground_truth is required for pipeline mode")
        sys.exit(1)
    
    # Step 1: Object Detection
    logger.info("Step 1: Running object detection...")
    detector = ObjectDetector(
        model_path=args.model,
        config_path=args.config
    )
    
    # Create temporary output path for detections
    output_path = Path(args.output)
    detections_path = output_path / "detections.json"
    
    if args.batch:
        batch_results = detector.detect_batch(args.input, str(output_path / "detected_files"))
        # Save detection results summary
        import json
        with open(detections_path, 'w') as f:
            json.dump(batch_results, f, indent=2)
    else:
        input_path = Path(args.input)
        if input_path.suffix.lower() in ['.mp4', '.avi', '.mov', '.wmv', '.mkv']:
            results = detector.detect_video(args.input, str(output_path / f"{input_path.stem}_detected.mp4"))
        else:
            results = detector.detect_image(args.input, str(output_path / f"{input_path.stem}_detected{input_path.suffix}"))
        
        # Save detection results
        import json
        with open(detections_path, 'w') as f:
            json.dump(results, f, indent=2)
    
    # Step 2: Ground Truth Validation
    logger.info("Step 2: Running ground truth validation...")
    validator = GroundTruthValidator(config_path=args.config)
    
    validation_output = output_path / "validation_results.json"
    validation_results = validator.validate_predictions(
        str(detections_path), 
        args.ground_truth, 
        str(validation_output)
    )
    
    # Step 3: Generate summary report
    logger.info("Step 3: Generating summary report...")
    generate_pipeline_report(validation_results, output_path)
    
    logger.info("Pipeline completed successfully")


def generate_pipeline_report(validation_results: dict, output_dir: Path) -> None:
    """
    Generate a summary report for the pipeline
    
    Args:
        validation_results: Validation results dictionary
        output_dir: Output directory
    """
    report_path = output_dir / "pipeline_report.txt"
    
    with open(report_path, 'w') as f:
        f.write("=" * 60 + "\n")
        f.write("OBJECT DETECTION GROUND TRUTH VALIDATION REPORT\n")
        f.write("=" * 60 + "\n\n")
        
        summary = validation_results.get('validation_summary', {})
        f.write(f"Total Images Processed: {summary.get('total_images', 0)}\n")
        f.write(f"Total Predictions: {summary.get('total_predictions', 0)}\n")
        f.write(f"Total Ground Truth Objects: {summary.get('total_ground_truth', 0)}\n\n")
        
        f.write("METRICS BY IoU THRESHOLD:\n")
        f.write("-" * 40 + "\n")
        
        for threshold_key, metrics in summary.get('per_threshold_metrics', {}).items():
            f.write(f"\n{threshold_key.upper()}:\n")
            f.write(f"  Precision: {metrics.get('precision', 0):.4f}\n")
            f.write(f"  Recall: {metrics.get('recall', 0):.4f}\n")
            f.write(f"  F1-Score: {metrics.get('f1_score', 0):.4f}\n")
            f.write(f"  Mean Average Precision: {metrics.get('mean_average_precision', 0):.4f}\n")
            f.write(f"  True Positives: {metrics.get('total_true_positives', 0)}\n")
            f.write(f"  False Positives: {metrics.get('total_false_positives', 0)}\n")
            f.write(f"  False Negatives: {metrics.get('total_false_negatives', 0)}\n")
        
        f.write("\n" + "=" * 60 + "\n")
    
    logger.info(f"Pipeline report generated: {report_path}")


if __name__ == "__main__":
    main()
