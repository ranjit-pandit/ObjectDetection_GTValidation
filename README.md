# Object Detection Ground Truth Validation

A modular object detection system with ground truth validation using YOLOv8.

## Features

- **Object Detection**: YOLOv8-based detection for 7 object classes
- **Ground Truth Validation**: IoU, mAP, and mIoU metrics at multiple thresholds (0.5, 0.7, 0.9)
- **Multi-format Support**: MP4, AVI, WMV, JPG, PNG, IMG, JSON
- **Modular Architecture**: Separate detection and validation logic
- **Comprehensive Output**: Annotated media files and JSON reports

## Object Classes

1. Person
2. Car
3. Bike
4. Bus
5. Truck
6. Motorcycle
7. Bicycle

## Validation Metrics

- **IoU (Intersection over Union)**: 0.5, 0.7, 0.9
- **mAP (mean Average Precision)**: 0.5, 0.7, 0.9
- **mIoU (mean Intersection over Union)**: 0.5, 0.7, 0.9

## Input/Output Formats

**Inputs**: mp4, avi, wmv, jpg, png, img

**Outputs**:
1. Media files with bounding boxes
2. Media files with validated bounding boxes
3. JSON file with detection results
4. JSON file with validation results

## Installation

### Prerequisites
- Python 3.8+
- Windows 10 (as specified in project requirements)

### Install Dependencies

```bash
# Clone the repository
git clone <repository-url>
cd ObjectDetection_GTValidation

# Install dependencies
pip install -r requirements.txt

# For development
pip install -e .
```

### Install YOLOv8 Model

The system uses YOLOv8 nano model by default. You can download it automatically or provide your own:

```bash
# The model will be downloaded automatically on first use
# Or download manually and place in models/ directory
```

## Project Structure

```
ObjectDetection_GTValidation/
├── src/
│   ├── detection/          # Object detection module
│   │   ├── detector.py     # Main detection logic
│   │   ├── yolo_model.py   # YOLO model wrapper
│   │   └── post_processor.py # Detection post-processing
│   ├── validation/         # Ground truth validation module
│   │   ├── validator.py    # Main validation logic
│   │   ├── metrics.py      # Metrics calculation
│   │   └── iou_calculator.py # IoU calculations
│   ├── utils/             # Shared utilities
│   │   ├── config_manager.py # Configuration management
│   │   ├── file_handler.py   # File I/O operations
│   │   └── logger.py        # Logging setup
│   └── main.py            # Main entry point
├── data/
│   ├── input/             # Input media files
│   ├── output/            # Output results
│   ├── ground_truth/      # Ground truth annotations
│   ├── sample_images/     # Sample images
│   ├── sample_annotations/ # Sample annotations
│   └── sample_predictions/ # Sample predictions
├── models/                # YOLOv8 model files
├── configs/               # Configuration files
├── tests/                 # Unit tests
├── logs/                  # Log files
├── requirements.txt       # Python dependencies
├── setup.py              # Package setup
├── README.md             # This file
└── .gitignore            # Git ignore rules
```

## Usage

### Command Line Interface

#### Object Detection

```bash
# Detect objects in a single image
python -m src.main --detect --input image.jpg --output detections.json

# Detect objects in a video
python -m src.main --detect --input video.mp4 --output detections.json

# Batch processing of directory
python -m src.main --detect --batch --input ./images/ --output ./results/
```

#### Ground Truth Validation

```bash
# Validate predictions against ground truth
python -m src.main --validate --predictions detections.json --ground_truth gt.json --output validation_results.json

# Batch validation
python -m src.main --validate --batch --predictions ./predictions/ --ground_truth ./gt/ --output ./validation_results/
```

#### Full Pipeline (Detection + Validation)

```bash
# Complete pipeline: detect and validate
python -m src.main --pipeline --input image.jpg --ground_truth gt.json --output ./results/
```

### Python API

#### Basic Usage

```python
from src.detection import ObjectDetector
from src.validation import GroundTruthValidator

# Initialize detector
detector = ObjectDetector(model_path="models/yolov8n.pt")

# Detect objects in image
results = detector.detect_image("path/to/image.jpg", "path/to/output.jpg")
print(f"Found {results['detection_count']} objects")

# Initialize validator
validator = GroundTruthValidator()

# Validate against ground truth
validation_results = validator.validate_predictions(
    predictions_path="path/to/predictions.json",
    ground_truth_path="path/to/ground_truth.json",
    output_path="path/to/validation_results.json"
)

# Print summary metrics
summary = validation_results['validation_summary']
for threshold_key, metrics in summary['per_threshold_metrics'].items():
    print(f"{threshold_key}: mAP = {metrics['mean_average_precision']:.3f}")
```

#### Advanced Usage

```python
import json
from src.detection import ObjectDetector
from src.validation import GroundTruthValidator

# Custom configuration
detector = ObjectDetector(
    model_path="models/yolov8n.pt",
    config_path="configs/custom_config.yaml"
)

# Process video with custom parameters
video_results = detector.detect_video(
    video_path="input_video.mp4",
    output_path="output_video.mp4"
)

# Validate with custom IoU thresholds
validator = GroundTruthValidator()
validator.iou_thresholds = [0.3, 0.5, 0.7, 0.9]

validation_results = validator.validate_predictions(
    predictions_path="detections.json",
    ground_truth_path="ground_truth.json"
)
```

## Configuration

### Configuration Files

The system uses YAML configuration files. Default configuration is in `configs/default_config.yaml`.

```yaml
# Detection settings
detection:
  model_path: "yolov8n.pt"
  confidence_threshold: 0.5
  iou_threshold: 0.45
  max_detections: 300

# Validation settings
validation:
  iou_thresholds: [0.5, 0.7, 0.9]
  confidence_thresholds: [0.1, 0.3, 0.5, 0.7, 0.9]
  match_algorithm: "greedy"

# Other settings...
```

### Custom Configuration

```bash
# Create custom config
cp configs/default_config.yaml configs/my_config.yaml

# Edit as needed, then use:
python -m src.main --config configs/my_config.yaml --detect --input image.jpg
```

## Data Formats

### Ground Truth Format

```json
{
  "image1.jpg": [
    {
      "id": 1,
      "class_name": "person",
      "bbox": {
        "x1": 100,
        "y1": 150,
        "x2": 200,
        "y2": 350,
        "width": 100,
        "height": 200
      }
    }
  ]
}
```

### Predictions Format

```json
{
  "image1.jpg": [
    {
      "id": 1,
      "class_name": "person",
      "confidence": 0.85,
      "bbox": {
        "x1": 105,
        "y1": 155,
        "x2": 195,
        "y2": 345,
        "width": 90,
        "height": 190
      }
    }
  ]
}
```

## Output Results

### Detection Results

```json
{
  "image_path": "image.jpg",
  "image_shape": [480, 640, 3],
  "detections": [
    {
      "id": 1,
      "class_id": 0,
      "class_name": "person",
      "confidence": 0.85,
      "bbox": {
        "x1": 100, "y1": 150, "x2": 200, "y2": 350,
        "width": 100, "height": 200
      }
    }
  ],
  "detection_count": 1
}
```

### Validation Results

```json
{
  "validation_summary": {
    "total_images": 10,
    "total_predictions": 25,
    "total_ground_truth": 22,
    "per_threshold_metrics": {
      "iou_0.5": {
        "precision": 0.84,
        "recall": 0.91,
        "f1_score": 0.87,
        "mean_average_precision": 0.82
      }
    }
  },
  "per_image_results": [...],
  "class_wise_metrics": {...},
  "threshold_analysis": {...}
}
```

## Testing

### Run Tests

```bash
# Install test dependencies
pip install pytest pytest-cov

# Run basic tests
python -m pytest tests/test_basic.py -v

# Run with coverage
python -m pytest tests/ --cov=src --cov-report=html
```

### Sample Data

The repository includes sample data for testing:

```bash
# Test with sample data
python -m src.main --validate \
  --predictions data/sample_predictions/predictions_sample.json \
  --ground_truth data/sample_annotations/ground_truth_sample.json \
  --output sample_validation_results.json
```

## Performance

### Benchmarks

- **Image Processing**: ~50-200ms per image (depending on size)
- **Video Processing**: ~30-60fps (depending on resolution)
- **Validation**: ~10-50ms per image pair
- **Memory Usage**: ~500MB - 2GB (depending on batch size)

### Optimization Tips

1. Use GPU for faster inference (if available)
2. Process in batches for better throughput
3. Use appropriate image resolutions
4. Enable multiprocessing for large datasets

## Troubleshooting

### Common Issues

1. **Model not found**: Ensure YOLOv8 model is available
   ```bash
   # Download model manually
   pip install ultralytics
   yolo predict model=yolov8n.pt source=dummy.jpg  # Downloads model
   ```

2. **Import errors**: Install all dependencies
   ```bash
   pip install -r requirements.txt
   ```

3. **Memory errors**: Reduce batch size or image resolution
   ```yaml
   performance:
     batch_size: 1
   ```

4. **Video processing slow**: Use hardware acceleration or reduce resolution

### Logging

Enable verbose logging for debugging:

```bash
python -m src.main --verbose --log-file debug.log --detect --input image.jpg
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Ensure all tests pass
5. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- YOLOv8 by Ultralytics
- OpenCV for computer vision operations
- NumPy and other scientific computing libraries

## Contact

For questions or issues, please open an issue on GitHub or contact the development team.
