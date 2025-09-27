# Object Detection Ground Truth Validation

A modular object detection system with ground truth validation using YOLOv8.

## Features

- **Object Detection**: YOLOv8-based detection for 7 object classes
- **Ground Truth Validation**: IoU, mAP, and mIoU metrics at multiple thresholds
- **Multi-format Support**: MP4, AVI, WMV, JPG, PNG, IMG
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

## Development Environment

- Windows 10
- Python 3.12
- OpenCV
- YOLOv8 (ultralytics)

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run object detection
python src/detection/detector.py --input path/to/input --output path/to/output

# Run validation
python src/validation/validator.py --predictions path/to/predictions.json --ground_truth path/to/gt.json
```

## Project Structure

```
ObjectDetection_GTValidation/
├── src/
│   ├── detection/          # Object detection module
│   ├── validation/         # Ground truth validation module
│   ├── utils/             # Shared utilities
│   └── main.py            # Main entry point
├── data/
│   ├── input/             # Input media files
│   ├── output/            # Output results
│   └── ground_truth/      # Ground truth annotations
├── models/                # YOLOv8 model files
├── configs/               # Configuration files
└── tests/                 # Unit tests
```
