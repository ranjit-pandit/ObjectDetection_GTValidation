# Object Detection Ground Truth Validation

A modular system for validating object detection results against ground truth annotations using IoU (Intersection over Union) metrics.

## Project Goals

- **Validate Detection Accuracy**: Compare YOLOv8 object detection predictions against human-annotated ground truth data
- **IoU Metrics**: Calculate Intersection over Union scores at multiple thresholds (0.5, 0.7, 0.9)
- **Modular Design**: Separate detection and validation components for flexibility
- **Multi-format Support**: Handle various image and video formats (JPG, PNG, MP4, AVI, etc.)
- **Easy Integration**: Simple Python API for integration into larger systems

## How to Run

### Prerequisites
- Python 3.8+
- Windows 10

### Quick Start

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run basic demo:**
   ```bash
   python basic_demo.py
   ```

3. **Validate with sample data:**
   ```bash
   python -c "
   from src.validation.iou_calculator import IoUCalculator
   calculator = IoUCalculator()
   bbox1 = {'x1': 0, 'y1': 0, 'x2': 10, 'y2': 10}
   bbox2 = {'x1': 5, 'y1': 5, 'x2': 15, 'y2': 15}
   iou = calculator.calculate_iou(bbox1, bbox2)
   print(f'IoU Score: {iou:.4f}')
   "
   ```

### Advanced Usage

For full YOLOv8 integration and advanced metrics, install additional packages:
```bash
pip install ultralytics scikit-learn matplotlib
```

## Sample Input/Output Guidelines

### Input Format

**Ground Truth JSON:**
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
        "y2": 350
      }
    }
  ]
}
```

**Predictions JSON:**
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
        "y2": 345
      }
    }
  ]
}
```

### Output Format

**Validation Results:**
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
  }
}
```

### Supported Classes

1. Person
2. Car
3. Motorcycle
4. Bus
5. Truck
6. Bicycle

## Acknowledgments

Thank you to the developers and communities behind the following open-source libraries:

- **Ultralytics YOLOv8** - For the powerful object detection framework
- **OpenCV** - For computer vision operations and image processing
- **NumPy** - For numerical computing and array operations
- **PyYAML** - For YAML configuration file handling
- **Pillow** - For image file format support

## Author

**Ranjit Ajay Pandit**
Email: er.ranjitpandit@gmail.com

Copyright (c) 2025 Ranjit Ajay Pandit. All rights reserved.
