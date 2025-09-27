"""
Basic tests for Object Detection Ground Truth Validation
"""

import pytest
import numpy as np
import json
from pathlib import Path
import tempfile
import shutil

from src.validation.iou_calculator import IoUCalculator
from src.validation.metrics import MetricsCalculator
from src.utils.config_manager import ConfigManager
from src.utils.file_handler import FileHandler


class TestIoUCalculator:
    """Test IoU calculation functionality"""
    
    def setup_method(self):
        self.calculator = IoUCalculator()
    
    def test_iou_perfect_overlap(self):
        """Test IoU with perfect overlap"""
        bbox1 = {'x1': 0, 'y1': 0, 'x2': 10, 'y2': 10}
        bbox2 = {'x1': 0, 'y1': 0, 'x2': 10, 'y2': 10}
        iou = self.calculator.calculate_iou(bbox1, bbox2)
        assert iou == 1.0
    
    def test_iou_no_overlap(self):
        """Test IoU with no overlap"""
        bbox1 = {'x1': 0, 'y1': 0, 'x2': 10, 'y2': 10}
        bbox2 = {'x1': 20, 'y1': 20, 'x2': 30, 'y2': 30}
        iou = self.calculator.calculate_iou(bbox1, bbox2)
        assert iou == 0.0
    
    def test_iou_partial_overlap(self):
        """Test IoU with partial overlap"""
        bbox1 = {'x1': 0, 'y1': 0, 'x2': 10, 'y2': 10}
        bbox2 = {'x1': 5, 'y1': 5, 'x2': 15, 'y2': 15}
        iou = self.calculator.calculate_iou(bbox1, bbox2)
        expected_iou = 25 / 175  # Intersection: 25, Union: 175
        assert abs(iou - expected_iou) < 1e-6


class TestMetricsCalculator:
    """Test metrics calculation functionality"""
    
    def setup_method(self):
        self.calculator = MetricsCalculator()
    
    def test_precision_recall_f1(self):
        """Test precision, recall, F1 calculation"""
        tp, fp, fn = 10, 5, 3
        precision, recall, f1 = self.calculator.calculate_precision_recall_f1(tp, fp, fn)
        
        expected_precision = 10 / 15  # 10 / (10 + 5)
        expected_recall = 10 / 13     # 10 / (10 + 3)
        expected_f1 = 2 * (expected_precision * expected_recall) / (expected_precision + expected_recall)
        
        assert abs(precision - expected_precision) < 1e-6
        assert abs(recall - expected_recall) < 1e-6
        assert abs(f1 - expected_f1) < 1e-6
    
    def test_average_precision(self):
        """Test average precision calculation"""
        precisions = [1.0, 0.8, 0.6, 0.4, 0.2]
        recalls = [0.0, 0.25, 0.5, 0.75, 1.0]
        
        ap = self.calculator.calculate_average_precision(precisions, recalls)
        # Should be approximately 0.5 (average of precision values at 11 points)
        assert 0.4 < ap < 0.6


class TestConfigManager:
    """Test configuration management"""
    
    def setup_method(self):
        self.config = ConfigManager()
    
    def test_get_default_values(self):
        """Test getting default configuration values"""
        confidence_threshold = self.config.get('detection.confidence_threshold')
        assert confidence_threshold == 0.5
        
        iou_thresholds = self.config.get('validation.iou_thresholds')
        assert iou_thresholds == [0.5, 0.7, 0.9]
    
    def test_set_and_get_values(self):
        """Test setting and getting configuration values"""
        self.config.set('test.value', 'test_data')
        value = self.config.get('test.value')
        assert value == 'test_data'


class TestFileHandler:
    """Test file handling functionality"""
    
    def setup_method(self):
        self.handler = FileHandler()
        self.temp_dir = Path(tempfile.mkdtemp())
    
    def teardown_method(self):
        shutil.rmtree(self.temp_dir)
    
    def test_json_save_load(self):
        """Test JSON save and load"""
        test_data = {'test': 'data', 'number': 42}
        json_path = self.temp_dir / 'test.json'
        
        # Save
        self.handler.save_json(test_data, str(json_path))
        assert json_path.exists()
        
        # Load
        loaded_data = self.handler.load_json(str(json_path))
        assert loaded_data == test_data
    
    def test_supported_formats(self):
        """Test supported formats"""
        formats = self.handler.get_supported_formats()
        assert 'image' in formats
        assert 'json' in formats['image']
        assert 'mp4' in formats['video']


if __name__ == "__main__":
    pytest.main([__file__])
