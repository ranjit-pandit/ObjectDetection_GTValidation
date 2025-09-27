"""
Configuration Manager Module

Developed by: Ranjit Ajay Pandit
Date: January 2025
Email: er.ranjitpandit@gmail.com

This module handles configuration loading and management for the object detection
and validation system.
"""

import yaml
import json
from pathlib import Path
from typing import Dict, Any, Optional, Union, List

# Optional loguru import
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


class ConfigManager:
    """
    Manage configuration settings for the object detection system
    """
    
    # Default configuration
    DEFAULT_CONFIG = {
        # Detection settings
        'detection': {
            'model_path': 'yolov8n.pt',
            'confidence_threshold': 0.5,
            'iou_threshold': 0.45,
            'max_detections': 300,
            'classes': ['person', 'car', 'motorcycle', 'bus', 'truck', 'bicycle']
        },
        
        # Validation settings
        'validation': {
            'iou_thresholds': [0.5, 0.7, 0.9],
            'confidence_thresholds': [0.1, 0.3, 0.5, 0.7, 0.9],
            'match_algorithm': 'greedy',  # 'greedy' or 'hungarian'
            'save_visualizations': True,
            'visualization_format': 'png'
        },
        
        # File handling
        'file_handling': {
            'supported_image_formats': ['jpg', 'jpeg', 'png', 'bmp', 'tiff', 'tif'],
            'supported_video_formats': ['mp4', 'avi', 'mov', 'wmv', 'mkv'],
            'output_dir': 'output',
            'temp_dir': 'temp'
        },
        
        # Logging
        'logging': {
            'level': 'INFO',
            'format': '<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>',
            'file': 'logs/object_detection.log'
        },
        
        # Performance
        'performance': {
            'batch_size': 8,
            'num_workers': 4,
            'use_gpu': True,
            'memory_limit': '4GB'
        }
    }
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize ConfigManager
        
        Args:
            config_path: Path to configuration file (YAML or JSON)
        """
        self.config = self.DEFAULT_CONFIG.copy()
        
        if config_path:
            self.load_config(config_path)
        
        logger.info("ConfigManager initialized")
    
    def load_config(self, config_path: str) -> None:
        """
        Load configuration from file
        
        Args:
            config_path: Path to configuration file
        """
        try:
            config_file = Path(config_path)
            
            if not config_file.exists():
                logger.warning(f"Config file not found: {config_path}. Using defaults.")
                return
            
            with open(config_file, 'r', encoding='utf-8') as f:
                if config_file.suffix.lower() in ['.yaml', '.yml']:
                    file_config = yaml.safe_load(f)
                elif config_file.suffix.lower() == '.json':
                    file_config = json.load(f)
                else:
                    raise ValueError(f"Unsupported config format: {config_file.suffix}")
            
            # Deep merge with default config
            self._deep_merge(self.config, file_config)
            logger.info(f"Configuration loaded from: {config_path}")
            
        except Exception as e:
            logger.error(f"Error loading config from {config_path}: {str(e)}")
            logger.warning("Using default configuration")
    
    def save_config(self, config_path: str) -> None:
        """
        Save current configuration to file
        
        Args:
            config_path: Path to save configuration
        """
        try:
            config_file = Path(config_path)
            config_file.parent.mkdir(parents=True, exist_ok=True)
            
            with open(config_file, 'w', encoding='utf-8') as f:
                if config_file.suffix.lower() in ['.yaml', '.yml']:
                    yaml.dump(self.config, f, default_flow_style=False, indent=2)
                elif config_file.suffix.lower() == '.json':
                    json.dump(self.config, f, indent=2)
                else:
                    raise ValueError(f"Unsupported config format: {config_file.suffix}")
            
            logger.info(f"Configuration saved to: {config_path}")
            
        except Exception as e:
            logger.error(f"Error saving config to {config_path}: {str(e)}")
            raise
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        Get configuration value by key
        
        Args:
            key: Dot-separated configuration key (e.g., 'detection.confidence_threshold')
            default: Default value if key not found
            
        Returns:
            Configuration value
        """
        keys = key.split('.')
        value = self.config
        
        try:
            for k in keys:
                value = value[k]
            return value
        except (KeyError, TypeError):
            if default is not None:
                return default
            raise KeyError(f"Configuration key not found: {key}")
    
    def set(self, key: str, value: Any) -> None:
        """
        Set configuration value
        
        Args:
            key: Dot-separated configuration key
            value: Value to set
        """
        keys = key.split('.')
        config = self.config
        
        # Navigate to the parent of the target key
        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]
        
        # Set the value
        config[keys[-1]] = value
        logger.debug(f"Configuration updated: {key} = {value}")
    
    def update_from_dict(self, config_dict: Dict[str, Any]) -> None:
        """
        Update configuration from dictionary
        
        Args:
            config_dict: Dictionary containing configuration updates
        """
        self._deep_merge(self.config, config_dict)
        logger.info("Configuration updated from dictionary")
    
    def reset_to_defaults(self) -> None:
        """Reset configuration to default values"""
        self.config = self.DEFAULT_CONFIG.copy()
        logger.info("Configuration reset to defaults")
    
    def get_section(self, section: str) -> Dict[str, Any]:
        """
        Get entire configuration section
        
        Args:
            section: Section name
            
        Returns:
            Configuration section dictionary
        """
        return self.config.get(section, {})
    
    def list_sections(self) -> List[str]:
        """
        Get list of configuration sections
        
        Returns:
            List of section names
        """
        return list(self.config.keys())
    
    def validate_config(self) -> List[str]:
        """
        Validate current configuration
        
        Returns:
            List of validation error messages (empty if valid)
        """
        errors = []
        
        # Validate detection settings
        if not isinstance(self.get('detection.confidence_threshold', 0.5), (int, float)):
            errors.append("detection.confidence_threshold must be numeric")
        
        if not (0 <= self.get('detection.confidence_threshold', 0.5) <= 1):
            errors.append("detection.confidence_threshold must be between 0 and 1")
        
        if not isinstance(self.get('detection.iou_threshold', 0.45), (int, float)):
            errors.append("detection.iou_threshold must be numeric")
        
        if not (0 <= self.get('detection.iou_threshold', 0.45) <= 1):
            errors.append("detection.iou_threshold must be between 0 and 1")
        
        # Validate validation settings
        iou_thresholds = self.get('validation.iou_thresholds', [])
        if not isinstance(iou_thresholds, list):
            errors.append("validation.iou_thresholds must be a list")
        else:
            for threshold in iou_thresholds:
                if not isinstance(threshold, (int, float)) or not (0 <= threshold <= 1):
                    errors.append(f"iou_threshold {threshold} must be numeric between 0 and 1")
        
        # Validate file formats
        supported_images = self.get('file_handling.supported_image_formats', [])
        if not isinstance(supported_images, list):
            errors.append("file_handling.supported_image_formats must be a list")
        
        return errors
    
    def print_config(self) -> None:
        """Print current configuration"""
        print("=" * 50)
        print("CURRENT CONFIGURATION")
        print("=" * 50)
        
        for section, settings in self.config.items():
            print(f"\n[{section.upper()}]")
            self._print_dict(settings, indent=2)
        
        print("=" * 50)
    
    def _deep_merge(self, base_dict: Dict[str, Any], update_dict: Dict[str, Any]) -> None:
        """
        Deep merge update_dict into base_dict
        
        Args:
            base_dict: Base dictionary to update
            update_dict: Dictionary with updates
        """
        for key, value in update_dict.items():
            if key in base_dict and isinstance(base_dict[key], dict) and isinstance(value, dict):
                self._deep_merge(base_dict[key], value)
            else:
                base_dict[key] = value
    
    def _print_dict(self, d: Dict[str, Any], indent: int = 0) -> None:
        """
        Print dictionary with indentation
        
        Args:
            d: Dictionary to print
            indent: Indentation level
        """
        for key, value in d.items():
            if isinstance(value, dict):
                print(" " * indent + f"{key}:")
                self._print_dict(value, indent + 2)
            else:
                print(" " * indent + f"{key}: {value}")


# Global configuration instance
_config_instance = None

def get_config(config_path: Optional[str] = None) -> ConfigManager:
    """
    Get global configuration instance
    
    Args:
        config_path: Path to configuration file
        
    Returns:
        ConfigManager instance
    """
    global _config_instance
    if _config_instance is None:
        _config_instance = ConfigManager(config_path)
    elif config_path:
        _config_instance.load_config(config_path)
    return _config_instance
