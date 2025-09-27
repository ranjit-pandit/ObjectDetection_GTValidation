"""
Logger Setup Module

This module provides centralized logging configuration for the object detection system.
"""

import sys
from pathlib import Path
from loguru import logger
from typing import Optional

from .config_manager import ConfigManager


def setup_logger(config: Optional[ConfigManager] = None, log_file: Optional[str] = None) -> None:
    """
    Setup logging configuration
    
    Args:
        config: ConfigManager instance
        log_file: Path to log file (overrides config)
    """
    # Remove default handler
    logger.remove()
    
    # Get configuration
    if config is None:
        config = ConfigManager()
    
    log_level = config.get('logging.level', 'INFO')
    log_format = config.get('logging.format', 
        '<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>')
    
    # Determine log file path
    if log_file is None:
        log_file = config.get('logging.file', 'logs/object_detection.log')
    
    # Create log directory
    log_path = Path(log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Add console handler
    logger.add(
        sys.stdout,
        level=log_level,
        format=log_format,
        colorize=True
    )
    
    # Add file handler
    logger.add(
        log_file,
        level=log_level,
        format=log_format,
        rotation="10 MB",  # Rotate when file reaches 10MB
        retention="1 week",  # Keep logs for 1 week
        encoding="utf-8"
    )
    
    logger.info(f"Logger initialized. Level: {log_level}, File: {log_file}")


def get_logger(name: str = "object_detection"):
    """
    Get logger instance for a specific module
    
    Args:
        name: Logger name (usually module name)
        
    Returns:
        Logger instance
    """
    return logger.bind(name=name)
