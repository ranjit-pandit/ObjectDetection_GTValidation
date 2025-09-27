"""
Setup script for Object Detection Ground Truth Validation package

Developed by: Ranjit Ajay Pandit
Date: January 2025
Email: er.ranjitpandit@gmail.com
"""

from setuptools import setup, find_packages
from pathlib import Path

# Read README
this_directory = Path(__file__).parent
long_description = (this_directory / "README.md").read_text()

# Read requirements
requirements = []
with open("requirements.txt", "r") as f:
    requirements = [line.strip() for line in f if line.strip() and not line.startswith("#")]

setup(
    name="object-detection-gt-validation",
    version="1.0.0",
    author="Ranjit Ajay Pandit",
    author_email="er.ranjitpandit@gmail.com",
    description="Comprehensive validation framework for object detection models against ground truth annotations",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/your-repo/object-detection-gt-validation",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Image Recognition",
    ],
    keywords="object detection, computer vision, validation, ground truth, YOLO, IoU, mAP",
    python_requires=">=3.8",
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "pytest-cov>=4.0.0",
            "black>=22.0.0",
            "flake8>=4.0.0",
            "mypy>=0.950",
            "sphinx>=4.0.0",
        ],
        "gpu": [
            "torch>=1.12.0",
            "torchvision>=0.13.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "od-gt-validate=src.main:main",
        ],
    },
    include_package_data=True,
    zip_safe=False,
    project_urls={
        "Bug Reports": "https://github.com/your-repo/object-detection-gt-validation/issues",
        "Source": "https://github.com/your-repo/object-detection-gt-validation",
        "Documentation": "https://object-detection-gt-validation.readthedocs.io/",
    },
)
