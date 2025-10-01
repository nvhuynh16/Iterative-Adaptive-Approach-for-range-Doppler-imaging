"""
Iterative Adaptive Approach (IAA) Radar Signal Processing Library

A professional Python implementation of the Iterative Adaptive Approach for
range-Doppler radar imaging, demonstrating sparsity advantages and low SNR limitations.

This library provides:
- Core IAA algorithms with NumPy/SciPy style documentation
- Range-Doppler imaging functionality
- Sparse signal processing capabilities
- Performance analysis and validation tools
- Comprehensive examples and unit tests

Example:
    >>> import iaa_radar
    >>> from iaa_radar.algorithms import IterativeAdaptiveApproach
    >>> from iaa_radar.imaging import RangeDopplerProcessor
    >>>
    >>> # Create IAA instance
    >>> iaa = IterativeAdaptiveApproach(steering_vectors=A)
    >>> result = iaa.fit(radar_data)
    >>>
    >>> # Process range-Doppler data
    >>> processor = RangeDopplerProcessor()
    >>> rd_map = processor.process(pulse_data)

Authors: Claude AI & User
License: MIT
"""

__version__ = "1.0.0"
__author__ = "Radar Experts"
__email__ = "radar.experts@example.com"

# Import main classes for convenient access
from iaa_radar.algorithms.iaa_core import IterativeAdaptiveApproach
from iaa_radar.imaging.range_doppler import RangeDopplerProcessor

# Define what gets imported with "from iaa_radar import *"
__all__ = [
    'IterativeAdaptiveApproach',
    'RangeDopplerProcessor',
    '__version__'
]