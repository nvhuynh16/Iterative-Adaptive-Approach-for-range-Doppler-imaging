"""
Utility Functions and Helper Classes

This module provides utility functions and helper classes for:
- Synthetic data generation for testing and validation
- Performance metrics computation
- Mathematical utilities and helpers
- Visualization tools
- Signal processing utilities

Classes:
    SyntheticDataGenerator: Generate synthetic radar data for testing
    PerformanceMetrics: Compute performance metrics
    MathUtils: Mathematical utility functions
    PlotUtils: Visualization utilities
"""

from .synthetic_data import generate_sparse_targets, generate_dense_targets, generate_test_steering_vectors
from .performance_metrics import (
    compute_detection_probability, compute_localization_error,
    compute_detection_metrics, compute_resolution_performance,
    compute_snr_threshold
)

__all__ = [
    'generate_sparse_targets',
    'generate_dense_targets',
    'generate_test_steering_vectors',
    'compute_detection_probability',
    'compute_localization_error',
    'compute_detection_metrics',
    'compute_resolution_performance',
    'compute_snr_threshold'
]