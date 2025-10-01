"""
Mathematical Utility Functions

Provides common mathematical operations and conversions used throughout
the IAA radar library.
"""

import numpy as np
from typing import Union


class MathUtils:
    """Mathematical utility functions."""
    
    @staticmethod
    def db_to_linear(db_value: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """Convert dB to linear scale."""
        return 10**(db_value / 10)
    
    @staticmethod
    def linear_to_db(linear_value: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """Convert linear to dB scale."""
        return 10 * np.log10(linear_value + 1e-12)
    
    @staticmethod
    def normalize_angles(angles: np.ndarray) -> np.ndarray:
        """Normalize angles to [-π, π] range."""
        return np.mod(angles + np.pi, 2*np.pi) - np.pi