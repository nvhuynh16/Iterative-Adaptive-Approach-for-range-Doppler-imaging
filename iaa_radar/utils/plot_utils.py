"""
Visualization and Plotting Utilities

Provides plotting and visualization tools for IAA radar results.
Note: Matplotlib import is optional to avoid dependencies.
"""

import numpy as np
from typing import Optional, Dict, Any
import warnings

try:
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False
    warnings.warn("Matplotlib not available. Plotting functions will be disabled.")


class PlotUtils:
    """Plotting and visualization utilities."""
    
    @staticmethod
    def plot_power_spectrum(spectrum: np.ndarray, grid: np.ndarray, 
                          title: str = "Power Spectrum", 
                          xlabel: str = "Angle (rad)",
                          ylabel: str = "Power (dB)") -> None:
        """Plot power spectrum."""
        if not MATPLOTLIB_AVAILABLE:
            print("Matplotlib not available - cannot plot")
            return
            
        spectrum_db = 10 * np.log10(spectrum + 1e-12)
        plt.figure(figsize=(10, 6))
        plt.plot(grid, spectrum_db)
        plt.xlabel(xlabel)
        plt.ylabel(ylabel)
        plt.title(title)
        plt.grid(True)
        plt.show()
    
    @staticmethod
    def plot_range_doppler_map(rd_map: np.ndarray,
                              range_axis: np.ndarray,
                              doppler_axis: np.ndarray,
                              title: str = "Range-Doppler Map") -> None:
        """Plot range-Doppler map."""
        if not MATPLOTLIB_AVAILABLE:
            print("Matplotlib not available - cannot plot")
            return
            
        plt.figure(figsize=(12, 8))
        plt.imshow(10 * np.log10(np.abs(rd_map) + 1e-12), 
                  aspect='auto', origin='lower',
                  extent=[doppler_axis[0], doppler_axis[-1], 
                         range_axis[0], range_axis[-1]])
        plt.colorbar(label='Power (dB)')
        plt.xlabel('Doppler (Hz)')
        plt.ylabel('Range (m)')
        plt.title(title)
        plt.show()