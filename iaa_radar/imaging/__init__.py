"""
Range-Doppler Radar Imaging Module

This module provides range-Doppler radar imaging functionality:
- Complete range-Doppler processing pipeline
- Pulse compression and matched filtering
- Doppler processing and FFT operations
- Cross-ambiguity function computation
- Coherent processing interval management

Classes:
    RangeDopplerProcessor: Main range-Doppler processing class
    PulseCompressor: Pulse compression implementation
    DopplerProcessor: Doppler processing functionality
    CrossAmbiguityFunction: Cross-ambiguity function computation
    CoherentProcessingInterval: CPI management
"""

from .range_doppler import (
    RangeDopplerProcessor,
    PulseCompressor,
    DopplerProcessor,
    CrossAmbiguityFunction,
    CoherentProcessingInterval
)

__all__ = [
    'RangeDopplerProcessor',
    'PulseCompressor',
    'DopplerProcessor',
    'CrossAmbiguityFunction',
    'CoherentProcessingInterval'
]