"""
Iterative Adaptive Approach (IAA) Algorithms Module

This module contains the core IAA implementations and related algorithms:
- Core IAA algorithm with weighted least squares foundation
- Sparse-aware IAA variants
- Robust IAA implementations
- Traditional methods for comparison (FFT, MUSIC, ESPRIT)

Classes:
    IterativeAdaptiveApproach: Main IAA algorithm implementation
    SparseIAA: Sparsity-aware IAA variant
    RegularizedIAA: Regularized IAA for low SNR robustness
    WeightedIAA: Weighted IAA implementation
    RobustIAA: Robust IAA for heavy-tailed noise
"""

from .iaa_core import IterativeAdaptiveApproach, IAAResult
from .traditional_methods import (
    FFTSpectralEstimator, MUSICEstimator, ESPRITEstimator,
    CaponBeamformer, matched_filter_beamforming
)

# Import coprime waveform functions
from .coprime_waveforms import (
    generate_coprime_phase_code, generate_traditional_waveform,
    analyze_coherence_properties
)

__all__ = [
    'IterativeAdaptiveApproach',
    'IAAResult',
    'FFTSpectralEstimator',
    'MUSICEstimator',
    'ESPRITEstimator',
    'CaponBeamformer',
    'matched_filter_beamforming',
    'generate_coprime_phase_code',
    'generate_traditional_waveform',
    'analyze_coherence_properties'
]