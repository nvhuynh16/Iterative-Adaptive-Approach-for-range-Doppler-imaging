"""
Synthetic Data Generation for IAA Testing

This module provides utilities for generating realistic radar data with
known ground truth for algorithm validation and performance analysis.
"""

import numpy as np
from typing import Tuple, Optional


def generate_sparse_targets(target_angles: np.ndarray,
                           n_elements: int,
                           snr_db: float,
                           target_powers: Optional[np.ndarray] = None,
                           grid_angles: Optional[np.ndarray] = None,
                           waveform_type: str = 'traditional',
                           auto_grid: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate synthetic radar data with sparse targets.

    Parameters
    ----------
    target_angles : ndarray
        True target angles in radians
    n_elements : int
        Number of array elements
    snr_db : float
        Signal-to-noise ratio in dB
    target_powers : ndarray, optional
        Relative target powers (default: all equal)
    grid_angles : ndarray, optional
        Angular grid for steering matrix (default: auto-generated based on array)
    waveform_type : str, default='traditional'
        Waveform type ('traditional', 'coprime_31_37', 'barker')
    auto_grid : bool, default=True
        Auto-generate grid spacing based on array beamwidth for good conditioning

    Returns
    -------
    data : ndarray, shape (n_elements,)
        Synthetic radar observations
    steering_matrix : ndarray, shape (n_elements, n_grid)
        Steering matrix for processing
    """
    if grid_angles is None:
        if auto_grid:
            # Calculate appropriate grid spacing based on array beamwidth
            array_aperture = (n_elements - 1) * 0.5  # in wavelengths
            beamwidth_rad = 0.88 / array_aperture  # 3dB beamwidth

            # Use grid spacing of ~beamwidth/2 for good resolution without over-conditioning
            grid_spacing = beamwidth_rad / 2
            n_grid_points = int(np.pi / grid_spacing) + 1  # From -π/2 to π/2

            # Ensure reasonable bounds (not too few, not too many points)
            n_grid_points = max(31, min(n_grid_points, 181))

            # Avoid endpoint singularities at ±90° where steering vectors become identical
            angle_range = np.pi * 0.9  # Use ±81° instead of ±90°
            grid_angles = np.linspace(-angle_range/2, angle_range/2, n_grid_points)

            print(f"Auto-generated grid: {n_grid_points} points, "
                  f"spacing={np.degrees(grid_spacing):.1f}°, "
                  f"beamwidth={np.degrees(beamwidth_rad):.1f}°")
        else:
            # Default fine grid (may cause conditioning issues)
            # Avoid ±90° endpoints to prevent steering vector singularities
            angle_range = np.pi * 0.9  # ±81°
            grid_angles = np.linspace(-angle_range/2, angle_range/2, 181)

    if target_powers is None:
        target_powers = np.ones(len(target_angles))

    # Generate steering matrix
    steering_matrix = generate_test_steering_vectors(n_elements, grid_angles)

    # Initialize observation
    observation = np.zeros(n_elements, dtype=complex)

    # Add targets
    snr_linear = 10**(snr_db / 10.0)

    for angle, power in zip(target_angles, target_powers):
        # Find closest grid point
        idx = np.argmin(np.abs(grid_angles - angle))

        # Generate target signal with random phase
        phase = np.random.uniform(0, 2*np.pi)
        amplitude = np.sqrt(power * snr_linear)

        if waveform_type == 'coprime_31_37':
            # Apply coprime phase modulation (simplified)
            coprime_phase = generate_coprime_phase_modulation(n_elements, 31, 37)
            target_signal = amplitude * steering_matrix[:, idx] * np.exp(1j * phase) * coprime_phase
        else:
            target_signal = amplitude * steering_matrix[:, idx] * np.exp(1j * phase)

        observation += target_signal

    # Add noise (power normalized to 1)
    noise = np.sqrt(0.5) * (np.random.randn(n_elements) + 1j*np.random.randn(n_elements))
    observation += noise

    return observation, steering_matrix


def generate_test_steering_vectors(n_elements: int, angles: np.ndarray) -> np.ndarray:
    """Generate normalized steering vectors for uniform linear array."""
    element_positions = np.arange(n_elements) * 0.5
    steering_matrix = np.zeros((n_elements, len(angles)), dtype=complex)

    for i, angle in enumerate(angles):
        phase_shifts = 2j * np.pi * element_positions * np.sin(angle)
        steering_vector = np.exp(phase_shifts)
        # Normalize to unit length for proper mutual incoherence calculation
        steering_matrix[:, i] = steering_vector / np.linalg.norm(steering_vector)

    return steering_matrix


def generate_coprime_phase_modulation(n_elements: int, p: int, q: int) -> np.ndarray:
    """Generate coprime phase modulation for array elements."""
    element_indices = np.arange(n_elements)
    phase = 2 * np.pi * ((element_indices % p) / p + (element_indices % q) / q)
    return np.exp(1j * phase)


def generate_dense_targets(n_targets: int,
                          angular_span: float,
                          center_angle: float,
                          n_elements: int,
                          snr_db: float) -> Tuple[np.ndarray, np.ndarray]:
    """Generate synthetic data with many closely-spaced targets."""
    # Generate target angles
    if n_targets == 1:
        target_angles = np.array([center_angle])
    else:
        target_angles = np.linspace(
            center_angle - angular_span/2,
            center_angle + angular_span/2,
            n_targets
        )

    # Use equal power targets
    target_powers = np.ones(n_targets)

    return generate_sparse_targets(target_angles, n_elements, snr_db, target_powers)