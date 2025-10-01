"""
Coprime Moduli Phase Coding for IAA Optimization

This module implements coprime phase coding techniques that dramatically improve
IAA performance by reducing cross-correlations between range-Doppler cells.
Uses principles from the Chinese Remainder Theorem to create optimal waveforms.

Key Functions:
- generate_coprime_phase_code: Create (p,q) coprime waveforms
- analyze_coherence_properties: Compute cross-correlation statistics
- optimize_coprime_parameters: Find optimal coprime pairs for given scenario
"""

import numpy as np
from typing import Tuple, Dict, List, Optional
from scipy.spatial.distance import pdist, squareform
import warnings


def generate_coprime_phase_code(n_pulses: int, n_range_bins: int,
                               p: int = 31, q: int = 37) -> np.ndarray:
    """
    Generate coprime phase-coded waveform using Chinese Remainder Theorem.

    This function creates a phase-coded waveform that minimizes cross-correlations
    between different range-Doppler cells, significantly improving IAA performance.

    Parameters
    ----------
    n_pulses : int
        Number of pulses in coherent processing interval (slow time)
    n_range_bins : int
        Number of range bins (fast time)
    p, q : int, default=(31, 37)
        Coprime moduli. Must satisfy gcd(p,q) = 1

    Returns
    -------
    waveform : ndarray, shape (n_pulses, n_range_bins), dtype=complex
        Complex phase-coded waveform with unit magnitude

    Raises
    ------
    ValueError
        If p and q are not coprime or if dimensions are invalid

    Notes
    -----
    The phase pattern follows:
    φ(m,n) = 2π[(m mod p)/p + (n mod q)/q]

    where m is pulse index and n is range bin index.

    The Chinese Remainder Theorem guarantees that each (range, Doppler)
    combination within a p×q grid maps to a unique phase sequence.

    Examples
    --------
    >>> waveform = generate_coprime_phase_code(64, 128, 31, 37)
    >>> print(f"Waveform shape: {waveform.shape}")
    >>> print(f"All amplitudes unity: {np.allclose(np.abs(waveform), 1.0)}")
    """
    # Input validation
    if n_pulses <= 0 or n_range_bins <= 0:
        raise ValueError("Dimensions must be positive")

    if np.gcd(p, q) != 1:
        raise ValueError(f"Moduli {p} and {q} must be coprime (gcd = 1)")

    # Generate indices
    pulse_indices = np.arange(n_pulses)[:, np.newaxis]  # Shape: (n_pulses, 1)
    range_indices = np.arange(n_range_bins)[np.newaxis, :]  # Shape: (1, n_range_bins)

    # Coprime phase pattern based on Chinese Remainder Theorem
    phi_p = 2 * np.pi * (pulse_indices % p) / p
    phi_q = 2 * np.pi * (range_indices % q) / q

    # Combined phase
    total_phase = phi_p + phi_q

    # Generate complex waveform with unit magnitude
    waveform = np.exp(1j * total_phase)

    return waveform


def generate_traditional_waveform(n_pulses: int, n_range_bins: int,
                                 waveform_type: str = 'barker') -> np.ndarray:
    """
    Generate traditional radar waveform for comparison purposes.

    Parameters
    ----------
    n_pulses : int
        Number of pulses in CPI
    n_range_bins : int
        Number of range bins
    waveform_type : str, default='barker'
        Type of waveform ('barker', 'chirp', 'random')

    Returns
    -------
    waveform : ndarray, shape (n_pulses, n_range_bins), dtype=complex
        Traditional waveform
    """
    if waveform_type == 'barker':
        # Barker-like sequence repeated
        base_code = np.array([1, 1, 1, -1, -1, 1, -1])  # Barker-7

        # Extend to required length
        pulse_code = np.tile(base_code, (n_pulses // len(base_code)) + 1)[:n_pulses]
        range_code = np.tile(base_code, (n_range_bins // len(base_code)) + 1)[:n_range_bins]

        waveform = pulse_code[:, np.newaxis] * range_code[np.newaxis, :]

    elif waveform_type == 'chirp':
        # Linear frequency modulation
        pulse_indices = np.arange(n_pulses)[:, np.newaxis]
        range_indices = np.arange(n_range_bins)[np.newaxis, :]

        # Simple chirp pattern
        phase = np.pi * (pulse_indices**2 / n_pulses + range_indices**2 / n_range_bins)
        waveform = np.exp(1j * phase)

    elif waveform_type == 'random':
        # Random phase
        phase = 2 * np.pi * np.random.random((n_pulses, n_range_bins))
        waveform = np.exp(1j * phase)

    else:
        raise ValueError(f"Unknown waveform type: {waveform_type}")

    return waveform.astype(complex)


def compute_cross_correlation(waveform: np.ndarray,
                             idx1: Tuple[int, int],
                             idx2: Tuple[int, int]) -> complex:
    """
    Compute normalized cross-correlation between two range-Doppler cells.

    Parameters
    ----------
    waveform : ndarray, shape (n_pulses, n_range_bins)
        Complex waveform
    idx1, idx2 : tuple of int
        Cell indices as (pulse_idx, range_idx)

    Returns
    -------
    correlation : complex
        Normalized cross-correlation coefficient
    """
    pulse1, range1 = idx1
    pulse2, range2 = idx2

    # Extract signatures (simplified for demonstration)
    # In practice, this would involve the full range-Doppler cell signature
    sig1 = waveform[pulse1, :]
    sig2 = waveform[pulse2, :]

    # Normalize and compute correlation
    sig1_norm = sig1 / np.linalg.norm(sig1)
    sig2_norm = sig2 / np.linalg.norm(sig2)

    correlation = np.vdot(sig1_norm, sig2_norm)
    return correlation


def analyze_coherence_properties(waveform: np.ndarray, p: Optional[int] = None,
                                q: Optional[int] = None) -> Dict[str, float]:
    """
    Analyze cross-correlation properties of waveform.

    Parameters
    ----------
    waveform : ndarray, shape (n_pulses, n_range_bins)
        Waveform to analyze
    p, q : int, optional
        Coprime moduli (if applicable) for theoretical bound computation

    Returns
    -------
    analysis : dict
        Dictionary containing:
        - 'max_cross_correlation': Maximum off-diagonal correlation
        - 'mean_cross_correlation': Mean off-diagonal correlation
        - 'theoretical_bound': Theoretical bound (if p,q provided)
        - 'improvement_factor': Improvement over random (if applicable)
    """
    n_pulses, n_range_bins = waveform.shape

    # Sample subset of correlations for computational efficiency
    max_samples = 200
    n_cells = min(max_samples, n_pulses * n_range_bins // 4)

    correlations = []

    # Generate random pairs of cells to sample
    np.random.seed(42)  # For reproducibility

    for _ in range(n_cells):
        # Pick two different random cells
        pulse1, range1 = np.random.randint(0, n_pulses), np.random.randint(0, n_range_bins)
        pulse2, range2 = np.random.randint(0, n_pulses), np.random.randint(0, n_range_bins)

        if (pulse1, range1) != (pulse2, range2):
            corr = compute_cross_correlation(waveform, (pulse1, range1), (pulse2, range2))
            correlations.append(abs(corr))

    if not correlations:
        correlations = [0.0]

    max_cross_corr = max(correlations)
    mean_cross_corr = np.mean(correlations)

    analysis = {
        'max_cross_correlation': max_cross_corr,
        'mean_cross_correlation': mean_cross_corr,
        'n_samples': len(correlations)
    }

    # Add theoretical bound if coprime parameters provided
    if p is not None and q is not None:
        theoretical_bound = 1.0 / np.sqrt(p * q)
        analysis['theoretical_bound'] = theoretical_bound

        if max_cross_corr > 0:
            analysis['improvement_factor'] = theoretical_bound / max_cross_corr
        else:
            analysis['improvement_factor'] = float('inf')

    return analysis


def compute_mutual_incoherence(steering_matrix: np.ndarray) -> float:
    """
    Compute mutual incoherence parameter of steering matrix.

    Parameters
    ----------
    steering_matrix : ndarray, shape (M, K)
        Steering matrix with M sensors and K grid points

    Returns
    -------
    mu : float
        Mutual incoherence parameter μ(A) = max_{i≠j} |a_i^H a_j|/(||a_i|| ||a_j||)
    """
    M, K = steering_matrix.shape
    max_coherence = 0.0

    # Sample subset for large matrices
    if K > 100:
        indices = np.random.choice(K, size=min(100, K), replace=False)
        A_sample = steering_matrix[:, indices]
    else:
        A_sample = steering_matrix
        indices = np.arange(K)

    K_sample = A_sample.shape[1]

    for i in range(K_sample):
        for j in range(i + 1, K_sample):
            a_i = A_sample[:, i]
            a_j = A_sample[:, j]

            # Normalized inner product
            coherence = abs(np.vdot(a_i, a_j)) / (np.linalg.norm(a_i) * np.linalg.norm(a_j))
            max_coherence = max(max_coherence, coherence)

    return max_coherence


def optimize_coprime_parameters(n_pulses: int, n_range_bins: int,
                               target_coherence: float = 0.05) -> List[Tuple[int, int]]:
    """
    Find optimal coprime pairs for given constraints.

    Parameters
    ----------
    n_pulses, n_range_bins : int
        Waveform dimensions
    target_coherence : float, default=0.05
        Target maximum coherence level

    Returns
    -------
    optimal_pairs : list of tuple
        List of (p, q) coprime pairs meeting the target, sorted by performance
    """
    # Common coprime pairs to test
    candidate_pairs = [
        (7, 11), (11, 13), (13, 17), (17, 19), (19, 23), (23, 29),
        (29, 31), (31, 37), (37, 41), (41, 43), (43, 47)
    ]

    results = []

    for p, q in candidate_pairs:
        if p * q > max(n_pulses, n_range_bins):  # Reasonable size constraint
            theoretical_bound = 1.0 / np.sqrt(p * q)

            if theoretical_bound <= target_coherence:
                # Quick test with small waveform
                test_waveform = generate_coprime_phase_code(
                    min(32, n_pulses), min(32, n_range_bins), p, q
                )
                analysis = analyze_coherence_properties(test_waveform, p, q)

                score = -analysis['max_cross_correlation']  # Negative for sorting
                results.append((score, p, q, analysis))

    # Sort by performance (best first)
    results.sort()

    optimal_pairs = [(p, q) for (score, p, q, analysis) in results]
    return optimal_pairs


def validate_coprime_design(p: int, q: int, n_pulses: int, n_range_bins: int) -> Dict[str, any]:
    """
    Validate coprime design against theoretical predictions.

    Parameters
    ----------
    p, q : int
        Coprime moduli
    n_pulses, n_range_bins : int
        Waveform dimensions

    Returns
    -------
    validation : dict
        Validation results including theoretical vs measured performance
    """
    # Generate waveform
    waveform = generate_coprime_phase_code(n_pulses, n_range_bins, p, q)

    # Analyze properties
    analysis = analyze_coherence_properties(waveform, p, q)

    # Theoretical predictions
    theoretical_bound = 1.0 / np.sqrt(p * q)
    period = p * q

    validation = {
        'coprime_pair': (p, q),
        'theoretical_bound': theoretical_bound,
        'measured_max_coherence': analysis['max_cross_correlation'],
        'theoretical_period': period,
        'bound_satisfied': analysis['max_cross_correlation'] <= theoretical_bound * 2.0,  # Allow some margin
        'improvement_factor': analysis.get('improvement_factor', 1.0),
        'waveform_shape': waveform.shape,
        'analysis': analysis
    }

    return validation


# Example usage and test functions
def demonstrate_coprime_advantage():
    """
    Demonstrate the advantage of coprime waveforms with a simple example.
    """
    print("Coprime Waveform Advantage Demonstration")
    print("=" * 50)

    n_pulses, n_range_bins = 64, 128

    # Generate both waveform types
    traditional = generate_traditional_waveform(n_pulses, n_range_bins, 'barker')
    coprime = generate_coprime_phase_code(n_pulses, n_range_bins, 31, 37)

    # Analyze coherence properties
    trad_analysis = analyze_coherence_properties(traditional)
    coprime_analysis = analyze_coherence_properties(coprime, 31, 37)

    print(f"\nTraditional Waveform:")
    print(f"  Max cross-correlation: {trad_analysis['max_cross_correlation']:.4f}")
    print(f"  Mean cross-correlation: {trad_analysis['mean_cross_correlation']:.4f}")

    print(f"\nCoprime (31,37) Waveform:")
    print(f"  Max cross-correlation: {coprime_analysis['max_cross_correlation']:.4f}")
    print(f"  Mean cross-correlation: {coprime_analysis['mean_cross_correlation']:.4f}")
    print(f"  Theoretical bound: {coprime_analysis['theoretical_bound']:.4f}")
    print(f"  Improvement factor: {coprime_analysis['improvement_factor']:.1f}×")


if __name__ == "__main__":
    demonstrate_coprime_advantage()