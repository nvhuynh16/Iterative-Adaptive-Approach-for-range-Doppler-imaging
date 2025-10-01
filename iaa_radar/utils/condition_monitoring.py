"""
Mathematical Condition Monitoring for IAA Performance Assessment

This module provides real-time assessment of the mathematical conditions that
govern IAA algorithm performance, enabling prediction of convergence behavior
and detection of failure modes before they occur.

The three fundamental conditions monitored are:
1. Restricted Eigenvalue Condition - steering vector separability
2. Mutual Incoherence Condition - cross-correlation between dictionary atoms
3. Minimum Signal Strength Condition - SNR-dependent detectability threshold

Functions:
    assess_restricted_eigenvalue: Evaluate RE condition for target support
    compute_mutual_incoherence: Calculate mutual incoherence parameter μ(A)
    estimate_minimum_beta: Determine minimum detectable signal strength
    monitor_convergence_conditions: Real-time condition assessment during IAA
    predict_performance: Performance prediction based on mathematical conditions
"""

import numpy as np
import warnings
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from scipy.linalg import eigvals, svd


@dataclass
class ConditionAssessment:
    """Container for mathematical condition assessment results."""
    restricted_eigenvalue_satisfied: bool
    mutual_incoherence_satisfied: bool
    minimum_signal_satisfied: bool
    overall_prediction: str
    condition_details: Dict[str, float]
    recommended_action: str


def assess_restricted_eigenvalue(steering_matrix: np.ndarray,
                                support_indices: Optional[np.ndarray] = None,
                                sparsity_level: Optional[int] = None) -> Dict[str, float]:
    """
    Assess the Restricted Eigenvalue condition for IAA performance.

    The RE condition requires that submatrices corresponding to sparse supports
    maintain sufficient eigenvalue separation: λ_min(A_S^H A_S) ≥ γ|S|

    Parameters
    ----------
    steering_matrix : ndarray, shape (M, K)
        Full steering matrix
    support_indices : ndarray, optional
        Known support set indices. If None, worst-case analysis performed
    sparsity_level : int, optional
        Expected sparsity level. If None, estimated from problem size

    Returns
    -------
    re_assessment : dict
        Dictionary containing RE condition analysis
    """
    M, K = steering_matrix.shape

    if sparsity_level is None:
        sparsity_level = min(M // 4, 5)  # Conservative estimate

    if support_indices is not None:
        # Evaluate specific support
        A_support = steering_matrix[:, support_indices]
        gram_matrix = A_support.conj().T @ A_support
        eigenvals = eigvals(gram_matrix)

        min_eigenval = np.min(np.real(eigenvals))
        support_size = len(support_indices)

        # RE constant (empirical threshold)
        gamma = 0.1  # Typical value for radar arrays
        re_threshold = gamma * support_size

        re_satisfied = min_eigenval >= re_threshold

        return {
            'min_eigenvalue': min_eigenval,
            're_threshold': re_threshold,
            're_constant': gamma,
            'support_size': support_size,
            're_satisfied': re_satisfied,
            'condition_margin': min_eigenval - re_threshold
        }

    else:
        # Worst-case analysis over all possible supports of given sparsity
        worst_case_eigenval = np.inf
        worst_support = None

        # Sample random supports (computationally tractable approximation)
        n_samples = min(100, K // sparsity_level)

        for _ in range(n_samples):
            # Random support of specified size
            random_support = np.random.choice(K, size=sparsity_level, replace=False)
            A_support = steering_matrix[:, random_support]

            if A_support.shape[1] > 0:
                gram_matrix = A_support.conj().T @ A_support
                eigenvals = eigvals(gram_matrix)
                min_eigenval = np.min(np.real(eigenvals))

                if min_eigenval < worst_case_eigenval:
                    worst_case_eigenval = min_eigenval
                    worst_support = random_support

        gamma = 0.1
        re_threshold = gamma * sparsity_level
        re_satisfied = worst_case_eigenval >= re_threshold

        return {
            'worst_case_eigenvalue': worst_case_eigenval,
            're_threshold': re_threshold,
            're_constant': gamma,
            'sparsity_level': sparsity_level,
            're_satisfied': re_satisfied,
            'worst_support': worst_support,
            'samples_tested': n_samples
        }


def compute_mutual_incoherence(steering_matrix: np.ndarray) -> Dict[str, float]:
    """
    Compute mutual incoherence parameter μ(A) for steering matrix.

    The mutual incoherence parameter is defined as:
    μ(A) = max_{i≠j} |a_i^H a_j| / (||a_i||₂ ||a_j||₂)

    Parameters
    ----------
    steering_matrix : ndarray, shape (M, K)
        Steering matrix

    Returns
    -------
    incoherence_analysis : dict
        Mutual incoherence analysis results
    """
    M, K = steering_matrix.shape

    if K > 200:  # Computational limit for full pairwise analysis
        # Sample-based approximation
        n_samples = 500
        max_coherence = 0.0

        for _ in range(n_samples):
            i, j = np.random.choice(K, size=2, replace=False)
            a_i = steering_matrix[:, i]
            a_j = steering_matrix[:, j]

            coherence = np.abs(np.vdot(a_i, a_j)) / (np.linalg.norm(a_i) * np.linalg.norm(a_j))
            max_coherence = max(max_coherence, coherence)

        analysis_type = 'sampled'

    else:
        # Full pairwise analysis
        max_coherence = 0.0
        worst_pair = (0, 1)

        for i in range(K):
            for j in range(i + 1, K):
                a_i = steering_matrix[:, i]
                a_j = steering_matrix[:, j]

                coherence = np.abs(np.vdot(a_i, a_j)) / (np.linalg.norm(a_i) * np.linalg.norm(a_j))

                if coherence > max_coherence:
                    max_coherence = coherence
                    worst_pair = (i, j)

        analysis_type = 'exhaustive'

    # Theoretical bounds
    # For uniform linear arrays: μ(A) ≈ 1/√M (best case)
    # For recovery of s sources: μ(A) < 1/(2s-1)

    theoretical_lower_bound = 1.0 / np.sqrt(M)

    return {
        'mutual_incoherence': max_coherence,
        'theoretical_lower_bound': theoretical_lower_bound,
        'incoherence_quality': theoretical_lower_bound / max_coherence if max_coherence > 0 else np.inf,
        'analysis_type': analysis_type,
        'matrix_dimensions': (M, K),
        'worst_pair': worst_pair if analysis_type == 'exhaustive' else None
    }


def estimate_minimum_beta(steering_matrix: np.ndarray,
                         noise_variance: float,
                         confidence_level: float = 0.95) -> Dict[str, float]:
    """
    Estimate minimum signal strength required for reliable detection.

    The β-min condition requires: β_min ≥ C * σ * √(log K)
    where C depends on array geometry and processing method.

    Parameters
    ----------
    steering_matrix : ndarray, shape (M, K)
        Steering matrix
    noise_variance : float
        Estimated noise variance σ²
    confidence_level : float, default=0.95
        Detection confidence level

    Returns
    -------
    beta_analysis : dict
        Minimum signal strength analysis
    """
    M, K = steering_matrix.shape
    sigma = np.sqrt(max(noise_variance, 1e-12))

    # Empirical constant for IAA (depends on array geometry)
    # Typical values: 2-5 for well-conditioned arrays
    C_factor = 3.0  # Conservative estimate

    # Theoretical minimum
    beta_min_theoretical = C_factor * sigma * np.sqrt(np.log(K))

    # Convert to SNR (dB)
    snr_min_db = 20 * np.log10(beta_min_theoretical / sigma)

    # Confidence intervals (approximate)
    confidence_factor = {0.90: 1.28, 0.95: 1.64, 0.99: 2.33}
    factor = confidence_factor.get(confidence_level, 1.64)

    beta_min_conservative = beta_min_theoretical * factor
    snr_min_conservative_db = 20 * np.log10(beta_min_conservative / sigma)

    return {
        'beta_min_theoretical': beta_min_theoretical,
        'beta_min_conservative': beta_min_conservative,
        'snr_min_db': snr_min_db,
        'snr_min_conservative_db': snr_min_conservative_db,
        'c_factor': C_factor,
        'confidence_level': confidence_level,
        'noise_sigma': sigma,
        'dictionary_size': K
    }


def monitor_convergence_conditions(steering_matrix: np.ndarray,
                                 observations: np.ndarray,
                                 current_power_estimates: Optional[np.ndarray] = None) -> ConditionAssessment:
    """
    Comprehensive real-time assessment of IAA convergence conditions.

    Parameters
    ----------
    steering_matrix : ndarray, shape (M, K)
        Steering matrix
    observations : ndarray, shape (M,) or (M, N)
        Current observations
    current_power_estimates : ndarray, optional
        Current IAA power estimates for support identification

    Returns
    -------
    assessment : ConditionAssessment
        Comprehensive condition assessment with recommendations
    """
    if observations.ndim == 1:
        observations = observations[:, np.newaxis]

    M, N = observations.shape
    K = steering_matrix.shape[1]

    # Estimate noise level
    if N > 1:
        # Multiple snapshots available
        sample_covariance = (observations @ observations.conj().T) / N
        eigenvals_cov = eigvals(sample_covariance)
        eigenvals_real = np.sort(np.real(eigenvals_cov))
        # Use smallest eigenvalues to estimate noise, but ensure positive
        noise_variance = max(np.mean(eigenvals_real[:M//2]), 1e-6)
    else:
        # Single snapshot - use simple variance estimate
        observation_power = np.mean(np.abs(observations.flatten())**2)
        # Assume noise is ~10% of total power for reasonable estimate
        noise_variance = observation_power * 0.1

    # Identify current support (if power estimates available)
    support_indices = None
    sparsity_level = None

    if current_power_estimates is not None:
        # Find significant peaks
        power_db = 10 * np.log10(np.maximum(current_power_estimates, 1e-12))
        threshold = np.percentile(power_db, 90)  # Top 10%
        support_indices = np.where(power_db > threshold)[0]
        sparsity_level = len(support_indices)

    # Assess each condition
    re_assessment = assess_restricted_eigenvalue(
        steering_matrix, support_indices, sparsity_level
    )

    incoherence_assessment = compute_mutual_incoherence(steering_matrix)

    beta_assessment = estimate_minimum_beta(
        steering_matrix, noise_variance
    )

    # Overall assessment
    re_satisfied = re_assessment.get('re_satisfied', False)

    # Mutual incoherence condition for detected sparsity level
    if sparsity_level is not None and sparsity_level > 0:
        incoherence_threshold = 1.0 / (2 * sparsity_level - 1)
        incoherence_satisfied = incoherence_assessment['mutual_incoherence'] < incoherence_threshold
    else:
        incoherence_satisfied = incoherence_assessment['mutual_incoherence'] < 0.5  # Conservative

    # Signal strength condition (estimate current SNR)
    signal_power = np.var(observations)
    estimated_snr_db = 10 * np.log10(signal_power / noise_variance)
    beta_satisfied = estimated_snr_db > beta_assessment['snr_min_conservative_db']

    # Overall prediction
    conditions_met = sum([re_satisfied, incoherence_satisfied, beta_satisfied])

    if conditions_met == 3:
        prediction = "EXCELLENT - All conditions satisfied"
        recommendation = "Proceed with standard IAA parameters"
    elif conditions_met == 2:
        prediction = "GOOD - Minor issues may occur"
        recommendation = "Monitor convergence, consider regularization"
    elif conditions_met == 1:
        prediction = "MARGINAL - Convergence issues likely"
        recommendation = "Use robust IAA variant or alternative method"
    else:
        prediction = "POOR - Algorithm failure expected"
        recommendation = "Use traditional beamforming or increase SNR"

    condition_details = {
        'restricted_eigenvalue': re_assessment.get('min_eigenvalue', re_assessment.get('worst_case_eigenvalue', 0)),
        'mutual_incoherence': incoherence_assessment['mutual_incoherence'],
        'estimated_snr_db': estimated_snr_db,
        'required_snr_db': beta_assessment['snr_min_conservative_db'],
        'sparsity_level': sparsity_level or 0,
        'noise_variance': noise_variance
    }

    return ConditionAssessment(
        restricted_eigenvalue_satisfied=re_satisfied,
        mutual_incoherence_satisfied=incoherence_satisfied,
        minimum_signal_satisfied=beta_satisfied,
        overall_prediction=prediction,
        condition_details=condition_details,
        recommended_action=recommendation
    )


def predict_performance(steering_matrix: np.ndarray,
                       target_angles: np.ndarray,
                       snr_db: float,
                       angle_grid: np.ndarray) -> Dict[str, any]:
    """
    Predict IAA performance based on mathematical conditions.

    Parameters
    ----------
    steering_matrix : ndarray, shape (M, K)
        Steering matrix
    target_angles : ndarray
        True target angles
    snr_db : float
        Signal-to-noise ratio in dB
    angle_grid : ndarray
        Angular grid for steering matrix

    Returns
    -------
    performance_prediction : dict
        Predicted performance metrics and reliability assessment
    """
    # Find support indices for true targets
    support_indices = []
    for angle in target_angles:
        idx = np.argmin(np.abs(angle_grid - angle))
        support_indices.append(idx)
    support_indices = np.array(support_indices)

    # Assess conditions
    re_result = assess_restricted_eigenvalue(steering_matrix, support_indices)
    incoherence_result = compute_mutual_incoherence(steering_matrix)

    noise_variance = 10**(-snr_db/10)  # Assuming unit signal power
    beta_result = estimate_minimum_beta(steering_matrix, noise_variance)

    # Predict convergence probability
    conditions = [
        re_result['re_satisfied'],
        incoherence_result['mutual_incoherence'] < 1.0 / (2 * len(target_angles) - 1),
        snr_db > beta_result['snr_min_conservative_db']
    ]

    convergence_probability = sum(conditions) / 3.0

    # Predict localization accuracy (Cramér-Rao-like bound)
    if convergence_probability > 0.5:
        # Approximate CRLB for angle estimation
        M = steering_matrix.shape[0]
        snr_linear = 10**(snr_db/10)

        # Simplified bound: scales as 1/(SNR * √M)
        theoretical_std_rad = 1.0 / (snr_linear * np.sqrt(M))

        # IAA typically achieves 2-5x CRLB (depending on conditions)
        iaa_efficiency = 0.2 if convergence_probability > 0.8 else 0.05
        predicted_std_rad = theoretical_std_rad / iaa_efficiency
        predicted_std_deg = np.degrees(predicted_std_rad)
    else:
        predicted_std_deg = np.inf

    return {
        'convergence_probability': convergence_probability,
        'predicted_localization_std_deg': predicted_std_deg,
        'conditions_satisfied': sum(conditions),
        'limiting_factor': _identify_limiting_factor(conditions, re_result, incoherence_result, beta_result),
        'recommended_snr_margin_db': max(0, beta_result['snr_min_conservative_db'] - snr_db + 3),
        'condition_assessments': {
            'restricted_eigenvalue': re_result,
            'mutual_incoherence': incoherence_result,
            'minimum_beta': beta_result
        }
    }


def _identify_limiting_factor(conditions: List[bool],
                            re_result: Dict,
                            incoherence_result: Dict,
                            beta_result: Dict) -> str:
    """Identify the most limiting factor for IAA performance."""
    if not conditions[0]:  # RE condition
        return f"Target separation too small (eigenvalue: {re_result['min_eigenvalue']:.3f})"
    elif not conditions[1]:  # Mutual incoherence
        return f"Poor array coherence (μ = {incoherence_result['mutual_incoherence']:.3f})"
    elif not conditions[2]:  # Beta-min
        return f"Insufficient SNR (need {beta_result['snr_min_conservative_db']:.1f} dB)"
    else:
        return "All conditions satisfied"