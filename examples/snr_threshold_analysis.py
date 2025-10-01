"""
SNR Threshold Analysis for IAA

This module demonstrates the sharp SNR threshold effect in IAA performance.
Validates the theoretical prediction that IAA exhibits a performance cliff
around 5-8 dB SNR below which the algorithm fails catastrophically.

Generates plots showing:
1. Detection probability vs SNR
2. Localization RMSE vs SNR
3. Convergence rate vs SNR
4. Comparison with matched filter performance
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple
import sys
import os

# Add the parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from iaa_radar.algorithms.iaa_core import IterativeAdaptiveApproach
from iaa_radar.algorithms.traditional_methods import matched_filter_beamforming
from iaa_radar.utils.synthetic_data import generate_sparse_targets
from iaa_radar.utils.performance_metrics import (
    compute_detection_metrics,
    compute_localization_error
)


def analyze_iaa_snr_threshold(snr_range: np.ndarray = None,
                              n_trials: int = 100) -> Tuple[np.ndarray, Dict[str, List[float]]]:
    """
    Comprehensive analysis of IAA SNR threshold behavior.

    Parameters
    ----------
    snr_range : ndarray, optional
        SNR values to test in dB. Default: -10 to 25 dB
    n_trials : int, default=100
        Number of Monte Carlo trials per SNR point

    Returns
    -------
    snr_values : ndarray
        SNR values tested
    metrics : dict
        Dictionary containing performance metrics for each SNR
    """
    if snr_range is None:
        snr_range = np.arange(-10, 26, 2)  # -10 to 24 dB in 2 dB steps

    # Fixed sparse scenario for consistency
    target_angles = np.array([-0.4, 0.3])  # radians, well-separated targets
    n_elements = 16
    angles_grid = np.linspace(-np.pi/2, np.pi/2, 181)

    metrics = {
        'probability_detection': [],
        'localization_rmse': [],
        'convergence_rate': [],
        'mean_iterations': [],
        'condition_number': []
    }

    print("Analyzing IAA SNR threshold behavior...")
    print("Target scenario: 2 targets at -0.4 and 0.3 radians")
    print(f"Array: {n_elements} elements, {len(angles_grid)} grid points")
    print(f"Trials per SNR: {n_trials}")

    for i, snr_db in enumerate(snr_range):
        print(f"\nTesting SNR: {snr_db} dB ({i+1}/{len(snr_range)})")

        trial_results = []
        convergence_count = 0
        iteration_counts = []
        condition_numbers = []

        for trial in range(n_trials):
            try:
                # Generate synthetic data
                data, steering_matrix = generate_sparse_targets(
                    target_angles, n_elements, snr_db, grid_angles=angles_grid
                )

                # Monitor condition number
                R_sample = np.cov(data) if data.shape[1] > 1 else np.outer(data.flatten(), data.conj().flatten())
                condition_numbers.append(np.linalg.cond(R_sample))

                # Run IAA
                iaa = IterativeAdaptiveApproach(steering_matrix,
                                              max_iterations=200,
                                              convergence_tol=1e-6)
                result = iaa.fit(data)

                # Analyze results
                trial_result = {
                    'converged': result.converged,
                    'iterations': result.n_iterations,
                    'detections': 0,
                    'localization_error': np.inf,
                    'detected_angles': []
                }

                if result.converged:
                    convergence_count += 1
                    iteration_counts.append(result.n_iterations)

                    # Count detections above threshold
                    peaks = result.find_peaks(threshold_db=6.0)
                    trial_result['detections'] = len(peaks)
                    trial_result['detected_angles'] = angles_grid[peaks] if len(peaks) > 0 else []

                    # Compute localization error if we detected the right number
                    if len(peaks) == len(target_angles):
                        detected_angles = angles_grid[peaks]
                        error = compute_localization_error(detected_angles, target_angles)
                        trial_result['localization_error'] = error

                trial_results.append(trial_result)

            except Exception as e:
                # Algorithm failed completely
                trial_results.append({
                    'converged': False,
                    'iterations': 0,
                    'detections': 0,
                    'localization_error': np.inf,
                    'detected_angles': []
                })

        # Aggregate results for this SNR
        converged_trials = [r for r in trial_results if r['converged']]
        successful_trials = [r for r in trial_results
                           if r['converged'] and r['detections'] == len(target_angles)]

        # Detection probability (correctly detected both targets)
        prob_detection = len(successful_trials) / n_trials

        # Localization RMSE (only for successful trials)
        if successful_trials:
            rmse_values = [r['localization_error'] for r in successful_trials
                          if np.isfinite(r['localization_error'])]
            rmse = np.mean(rmse_values) if rmse_values else np.inf
        else:
            rmse = np.inf

        # Convergence rate
        convergence_rate = convergence_count / n_trials

        # Mean iterations (only for converged trials)
        mean_iterations = np.mean(iteration_counts) if iteration_counts else 0

        # Mean condition number
        mean_condition_number = np.mean(condition_numbers) if condition_numbers else np.inf

        # Store metrics
        metrics['probability_detection'].append(prob_detection)
        metrics['localization_rmse'].append(rmse)
        metrics['convergence_rate'].append(convergence_rate)
        metrics['mean_iterations'].append(mean_iterations)
        metrics['condition_number'].append(mean_condition_number)

        print(f"  Detection probability: {prob_detection:.2f}")
        print(f"  Convergence rate: {convergence_rate:.2f}")
        print(f"  RMSE: {rmse:.4f} rad" if np.isfinite(rmse) else "  RMSE: inf")

    return snr_range, metrics


def compare_with_matched_filter(snr_range: np.ndarray,
                               n_trials: int = 50) -> Dict[str, List[float]]:
    """
    Compare IAA performance with matched filter across SNR range.

    Parameters
    ----------
    snr_range : ndarray
        SNR values to test
    n_trials : int, default=50
        Number of Monte Carlo trials

    Returns
    -------
    mf_metrics : dict
        Matched filter performance metrics
    """
    target_angles = np.array([-0.4, 0.3])
    n_elements = 16
    angles_grid = np.linspace(-np.pi/2, np.pi/2, 181)

    mf_metrics = {
        'probability_detection': [],
        'localization_rmse': []
    }

    print("\nComparing with matched filter performance...")

    for snr_db in snr_range:
        successful_trials = []

        for trial in range(n_trials):
            try:
                # Generate synthetic data
                data, steering_matrix = generate_sparse_targets(
                    target_angles, n_elements, snr_db, grid_angles=angles_grid
                )

                # Run matched filter beamforming
                mf_result = matched_filter_beamforming(data, steering_matrix)

                # Find peaks
                peaks = find_peaks_simple(mf_result, height_threshold=6.0)

                if len(peaks) == len(target_angles):
                    detected_angles = angles_grid[peaks]
                    error = compute_localization_error(detected_angles, target_angles)
                    successful_trials.append(error)

            except:
                pass

        # Compute metrics
        prob_detection = len(successful_trials) / n_trials
        rmse = np.mean(successful_trials) if successful_trials else np.inf

        mf_metrics['probability_detection'].append(prob_detection)
        mf_metrics['localization_rmse'].append(rmse)

    return mf_metrics


def find_peaks_simple(spectrum: np.ndarray, height_threshold: float = 6.0) -> List[int]:
    """
    Simple peak finding for demonstration purposes.

    Parameters
    ----------
    spectrum : ndarray
        Power spectrum in dB
    height_threshold : float, default=6.0
        Minimum height above noise floor in dB

    Returns
    -------
    peaks : list of int
        Indices of detected peaks
    """
    # Simple threshold-based peak detection
    noise_floor = np.percentile(spectrum, 75)  # Estimate noise floor
    threshold = noise_floor + height_threshold

    peaks = []
    for i in range(1, len(spectrum) - 1):
        if (spectrum[i] > threshold and
            spectrum[i] > spectrum[i-1] and
            spectrum[i] > spectrum[i+1]):
            peaks.append(i)

    return peaks


def plot_snr_analysis(snr_range: np.ndarray, iaa_metrics: Dict[str, List[float]],
                      mf_metrics: Dict[str, List[float]] = None):
    """
    Plot comprehensive SNR threshold analysis results.
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    # Plot 1: Detection Probability vs SNR
    axes[0, 0].plot(snr_range, iaa_metrics['probability_detection'], 'r-o',
                   linewidth=2, label='IAA')
    if mf_metrics:
        axes[0, 0].plot(snr_range, mf_metrics['probability_detection'], 'b-s',
                       linewidth=2, label='Matched Filter')

    axes[0, 0].set_xlabel('SNR (dB)')
    axes[0, 0].set_ylabel('Detection Probability')
    axes[0, 0].set_title('Detection Performance vs SNR')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend()
    axes[0, 0].set_ylim(0, 1.05)

    # Highlight threshold region
    threshold_region = (5, 8)
    axes[0, 0].axvspan(threshold_region[0], threshold_region[1],
                      alpha=0.2, color='red', label='Threshold Region')

    # Plot 2: Localization RMSE vs SNR
    rmse_iaa = [r if np.isfinite(r) else np.nan for r in iaa_metrics['localization_rmse']]
    axes[0, 1].semilogy(snr_range, rmse_iaa, 'r-o', linewidth=2, label='IAA')

    if mf_metrics:
        rmse_mf = [r if np.isfinite(r) else np.nan for r in mf_metrics['localization_rmse']]
        axes[0, 1].semilogy(snr_range, rmse_mf, 'b-s', linewidth=2, label='Matched Filter')

    axes[0, 1].set_xlabel('SNR (dB)')
    axes[0, 1].set_ylabel('Localization RMSE (radians)')
    axes[0, 1].set_title('Localization Accuracy vs SNR')
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend()

    # Plot 3: Convergence Rate vs SNR
    axes[1, 0].plot(snr_range, iaa_metrics['convergence_rate'], 'g-o', linewidth=2)
    axes[1, 0].set_xlabel('SNR (dB)')
    axes[1, 0].set_ylabel('Convergence Rate')
    axes[1, 0].set_title('IAA Convergence Rate vs SNR')
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].set_ylim(0, 1.05)

    # Highlight threshold region
    axes[1, 0].axvspan(threshold_region[0], threshold_region[1],
                      alpha=0.2, color='red')

    # Plot 4: Condition Number vs SNR
    condition_numbers = [c if np.isfinite(c) and c < 1e15 else np.nan
                        for c in iaa_metrics['condition_number']]
    axes[1, 1].semilogy(snr_range, condition_numbers, 'm-o', linewidth=2)
    axes[1, 1].set_xlabel('SNR (dB)')
    axes[1, 1].set_ylabel('Condition Number')
    axes[1, 1].set_title('Covariance Matrix Conditioning vs SNR')
    axes[1, 1].grid(True, alpha=0.3)

    # Add threshold line
    axes[1, 1].axhline(y=1e12, color='red', linestyle='--', alpha=0.7,
                      label='Numerical Instability Threshold')
    axes[1, 1].legend()

    plt.tight_layout()
    plt.savefig('snr_threshold_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()

    # Print summary statistics
    print_threshold_summary(snr_range, iaa_metrics, mf_metrics)


def print_threshold_summary(snr_range: np.ndarray, iaa_metrics: Dict[str, List[float]],
                           mf_metrics: Dict[str, List[float]] = None):
    """Print summary of threshold analysis results."""
    print("\n" + "="*60)
    print("SNR THRESHOLD ANALYSIS SUMMARY")
    print("="*60)

    # Find IAA threshold (90% detection probability)
    detection_probs = np.array(iaa_metrics['probability_detection'])
    threshold_idx = np.where(detection_probs >= 0.9)[0]

    if len(threshold_idx) > 0:
        iaa_threshold = snr_range[threshold_idx[0]]
        print(f"IAA 90% Detection Threshold: {iaa_threshold} dB")
    else:
        print("IAA 90% Detection Threshold: > 25 dB (not reached)")

    # Find where IAA performance drops below 50%
    cliff_idx = np.where(detection_probs < 0.5)[0]
    if len(cliff_idx) > 0:
        cliff_snr = snr_range[cliff_idx[-1]]  # Last SNR where it's still below 50%
        print(f"IAA Performance Cliff: < {cliff_snr} dB")

    # Compare with matched filter if available
    if mf_metrics:
        mf_detection_probs = np.array(mf_metrics['probability_detection'])
        mf_threshold_idx = np.where(mf_detection_probs >= 0.9)[0]

        if len(mf_threshold_idx) > 0:
            mf_threshold = snr_range[mf_threshold_idx[0]]
            print(f"Matched Filter 90% Detection Threshold: {mf_threshold} dB")

            if len(threshold_idx) > 0:
                advantage = mf_threshold - iaa_threshold
                if advantage > 0:
                    print(f"IAA Advantage: {advantage} dB better threshold")
                else:
                    print(f"Matched Filter Advantage: {-advantage} dB better threshold")

    # Convergence analysis
    convergence_rates = np.array(iaa_metrics['convergence_rate'])
    stable_convergence_idx = np.where(convergence_rates >= 0.95)[0]

    if len(stable_convergence_idx) > 0:
        stable_snr = snr_range[stable_convergence_idx[0]]
        print(f"IAA Reliable Convergence: ≥ {stable_snr} dB")

    print("="*60)


def main():
    """Main function to run complete SNR threshold analysis."""
    print("IAA SNR Threshold Analysis")
    print("=" * 50)

    # Configuration
    snr_range = np.arange(-10, 26, 2)  # -10 to 24 dB
    n_trials_iaa = 100
    n_trials_mf = 50

    # Run IAA analysis
    print("\nPhase 1: IAA Performance Analysis")
    snr_values, iaa_metrics = analyze_iaa_snr_threshold(snr_range, n_trials_iaa)

    # Run matched filter comparison
    print("\nPhase 2: Matched Filter Comparison")
    mf_metrics = compare_with_matched_filter(snr_range, n_trials_mf)

    # Generate plots and analysis
    print("\nPhase 3: Results Analysis")
    plot_snr_analysis(snr_values, iaa_metrics, mf_metrics)

    print("\nAnalysis complete! Results saved to 'snr_threshold_analysis.png'")


if __name__ == "__main__":
    main()