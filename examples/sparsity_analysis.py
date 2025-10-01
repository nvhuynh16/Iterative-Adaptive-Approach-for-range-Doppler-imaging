"""
Sparsity Performance Analysis for IAA

This module demonstrates IAA's fundamental dependence on target sparsity,
showing how performance degrades as target density increases and validating
the theoretical predictions about sparse vs dense scenarios.

Key Analysis:
1. Sparsity vs Performance curves
2. Critical density thresholds
3. Comparison with traditional methods in dense scenarios
4. Failure mode characterization

Generates comprehensive plots showing:
- Detection probability vs target density
- Localization accuracy vs sparsity level
- Algorithm convergence vs target concentration
- Cross-over points where traditional methods become superior
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple
import sys
import os

# Add the parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from iaa_radar.algorithms.iaa_core import IterativeAdaptiveApproach
from iaa_radar.algorithms.traditional_methods import matched_filter_beamforming, FFTSpectralEstimator
from iaa_radar.utils.synthetic_data import generate_sparse_targets, generate_dense_targets
from iaa_radar.utils.performance_metrics import compute_detection_probability, compute_localization_error
from iaa_radar.utils.condition_monitoring import monitor_convergence_conditions


def analyze_sparsity_performance(density_range: np.ndarray = None,
                               n_trials: int = 50) -> Tuple[np.ndarray, Dict[str, List[float]]]:
    """
    Comprehensive analysis of IAA performance vs target sparsity.

    Parameters
    ----------
    density_range : ndarray, optional
        Target densities to test (targets per beamwidth). Default: 0.5 to 10
    n_trials : int, default=50
        Number of Monte Carlo trials per density point

    Returns
    -------
    densities : ndarray
        Target densities tested
    performance_metrics : dict
        Performance metrics for each density level
    """
    if density_range is None:
        density_range = np.logspace(np.log10(0.5), np.log10(10), 12)  # 0.5 to 10 targets/beamwidth

    # Fixed scenario parameters
    n_elements = 16
    angles_grid = np.linspace(-np.pi/2, np.pi/2, 181)
    snr_db = 15  # High SNR to isolate sparsity effects
    beamwidth = 0.88 / n_elements  # Approximate beamwidth in radians

    metrics = {
        'iaa_detection_prob': [],
        'iaa_localization_rmse': [],
        'iaa_convergence_rate': [],
        'matched_filter_detection_prob': [],
        'matched_filter_localization_rmse': [],
        'condition_satisfaction_rate': [],
        'mean_iterations': []
    }

    print("Analyzing IAA sparsity dependence...")
    print(f"Array: {n_elements} elements, beamwidth ~ {np.degrees(beamwidth):.1f} degrees")
    print(f"SNR: {snr_db} dB, trials per density: {n_trials}")

    for i, targets_per_beamwidth in enumerate(density_range):
        print(f"\nTesting density: {targets_per_beamwidth:.2f} targets/beamwidth ({i+1}/{len(density_range)})")

        # Calculate number of targets for this density
        angular_span = np.pi  # Full span from -π/2 to π/2
        available_beamwidths = angular_span / beamwidth
        n_targets = max(1, int(targets_per_beamwidth * available_beamwidths / 10))  # Scale to reasonable numbers

        print(f"  Simulating {n_targets} targets in {np.degrees(angular_span):.0f}° span")

        # Results for this density
        iaa_successes = 0
        mf_successes = 0
        iaa_errors = []
        mf_errors = []
        convergence_count = 0
        condition_satisfaction_count = 0
        iteration_counts = []

        for trial in range(n_trials):
            try:
                # Generate target scenario
                if n_targets == 1:
                    target_angles = np.array([0.0])
                elif targets_per_beamwidth < 2.0:
                    # Sparse scenario - well separated targets
                    target_angles = np.linspace(-0.4, 0.4, n_targets)
                else:
                    # Dense scenario - use dense target generator
                    angular_span_trial = min(0.8, n_targets * beamwidth * 0.8)  # Constrain to reasonable span
                    target_angles = np.linspace(-angular_span_trial/2, angular_span_trial/2, n_targets)

                # Generate synthetic data
                data, steering_matrix = generate_sparse_targets(
                    target_angles, n_elements, snr_db, grid_angles=angles_grid
                )

                # Assess mathematical conditions
                try:
                    condition_assessment = monitor_convergence_conditions(
                        steering_matrix, data
                    )
                    if (condition_assessment.restricted_eigenvalue_satisfied and
                        condition_assessment.mutual_incoherence_satisfied):
                        condition_satisfaction_count += 1
                except:
                    pass  # Skip condition assessment if it fails

                # Run IAA
                iaa = IterativeAdaptiveApproach(steering_matrix,
                                              max_iterations=100,
                                              convergence_tol=1e-6)
                result = iaa.fit(data)

                if result.converged:
                    convergence_count += 1
                    iteration_counts.append(result.n_iterations)

                    # Analyze IAA results
                    peaks = result.find_peaks(threshold_db=6.0)
                    detected_angles = angles_grid[peaks] if len(peaks) > 0 else np.array([])

                    # Detection success (correct number detected within tolerance)
                    if len(detected_angles) == len(target_angles):
                        detection_prob = compute_detection_probability(detected_angles, target_angles, tolerance=0.1)
                        if detection_prob > 0.8:  # Successful detection
                            iaa_successes += 1
                            error = compute_localization_error(detected_angles, target_angles)
                            iaa_errors.append(error)

                # Run matched filter for comparison
                mf_spectrum = matched_filter_beamforming(data, steering_matrix)

                # Simple peak detection for matched filter
                mf_spectrum_linear = 10**(mf_spectrum/10)  # Convert from dB
                noise_floor = np.percentile(mf_spectrum_linear, 75)
                threshold = noise_floor * 10  # 10 dB above noise floor

                mf_peaks = []
                for j in range(1, len(mf_spectrum_linear) - 1):
                    if (mf_spectrum_linear[j] > threshold and
                        mf_spectrum_linear[j] > mf_spectrum_linear[j-1] and
                        mf_spectrum_linear[j] > mf_spectrum_linear[j+1]):
                        mf_peaks.append(j)

                if len(mf_peaks) > 0:
                    mf_detected_angles = angles_grid[mf_peaks]
                    if len(mf_detected_angles) == len(target_angles):
                        mf_detection_prob = compute_detection_probability(mf_detected_angles, target_angles, tolerance=0.1)
                        if mf_detection_prob > 0.8:
                            mf_successes += 1
                            mf_error = compute_localization_error(mf_detected_angles, target_angles)
                            mf_errors.append(mf_error)

            except Exception as e:
                # Algorithm failed completely
                pass

        # Compute metrics for this density level
        iaa_detection_rate = iaa_successes / n_trials
        mf_detection_rate = mf_successes / n_trials

        iaa_rmse = np.mean(iaa_errors) if iaa_errors else np.inf
        mf_rmse = np.mean(mf_errors) if mf_errors else np.inf

        convergence_rate = convergence_count / n_trials
        condition_satisfaction_rate = condition_satisfaction_count / n_trials
        mean_iterations = np.mean(iteration_counts) if iteration_counts else 100

        # Store results
        metrics['iaa_detection_prob'].append(iaa_detection_rate)
        metrics['iaa_localization_rmse'].append(iaa_rmse)
        metrics['iaa_convergence_rate'].append(convergence_rate)
        metrics['matched_filter_detection_prob'].append(mf_detection_rate)
        metrics['matched_filter_localization_rmse'].append(mf_rmse)
        metrics['condition_satisfaction_rate'].append(condition_satisfaction_rate)
        metrics['mean_iterations'].append(mean_iterations)

        print(f"  IAA detection rate: {iaa_detection_rate:.2f}")
        print(f"  Convergence rate: {convergence_rate:.2f}")
        print(f"  Conditions satisfied: {condition_satisfaction_rate:.2f}")
        if np.isfinite(iaa_rmse):
            print(f"  IAA RMSE: {iaa_rmse:.4f} rad ({np.degrees(iaa_rmse):.2f}°)")

    return density_range, metrics


def analyze_dense_target_scenarios() -> Dict[str, any]:
    """
    Specialized analysis of dense target scenarios where IAA is expected to fail.

    Returns
    -------
    dense_analysis : dict
        Analysis results for dense scenarios
    """
    print("\nAnalyzing dense target scenarios...")

    # Dense scenario parameters
    n_elements = 16
    angles_grid = np.linspace(-np.pi/2, np.pi/2, 181)
    snr_db = 20  # High SNR to isolate density effects

    # Test various dense configurations
    dense_configs = [
        {"n_targets": 8, "span": 0.3, "description": "8 targets in 0.3 rad"},
        {"n_targets": 12, "span": 0.5, "description": "12 targets in 0.5 rad"},
        {"n_targets": 15, "span": 0.8, "description": "15 targets in 0.8 rad"}
    ]

    results = {}

    for config in dense_configs:
        print(f"\nTesting: {config['description']}")

        # Generate dense target scenario
        target_angles = np.linspace(-config['span']/2, config['span']/2, config['n_targets'])

        # Multiple trials
        n_trials = 30
        iaa_failures = 0
        mf_successes = 0

        for trial in range(n_trials):
            # Generate data
            data, steering_matrix = generate_sparse_targets(
                target_angles, n_elements, snr_db, grid_angles=angles_grid
            )

            # Test IAA
            try:
                iaa = IterativeAdaptiveApproach(steering_matrix, max_iterations=50)
                result = iaa.fit(data)

                if not result.converged:
                    iaa_failures += 1
                else:
                    # Check if IAA detected reasonable number of targets
                    peaks = result.find_peaks(threshold_db=3.0)  # Lower threshold for dense case
                    if len(peaks) < config['n_targets'] * 0.5:  # Detected less than half
                        iaa_failures += 1

            except:
                iaa_failures += 1

            # Test matched filter
            mf_spectrum = matched_filter_beamforming(data, steering_matrix)
            mf_spectrum_linear = 10**(mf_spectrum/10)

            # Count peaks in matched filter
            noise_floor = np.percentile(mf_spectrum_linear, 50)
            threshold = noise_floor * 5  # 7 dB above noise floor

            mf_peak_count = 0
            for j in range(1, len(mf_spectrum_linear) - 1):
                if (mf_spectrum_linear[j] > threshold and
                    mf_spectrum_linear[j] > mf_spectrum_linear[j-1] and
                    mf_spectrum_linear[j] > mf_spectrum_linear[j+1]):
                    mf_peak_count += 1

            if mf_peak_count >= config['n_targets'] * 0.7:  # Detected most targets
                mf_successes += 1

        iaa_failure_rate = iaa_failures / n_trials
        mf_success_rate = mf_successes / n_trials

        results[config['description']] = {
            'iaa_failure_rate': iaa_failure_rate,
            'mf_success_rate': mf_success_rate,
            'n_targets': config['n_targets'],
            'target_density': config['n_targets'] / config['span']
        }

        print(f"  IAA failure rate: {iaa_failure_rate:.2f}")
        print(f"  Matched filter success rate: {mf_success_rate:.2f}")

    return results


def plot_sparsity_analysis(densities: np.ndarray,
                          metrics: Dict[str, List[float]],
                          dense_analysis: Dict[str, any]):
    """
    Generate comprehensive sparsity analysis plots.
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))

    # Plot 1: Detection Probability vs Density
    axes[0, 0].semilogx(densities, metrics['iaa_detection_prob'], 'r-o',
                       linewidth=2, label='IAA', markersize=6)
    axes[0, 0].semilogx(densities, metrics['matched_filter_detection_prob'], 'b-s',
                       linewidth=2, label='Matched Filter', markersize=6)

    axes[0, 0].set_xlabel('Target Density (targets per beamwidth)')
    axes[0, 0].set_ylabel('Detection Probability')
    axes[0, 0].set_title('Detection Performance vs Target Density')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend()
    axes[0, 0].set_ylim(0, 1.05)

    # Highlight critical density region
    axes[0, 0].axvspan(3, 5, alpha=0.2, color='red', label='Critical Density Region')

    # Plot 2: Localization RMSE vs Density
    iaa_rmse_plot = [r if np.isfinite(r) else np.nan for r in metrics['iaa_localization_rmse']]
    mf_rmse_plot = [r if np.isfinite(r) else np.nan for r in metrics['matched_filter_localization_rmse']]

    axes[0, 1].loglog(densities, np.degrees(iaa_rmse_plot), 'r-o',
                     linewidth=2, label='IAA', markersize=6)
    axes[0, 1].loglog(densities, np.degrees(mf_rmse_plot), 'b-s',
                     linewidth=2, label='Matched Filter', markersize=6)

    axes[0, 1].set_xlabel('Target Density (targets per beamwidth)')
    axes[0, 1].set_ylabel('Localization RMSE (degrees)')
    axes[0, 1].set_title('Localization Accuracy vs Target Density')
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend()

    # Plot 3: Convergence Analysis
    axes[1, 0].semilogx(densities, metrics['iaa_convergence_rate'], 'g-o',
                       linewidth=2, label='Convergence Rate', markersize=6)
    axes[1, 0].semilogx(densities, metrics['condition_satisfaction_rate'], 'm-^',
                       linewidth=2, label='Conditions Satisfied', markersize=6)

    axes[1, 0].set_xlabel('Target Density (targets per beamwidth)')
    axes[1, 0].set_ylabel('Rate')
    axes[1, 0].set_title('IAA Convergence vs Target Density')
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend()
    axes[1, 0].set_ylim(0, 1.05)

    # Plot 4: Dense Scenario Analysis
    dense_configs = list(dense_analysis.keys())
    iaa_failures = [dense_analysis[config]['iaa_failure_rate'] for config in dense_configs]
    mf_successes = [dense_analysis[config]['mf_success_rate'] for config in dense_configs]
    target_counts = [dense_analysis[config]['n_targets'] for config in dense_configs]

    x_pos = np.arange(len(dense_configs))
    width = 0.35

    bars1 = axes[1, 1].bar(x_pos - width/2, iaa_failures, width,
                          label='IAA Failure Rate', color='red', alpha=0.7)
    bars2 = axes[1, 1].bar(x_pos + width/2, mf_successes, width,
                          label='MF Success Rate', color='blue', alpha=0.7)

    axes[1, 1].set_xlabel('Dense Target Scenarios')
    axes[1, 1].set_ylabel('Rate')
    axes[1, 1].set_title('Dense Target Performance Comparison')
    axes[1, 1].set_xticks(x_pos)
    axes[1, 1].set_xticklabels([f'{n} targets' for n in target_counts], rotation=45)
    axes[1, 1].legend()
    axes[1, 1].set_ylim(0, 1.05)

    # Add value labels on bars
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            axes[1, 1].text(bar.get_x() + bar.get_width()/2., height + 0.02,
                           f'{height:.2f}', ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    plt.savefig('sparsity_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()

    # Print summary
    print_sparsity_summary(densities, metrics, dense_analysis)


def print_sparsity_summary(densities: np.ndarray,
                          metrics: Dict[str, List[float]],
                          dense_analysis: Dict[str, any]):
    """Print comprehensive summary of sparsity analysis."""
    print("\n" + "="*70)
    print("SPARSITY ANALYSIS SUMMARY")
    print("="*70)

    # Find optimal density range
    detection_probs = np.array(metrics['iaa_detection_prob'])
    good_performance_mask = detection_probs >= 0.8

    if np.any(good_performance_mask):
        optimal_densities = densities[good_performance_mask]
        print(f"IAA Optimal Density Range: {optimal_densities[0]:.2f} to {optimal_densities[-1]:.2f} targets/beamwidth")
    else:
        print("IAA Optimal Density Range: None found (all < 80% detection)")

    # Find cross-over point where matched filter becomes better
    iaa_detection = np.array(metrics['iaa_detection_prob'])
    mf_detection = np.array(metrics['matched_filter_detection_prob'])

    crossover_indices = np.where(mf_detection > iaa_detection)[0]
    if len(crossover_indices) > 0:
        crossover_density = densities[crossover_indices[0]]
        print(f"Method Cross-over Point: {crossover_density:.2f} targets/beamwidth")
        print("  (Above this density, matched filter outperforms IAA)")
    else:
        print("Method Cross-over Point: Not reached in tested range")

    # Performance degradation analysis
    max_detection = np.max(iaa_detection)
    degradation_50_indices = np.where(iaa_detection <= max_detection * 0.5)[0]
    if len(degradation_50_indices) > 0:
        degradation_density = densities[degradation_50_indices[0]]
        print(f"50% Performance Degradation: {degradation_density:.2f} targets/beamwidth")

    # Dense scenario summary
    print("\nDense Scenario Analysis:")
    for config, results in dense_analysis.items():
        print(f"  {config}:")
        print(f"    IAA failure rate: {results['iaa_failure_rate']:.1%}")
        print(f"    Matched filter success rate: {results['mf_success_rate']:.1%}")

    print("="*70)


def main():
    """Main function to run complete sparsity analysis."""
    print("IAA Sparsity Dependence Analysis")
    print("=" * 50)

    # Configuration
    density_range = np.logspace(np.log10(0.5), np.log10(8), 10)  # 0.5 to 8 targets/beamwidth
    n_trials = 40  # Reduced for faster execution

    # Run main sparsity analysis
    print("\nPhase 1: Sparsity Performance Analysis")
    densities, metrics = analyze_sparsity_performance(density_range, n_trials)

    # Run dense scenario analysis
    print("\nPhase 2: Dense Target Analysis")
    dense_analysis = analyze_dense_target_scenarios()

    # Generate plots and summary
    print("\nPhase 3: Results Analysis")
    plot_sparsity_analysis(densities, metrics, dense_analysis)

    print("\nAnalysis complete! Results saved to 'sparsity_analysis.png'")


if __name__ == "__main__":
    main()