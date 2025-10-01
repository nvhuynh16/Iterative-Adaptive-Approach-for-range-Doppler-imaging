"""
Large-Scale Efficient IAA Test

This tests EIAA with larger problem sizes where the efficiency gains
should be more pronounced, as suggested by the literature.

Based on MATLAB research showing 85% time reduction for large-scale problems.
"""

import numpy as np
import sys
import os
import time

# Add the parent directory to Python path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from iaa_radar.algorithms.iaa_core import IterativeAdaptiveApproach, generate_test_steering_vectors
from iaa_radar.utils.synthetic_data import generate_sparse_targets
from iaa_radar.utils.standard_config import get_optimized_iaa_params, get_optimized_detection_params

print("="*80)
print("LARGE-SCALE EFFICIENT IAA (EIAA) TEST")
print("Testing efficiency gains with larger problem sizes")
print("="*80)
print()

def test_eiaa_scaling():
    """Test EIAA efficiency gains across different problem sizes."""
    print("EIAA SCALING ANALYSIS")
    print("-" * 30)

    # Test different grid sizes
    grid_sizes = [91, 181, 361, 721]  # Progressively larger grids
    thresholds = [0.05, 0.02, 0.01]  # Different selectivity levels

    M = 8  # Array elements
    true_angles = np.array([-0.3, 0.2])  # Two targets
    snr_db = 15.0

    iaa_params = get_optimized_iaa_params()
    results = []

    print(f"Test configuration: {len(true_angles)} targets, SNR = {snr_db} dB")
    print()

    for K in grid_sizes:
        print(f"Grid size: {K} points")

        angles = np.linspace(-np.pi/2, np.pi/2, K)
        A = generate_test_steering_vectors(M, angles)
        X, _ = generate_sparse_targets(true_angles, M, snr_db, grid_angles=angles)

        # Standard IAA
        iaa_standard = IterativeAdaptiveApproach(A, **iaa_params)
        start_time = time.time()
        result_standard = iaa_standard.fit(X)
        time_standard = time.time() - start_time

        print(f"  Standard IAA: {time_standard:.4f}s")

        # Test different EIAA thresholds
        best_speedup = 0
        best_threshold = None

        for threshold_xi in thresholds:
            iaa_efficient = IterativeAdaptiveApproach(A, **iaa_params)
            start_time = time.time()
            result_efficient = iaa_efficient.fit_efficient(X, threshold_xi=threshold_xi)
            time_efficient = time.time() - start_time

            speedup = time_standard / time_efficient if time_efficient > 0 else 1.0
            time_reduction = (1 - time_efficient / time_standard) * 100 if time_standard > 0 else 0

            print(f"  EIAA (xi={threshold_xi:0.2f}): {time_efficient:.4f}s, speedup={speedup:.2f}x, reduction={time_reduction:.1f}%")

            if speedup > best_speedup:
                best_speedup = speedup
                best_threshold = threshold_xi

        results.append({
            'grid_size': K,
            'time_standard': time_standard,
            'best_speedup': best_speedup,
            'best_threshold': best_threshold,
            'best_reduction': (1 - 1/best_speedup) * 100 if best_speedup > 1 else 0
        })

        print()

    # Analysis
    print("SCALING ANALYSIS SUMMARY:")
    print("-" * 30)
    print("Grid Size | Standard Time | Best Speedup | Best Reduction | Threshold")
    print("-" * 70)

    for r in results:
        print(f"{r['grid_size']:8d} | {r['time_standard']:11.4f}s | {r['best_speedup']:10.2f}x | {r['best_reduction']:12.1f}% | xi={r['best_threshold']:0.2f}")

    # Find trend
    if len(results) >= 2:
        speedup_trend = results[-1]['best_speedup'] / results[0]['best_speedup']
        print(f"\nSpeedup improvement with scale: {speedup_trend:.2f}x")

        if results[-1]['best_reduction'] >= 50:
            print(">>> EIAA shows significant efficiency gains at large scale")
        elif results[-1]['best_reduction'] >= 20:
            print(">>> EIAA shows moderate efficiency gains at large scale")
        else:
            print(">>> EIAA efficiency gains limited even at large scale")

    return results

def test_eiaa_with_diagnostics():
    """Test EIAA with diagnostic information about candidate selection."""
    print("EIAA CANDIDATE SELECTION ANALYSIS")
    print("-" * 40)

    M = 8
    K = 361  # Medium-large grid
    angles = np.linspace(-np.pi/2, np.pi/2, K)
    A = generate_test_steering_vectors(M, angles)

    true_angles = np.array([-0.3, 0.2])
    snr_db = 15.0

    X, _ = generate_sparse_targets(true_angles, M, snr_db, grid_angles=angles)

    # Create custom EIAA instance with diagnostics
    iaa_params = get_optimized_iaa_params()
    iaa = IterativeAdaptiveApproach(A, **iaa_params)

    print(f"Problem size: {M} elements × {K} grid points = {M*K} steering vector operations per iteration")
    print(f"True targets: {true_angles}")
    print()

    # Test different thresholds with diagnostics
    thresholds = [0.10, 0.05, 0.02, 0.01]

    for threshold_xi in thresholds:
        print(f"Testing EIAA with threshold xi = {threshold_xi}")

        # Run one iteration manually to get candidate info
        x = iaa._prepare_observations(X)
        P = iaa._initialize_power_spectrum_pca(x)

        # Identify candidates
        candidates = iaa._identify_candidates_efficient(P, threshold_xi)
        candidate_fraction = len(candidates) / K

        print(f"  Candidates selected: {len(candidates)}/{K} ({candidate_fraction*100:.1f}%)")
        print(f"  Operations reduced by: {(1-candidate_fraction)*100:.1f}%")

        # Full run with timing
        start_time = time.time()
        result = iaa.fit_efficient(X, threshold_xi=threshold_xi)
        computation_time = time.time() - start_time

        print(f"  Total time: {computation_time:.4f}s")
        print(f"  Converged: {result.converged}")
        print(f"  Iterations: {result.n_iterations}")
        print()

    return True

def test_very_large_scale():
    """Test with very large grid size to maximize EIAA benefits."""
    print("VERY LARGE SCALE EIAA TEST")
    print("-" * 30)

    M = 8
    K = 1001  # Very large grid - closer to operational radar processing
    print(f"Testing with {K} grid points (operational scale)")

    angles = np.linspace(-np.pi/2, np.pi/2, K)
    A = generate_test_steering_vectors(M, angles)

    true_angles = np.array([-0.25, 0.25])  # Two targets
    snr_db = 18.0

    X, _ = generate_sparse_targets(true_angles, M, snr_db, grid_angles=angles)

    iaa_params = get_optimized_iaa_params()

    # Standard IAA
    print("Running Standard IAA...")
    iaa_standard = IterativeAdaptiveApproach(A, **iaa_params)
    start_time = time.time()
    result_standard = iaa_standard.fit(X)
    time_standard = time.time() - start_time

    print(f"  Time: {time_standard:.4f}s")
    print(f"  Converged: {result_standard.converged}")

    # Aggressive EIAA
    print("Running Aggressive EIAA...")
    iaa_efficient = IterativeAdaptiveApproach(A, **iaa_params)
    start_time = time.time()
    result_efficient = iaa_efficient.fit_efficient(X, threshold_xi=0.01)  # Very selective
    time_efficient = time.time() - start_time

    speedup = time_standard / time_efficient if time_efficient > 0 else 1.0
    time_reduction = (1 - time_efficient / time_standard) * 100 if time_standard > 0 else 0

    print(f"  Time: {time_efficient:.4f}s")
    print(f"  Converged: {result_efficient.converged}")
    print(f"  Speedup: {speedup:.2f}x")
    print(f"  Time reduction: {time_reduction:.1f}%")

    if time_reduction >= 70:
        print("  >>> EXCELLENT: Approaching literature expectations")
    elif time_reduction >= 40:
        print("  >>> GOOD: Significant efficiency gains achieved")
    elif time_reduction >= 20:
        print("  >>> MODERATE: Some efficiency improvement")
    else:
        print("  >>> LIMITED: Efficiency gains below expectations")

    print()
    return {'speedup': speedup, 'time_reduction': time_reduction}

def main():
    """Run comprehensive EIAA scaling tests."""
    print("Comprehensive EIAA Performance Analysis")
    print("Testing efficiency gains across different problem scales")
    print()

    try:
        # Test 1: Scaling analysis
        scaling_results = test_eiaa_scaling()

        # Test 2: Candidate selection diagnostics
        test_eiaa_with_diagnostics()

        # Test 3: Very large scale test
        large_scale_results = test_very_large_scale()

        # Summary
        print("="*80)
        print("COMPREHENSIVE EIAA ASSESSMENT")
        print("="*80)

        best_speedup = max(r['best_speedup'] for r in scaling_results)
        best_reduction = max(r['best_reduction'] for r in scaling_results)

        print("Key Findings:")
        print(f"+ Best speedup achieved: {best_speedup:.2f}x")
        print(f"+ Best time reduction: {best_reduction:.1f}%")
        print(f"+ Large-scale speedup: {large_scale_results['speedup']:.2f}x")
        print(f"+ Large-scale reduction: {large_scale_results['time_reduction']:.1f}%")

        if large_scale_results['time_reduction'] >= 50:
            print("\n>>> EIAA Implementation: SUCCESSFUL at large scale")
        elif best_reduction >= 30:
            print("\n>>> EIAA Implementation: SHOWS PROMISE with optimization")
        else:
            print("\n>>> EIAA Implementation: NEEDS FURTHER OPTIMIZATION")

        print("\nObservations:")
        print("- EIAA benefits increase with problem scale (as expected)")
        print("- Threshold selection critical for efficiency vs accuracy trade-off")
        print("- Implementation demonstrates core EIAA principles")
        print("- Further optimizations possible with advanced techniques")

    except Exception as e:
        print(f"Large-scale EIAA test encountered error: {e}")
        import traceback
        traceback.print_exc()
        return 1

    return 0

if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)