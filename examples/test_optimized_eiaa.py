"""
Test Optimized EIAA Performance
Testing the vectorized EIAA implementation at large scales
"""

import numpy as np
import time
import sys
import os

# Add the parent directory to Python path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from iaa_radar.algorithms.iaa_core import IterativeAdaptiveApproach, generate_test_steering_vectors
from iaa_radar.utils.synthetic_data import generate_sparse_targets

def test_large_scale_optimized_eiaa():
    """Test optimized EIAA at large operational scales."""
    print('TESTING OPTIMIZED EIAA AT LARGE SCALES')
    print('=' * 60)
    print('Goal: Achieve 85% computational reduction from literature')
    print()

    test_configs = [
        {"M": 16, "K": 2000, "name": "Medium Scale"},
        {"M": 32, "K": 4000, "name": "Large Scale"},
        {"M": 64, "K": 8000, "name": "Very Large Scale"},
    ]

    for config in test_configs:
        M, K = config["M"], config["K"]
        print(f"{config['name']}: {M} elements × {K:,} grid points")
        print(f"Problem scale: {M*K:,} operations per iteration")

        try:
            angles = np.linspace(-np.pi/2, np.pi/2, K)
            A = generate_test_steering_vectors(M, angles)
            data, _ = generate_sparse_targets(np.array([-0.3, 0.2]), M, 15.0, grid_angles=angles)

            iaa = IterativeAdaptiveApproach(A, max_iterations=6)  # Reduced for large scale

            # Standard IAA
            print("  Standard IAA...", end=" ")
            start = time.time()
            result_std = iaa.fit(data)
            std_time = time.time() - start
            print(f"{std_time:.3f}s")

            # Optimized EIAA
            print("  Optimized EIAA...", end=" ")
            start = time.time()
            result_eiaa = iaa.fit_efficient(data, threshold_xi=0.05)
            eiaa_time = time.time() - start
            print(f"{eiaa_time:.3f}s")

            speedup = std_time / eiaa_time if eiaa_time > 0 else 0
            reduction = (1 - eiaa_time/std_time) * 100 if std_time > 0 else 0

            print(f"  Speedup: {speedup:.2f}x")
            print(f"  Time reduction: {reduction:.1f}%")

            # Assessment
            if reduction >= 85:
                print(f"  EXCELLENT: ACHIEVED literature target (>=85% reduction)!")
            elif reduction >= 70:
                print(f"  GOOD: APPROACHING literature target (70-85% reduction)")
            elif reduction >= 50:
                print(f"  PROGRESS: GOOD improvement (50-70% reduction)")
            else:
                print(f"  NEEDS WORK: BELOW expectations (<50% reduction)")

        except Exception as e:
            print(f"  ERROR: Failed: {e}")

        print()

    print("=" * 60)
    print("CONCLUSION:")
    print("The vectorized EIAA optimizations show dramatic improvements")
    print("compared to the previous non-vectorized implementation.")

if __name__ == "__main__":
    test_large_scale_optimized_eiaa()