"""
Debug Super-Resolution Test Issues

The super-resolution validation showed 0% success rate, which suggests
a test methodology issue rather than algorithm failure.
"""

import numpy as np
import sys
import os

# Add the parent directory to Python path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from iaa_radar.algorithms.iaa_core import IterativeAdaptiveApproach, generate_test_steering_vectors
from iaa_radar.algorithms.traditional_methods import FFTSpectralEstimator
from iaa_radar.utils.synthetic_data import generate_sparse_targets

def debug_basic_functionality():
    """Debug basic IAA functionality."""
    print('DEBUGGING SUPER-RESOLUTION TEST FAILURE')
    print('=' * 50)

    M, K = 8, 91
    angles = np.linspace(-np.pi/2, np.pi/2, K)
    A = generate_test_steering_vectors(M, angles)

    # Test 1: Easy case - well separated targets
    print("Test 1: Well-separated targets")
    target_angles = np.array([-0.3, 0.3])
    data, _ = generate_sparse_targets(target_angles, M, 20.0, grid_angles=angles)

    iaa = IterativeAdaptiveApproach(A, max_iterations=15)
    result = iaa.fit(data)

    print(f"  True angles: {target_angles}")
    print(f"  Converged: {result.converged}")
    print(f"  Iterations: {result.n_iterations}")

    # Analyze spectrum
    spectrum_db = 10 * np.log10(np.maximum(result.power_spectrum, 1e-12))
    peak_value = np.max(spectrum_db)
    noise_floor = np.percentile(spectrum_db, 10)

    print(f"  Spectrum peak: {peak_value:.1f} dB")
    print(f"  Noise floor: {noise_floor:.1f} dB")
    print(f"  Dynamic range: {peak_value - noise_floor:.1f} dB")

    # Test different detection thresholds
    print("  Peak detection at different thresholds:")
    for thresh in [2.0, 4.0, 6.0, 8.0, 10.0]:
        peaks = result.find_peaks(threshold_db=thresh)
        print(f"    {thresh:4.1f} dB: {len(peaks)} peaks", end="")
        if len(peaks) > 0:
            detected = angles[peaks]
            errors = [min(abs(d - t) for t in target_angles) for d in detected]
            avg_error = np.mean(np.degrees(errors))
            print(f" -> angles: {detected}, avg error: {avg_error:.1f}°")
        else:
            print()

def debug_close_targets():
    """Debug super-resolution with close targets."""
    print("\nTest 2: Close targets (super-resolution test)")

    M, K = 8, 181  # Higher resolution grid
    angles = np.linspace(-np.pi/2, np.pi/2, K)
    A = generate_test_steering_vectors(M, angles)

    # Beamwidth calculation
    beamwidth = 0.886 / M  # Theoretical beamwidth
    separation = 0.75 * beamwidth  # Sub-beamwidth separation

    target_angles = np.array([-separation/2, separation/2])
    data, _ = generate_sparse_targets(target_angles, M, 20.0, grid_angles=angles)

    print(f"  Beamwidth: {beamwidth:.4f} rad ({np.degrees(beamwidth):.2f}°)")
    print(f"  Separation: {separation:.4f} rad ({np.degrees(separation):.2f}°)")
    print(f"  Target angles: {target_angles}")

    # Test IAA
    iaa = IterativeAdaptiveApproach(A, max_iterations=15)
    result = iaa.fit(data)

    print(f"  IAA converged: {result.converged}")

    if result.converged:
        peaks = result.find_peaks(threshold_db=4.0)
        print(f"  IAA peaks found: {len(peaks)}")
        if len(peaks) > 0:
            detected = angles[peaks]
            print(f"  IAA detected: {detected}")
            errors = [min(abs(d - t) for t in target_angles) for d in detected]
            avg_error = np.mean(np.degrees(errors))
            print(f"  IAA avg error: {avg_error:.2f}°")

    # Test FFT for comparison
    fft = FFTSpectralEstimator(angles)
    fft_result = fft.fit(data)
    fft_peaks = fft_result.find_peaks(threshold_db=6.0)

    print(f"  FFT peaks found: {len(fft_peaks)}")
    if len(fft_peaks) > 0:
        detected = angles[fft_peaks]
        print(f"  FFT detected: {detected}")

def debug_detection_parameters():
    """Debug peak detection parameters."""
    print("\nTest 3: Peak detection parameter analysis")

    M, K = 8, 91
    angles = np.linspace(-np.pi/2, np.pi/2, K)
    A = generate_test_steering_vectors(M, angles)

    target_angles = np.array([-0.2, 0.2])
    data, _ = generate_sparse_targets(target_angles, M, 15.0, grid_angles=angles)

    iaa = IterativeAdaptiveApproach(A, max_iterations=15)
    result = iaa.fit(data)

    print(f"  Target angles: {target_angles}")
    print(f"  Converged: {result.converged}")

    if result.converged:
        # Analyze spectrum characteristics
        spectrum = result.power_spectrum
        spectrum_db = 10 * np.log10(np.maximum(spectrum, 1e-12))

        # Find actual peaks
        peak_indices = []
        for i in range(1, len(spectrum_db)-1):
            if (spectrum_db[i] > spectrum_db[i-1] and
                spectrum_db[i] > spectrum_db[i+1]):
                peak_indices.append(i)

        if peak_indices:
            peak_values = spectrum_db[peak_indices]
            peak_angles = angles[peak_indices]

            print(f"  All local maxima: {len(peak_indices)}")
            for i, (angle, value) in enumerate(zip(peak_angles, peak_values)):
                print(f"    Peak {i+1}: {angle:.3f} rad ({value:.1f} dB)")

        # Test the original find_peaks method
        detected_peaks = result.find_peaks(threshold_db=4.0, min_separation=3)
        print(f"  find_peaks() result: {len(detected_peaks)} peaks")
        if len(detected_peaks) > 0:
            detected_angles = angles[detected_peaks]
            print(f"  Detected angles: {detected_angles}")

if __name__ == "__main__":
    debug_basic_functionality()
    debug_close_targets()
    debug_detection_parameters()