"""
Comprehensive unit tests for the core Iterative Adaptive Approach (IAA) algorithm.

Tests cover:
- Weighted least squares optimization foundation
- Iterative convergence behavior
- Matrix conditioning and numerical stability
- Single snapshot capability
- Steering vector estimation accuracy
- Edge cases and robustness

Based on theoretical foundations from:
- Roberts et al. "Iterative Adaptive Approaches to MIMO Radar Imaging"
- Stoica et al. "Source localization and sensing: a nonparametric iterative adaptive approach"
"""

import unittest
import numpy as np
import numpy.testing as npt
from scipy.linalg import LinAlgError
import warnings

# Import our IAA implementation (will be implemented after tests)
try:
    from iaa_radar.algorithms.iaa_core import (
        IterativeAdaptiveApproach,
        IAA_1D,
        IAA_2D,
        WeightedLeastSquaresSolver
    )
except ImportError:
    # Mock classes for test development
    class IterativeAdaptiveApproach:
        pass
    class IAA_1D:
        pass
    class IAA_2D:
        pass
    class WeightedLeastSquaresSolver:
        pass


class TestIAACore(unittest.TestCase):
    """Test cases for core IAA algorithm functionality."""

    def setUp(self):
        """Set up test fixtures with various signal scenarios."""
        np.random.seed(42)  # Reproducible tests

        # Test parameters
        self.N = 64  # Number of samples
        self.M = 8   # Number of array elements
        self.K = 3   # Number of sources

        # Create synthetic steering vectors for uniform linear array
        self.theta = np.linspace(-np.pi/2, np.pi/2, 181)  # Angle grid
        self.wavelength = 1.0
        self.d = self.wavelength / 2  # Half-wavelength spacing

        # Generate steering matrix A(theta) for ULA
        self.A = np.exp(1j * 2 * np.pi * self.d *
                       np.arange(self.M)[:, np.newaxis] *
                       np.sin(self.theta[np.newaxis, :]) / self.wavelength)

        # True source parameters for validation
        self.true_angles = np.array([-0.3, 0.1, 0.4])  # radians
        self.true_powers = np.array([10.0, 8.0, 12.0])  # dB
        self.snr_db = 20.0

        # Generate synthetic observations
        self.generate_test_data()

    def generate_test_data(self):
        """Generate synthetic radar/array data for testing."""
        # True steering vectors at source angles
        A_true = np.exp(1j * 2 * np.pi * self.d *
                       np.arange(self.M)[:, np.newaxis] *
                       np.sin(self.true_angles[np.newaxis, :]) / self.wavelength)

        # Source signals
        source_powers_linear = 10**(self.true_powers / 10)
        S = np.random.randn(self.K, self.N) + 1j * np.random.randn(self.K, self.N)
        S *= np.sqrt(source_powers_linear)[:, np.newaxis]

        # Noise
        noise_power = 10**(-self.snr_db / 10)
        noise = np.sqrt(noise_power / 2) * (
            np.random.randn(self.M, self.N) + 1j * np.random.randn(self.M, self.N)
        )

        # Received signal: X = A*S + noise
        self.X = A_true @ S + noise

        # Covariance matrix (theoretical)
        self.R_true = A_true @ np.diag(source_powers_linear) @ A_true.conj().T + \
                     noise_power * np.eye(self.M)

    def test_convergence_criteria(self):
        """Test IAA convergence behavior with different tolerance levels."""
        # Test different convergence tolerances
        tolerances = [1e-3, 1e-6, 1e-9]

        for tol in tolerances:
            with self.subTest(tolerance=tol):
                iaa = IterativeAdaptiveApproach(
                    steering_vectors=self.A,
                    convergence_tol=tol,
                    max_iterations=100
                )

                # Should converge within max_iterations
                result = iaa.fit(self.X)

                # Verify convergence
                self.assertTrue(result.converged,
                               f"IAA failed to converge with tolerance {tol}")
                self.assertLessEqual(result.final_error, tol,
                                   f"Final error {result.final_error} exceeds tolerance {tol}")

                # Verify power spectrum is non-negative
                self.assertTrue(np.all(result.power_spectrum >= 0),
                               "Power spectrum contains negative values")

    def test_single_snapshot_capability(self):
        """Test IAA's ability to work with single snapshot data."""
        # Use only first snapshot
        X_single = self.X[:, [0]]

        iaa = IterativeAdaptiveApproach(steering_vectors=self.A)
        result = iaa.fit(X_single)

        # Should still detect sources (IAA's key advantage)
        self.assertTrue(result.converged, "IAA failed with single snapshot")

        # Should identify approximate source locations
        detected_peaks = result.find_peaks(threshold_db=3.0)
        self.assertGreaterEqual(len(detected_peaks), 2,
                               "Failed to detect sufficient sources with single snapshot")

    def test_weighted_least_squares_foundation(self):
        """Test the weighted least squares optimization foundation."""
        wls_solver = WeightedLeastSquaresSolver()

        # Test with known steering vectors and weights
        A_test = self.A[:, :10]  # Subset of steering vectors
        x_test = self.X[:, 0]    # Single observation

        # Initial uniform weights
        W_init = np.eye(self.M)

        # Solve weighted least squares: min ||Wx - WAz||²
        z_init = wls_solver.solve(A_test, x_test, W_init)

        # Verify solution properties
        self.assertEqual(z_init.shape[0], A_test.shape[1],
                        "Solution dimension mismatch")

        # Residual should be real and finite
        residual = np.linalg.norm(W_init @ (x_test - A_test @ z_init))
        self.assertTrue(np.isfinite(residual), "Residual is not finite")

        # Test with adaptive weights (IAA iteration)
        P_est = np.abs(z_init)**2  # Power estimates
        W_adaptive = self.compute_adaptive_weights(A_test, P_est)

        z_adaptive = wls_solver.solve(A_test, x_test, W_adaptive)

        # Adaptive solution should be different from uniform weights
        self.assertFalse(np.allclose(z_init, z_adaptive, rtol=1e-10),
                        "Adaptive weights produced identical solution")

    def test_matrix_conditioning_robustness(self):
        """Test IAA robustness to ill-conditioned matrices."""
        # Create poorly conditioned steering matrix
        angles_close = np.linspace(-0.01, 0.01, 10)  # Very close angles
        A_ill = np.exp(1j * 2 * np.pi * self.d *
                      np.arange(self.M)[:, np.newaxis] *
                      np.sin(angles_close[np.newaxis, :]) / self.wavelength)

        # Check condition number
        cond_num = np.linalg.cond(A_ill)
        self.assertGreater(cond_num, 1e10, "Matrix should be ill-conditioned for test")

        iaa = IterativeAdaptiveApproach(
            steering_vectors=A_ill,
            regularization=1e-8  # Small regularization
        )

        # Should handle ill-conditioning gracefully
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", np.ComplexWarning)
            result = iaa.fit(self.X[:, :5])  # Use fewer snapshots for harder problem

        # Should either converge or fail gracefully
        if result.converged:
            self.assertTrue(np.all(np.isfinite(result.power_spectrum)),
                           "Power spectrum contains invalid values")
        else:
            self.assertIsInstance(result.error_message, str,
                                "Failed to provide error message for ill-conditioned case")

    def test_steering_vector_estimation_accuracy(self):
        """Test accuracy of steering vector parameter estimation."""
        iaa = IterativeAdaptiveApproach(
            steering_vectors=self.A,
            convergence_tol=1e-8
        )

        result = iaa.fit(self.X)

        # Find peaks in power spectrum
        detected_peaks = result.find_peaks(threshold_db=3.0)
        detected_angles = self.theta[detected_peaks]

        # Should detect all true sources
        self.assertGreaterEqual(len(detected_peaks), len(self.true_angles),
                               f"Detected {len(detected_peaks)} sources, expected {len(self.true_angles)}")

        # Check angle estimation accuracy
        for true_angle in self.true_angles:
            min_error = np.min(np.abs(detected_angles - true_angle))
            self.assertLess(min_error, 0.1,
                           f"Angle estimation error {min_error:.3f} too large for angle {true_angle:.3f}")

    def test_iterative_weight_updating(self):
        """Test the iterative weight updating mechanism."""
        iaa = IterativeAdaptiveApproach(steering_vectors=self.A)

        # Track weights through iterations
        weight_history = []
        power_history = []

        # Mock the iteration tracking (normally internal)
        class TrackingIAA(IterativeAdaptiveApproach):
            def _iteration_callback(self, iteration, weights, powers, error):
                weight_history.append(weights.copy())
                power_history.append(powers.copy())
                return False  # Continue iterating

        tracking_iaa = TrackingIAA(steering_vectors=self.A, max_iterations=10)
        result = tracking_iaa.fit(self.X)

        # Verify weights evolved during iteration
        if len(weight_history) > 1:
            initial_weights = weight_history[0]
            final_weights = weight_history[-1]

            # Weights should change during iteration
            weight_change = np.linalg.norm(final_weights - initial_weights, 'fro')
            self.assertGreater(weight_change, 1e-12,
                              "Weights did not evolve during iteration")

            # Powers should converge (change less in later iterations)
            if len(power_history) > 3:
                early_change = np.linalg.norm(power_history[1] - power_history[0])
                late_change = np.linalg.norm(power_history[-1] - power_history[-2])
                self.assertLess(late_change, early_change,
                               "Powers should converge (change less in later iterations)")

    def test_edge_cases_robustness(self):
        """Test IAA robustness to edge cases and bad inputs."""

        # Test 1: Zero input
        X_zero = np.zeros((self.M, self.N), dtype=complex)
        iaa = IterativeAdaptiveApproach(steering_vectors=self.A)

        result = iaa.fit(X_zero)
        self.assertTrue(np.all(np.isfinite(result.power_spectrum)),
                       "Zero input produced invalid power spectrum")

        # Test 2: Single sample
        X_single_sample = self.X[:, [0]]
        result = iaa.fit(X_single_sample)
        self.assertTrue(result.converged or result.iterations > 0,
                       "Failed to handle single sample case")

        # Test 3: More sources than array elements
        A_oversized = self.A[:, :self.M + 5]  # More columns than rows
        iaa_over = IterativeAdaptiveApproach(steering_vectors=A_oversized)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = iaa_over.fit(self.X)

        # Should handle gracefully (may not converge but shouldn't crash)
        self.assertIsNotNone(result, "Failed to handle oversized steering matrix")

        # Test 4: NaN/Inf in input
        X_bad = self.X.copy()
        X_bad[0, 0] = np.nan
        X_bad[1, 1] = np.inf

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = iaa.fit(X_bad)

        # Should detect invalid input
        self.assertFalse(result.converged or
                        "invalid" in result.error_message.lower(),
                        "Failed to handle NaN/Inf input appropriately")

    def test_memory_computational_limits(self):
        """Test IAA behavior with large problem sizes."""
        # Create moderately large problem
        N_large = 512   # Angle grid points
        M_large = 16    # Array elements

        angles_large = np.linspace(-np.pi/2, np.pi/2, N_large)
        A_large = np.exp(1j * 2 * np.pi * self.d *
                        np.arange(M_large)[:, np.newaxis] *
                        np.sin(angles_large[np.newaxis, :]) / self.wavelength)

        # Generate test data for larger problem
        X_large = np.random.randn(M_large, 100) + 1j * np.random.randn(M_large, 100)

        iaa_large = IterativeAdaptiveApproach(
            steering_vectors=A_large,
            max_iterations=20  # Limit iterations for speed
        )

        # Should complete without memory errors
        import time
        start_time = time.time()
        result = iaa_large.fit(X_large)
        elapsed_time = time.time() - start_time

        # Basic performance check (should complete in reasonable time)
        self.assertLess(elapsed_time, 60.0,  # 1 minute limit
                       f"Large problem took too long: {elapsed_time:.2f}s")

        # Result should be valid
        self.assertEqual(result.power_spectrum.shape[0], N_large,
                        "Output dimension mismatch for large problem")

    def compute_adaptive_weights(self, A, P):
        """Helper function to compute adaptive weights based on power estimates."""
        # Implement adaptive weighting as used in IAA
        # W = (sum_k P_k * a_k * a_k^H + sigma^2 * I)^-1

        R_est = np.zeros((A.shape[0], A.shape[0]), dtype=complex)
        for k, p_k in enumerate(P):
            a_k = A[:, k]
            R_est += p_k * np.outer(a_k, a_k.conj())

        # Add small regularization
        R_est += 1e-8 * np.eye(A.shape[0])

        try:
            W = np.linalg.inv(R_est)
        except LinAlgError:
            # Fallback to regularized version
            W = np.linalg.inv(R_est + 1e-6 * np.eye(A.shape[0]))

        return W


class TestIAA1D(unittest.TestCase):
    """Test cases for 1D IAA implementation (temporal/frequency estimation)."""

    def setUp(self):
        """Set up 1D test scenarios."""
        self.N = 128
        self.fs = 1000.0  # Sampling frequency
        self.frequencies = np.array([100.0, 200.0, 350.0])  # Hz
        self.amplitudes = np.array([1.0, 0.8, 1.2])
        self.snr_db = 15.0

        # Generate test signal
        t = np.arange(self.N) / self.fs
        self.signal = np.sum([amp * np.exp(2j * np.pi * freq * t)
                             for amp, freq in zip(self.amplitudes, self.frequencies)], axis=0)

        # Add noise
        noise_power = 10**(-self.snr_db / 10)
        noise = np.sqrt(noise_power / 2) * (np.random.randn(self.N) + 1j * np.random.randn(self.N))
        self.noisy_signal = self.signal + noise

    def test_frequency_estimation_accuracy(self):
        """Test 1D IAA frequency estimation accuracy."""
        freq_grid = np.linspace(0, self.fs/2, 256)

        iaa_1d = IAA_1D(frequency_grid=freq_grid)
        result = iaa_1d.fit(self.noisy_signal)

        # Find peaks in power spectrum
        peaks = result.find_peaks(threshold_db=6.0)
        estimated_freqs = freq_grid[peaks]

        # Should detect all true frequencies
        self.assertGreaterEqual(len(peaks), len(self.frequencies),
                               f"Detected {len(peaks)} frequencies, expected {len(self.frequencies)}")

        # Check frequency estimation accuracy
        for true_freq in self.frequencies:
            min_error = np.min(np.abs(estimated_freqs - true_freq))
            self.assertLess(min_error, 5.0,  # 5 Hz tolerance
                           f"Frequency estimation error {min_error:.1f} Hz too large")

    def test_temporal_correlation_structure(self):
        """Test IAA handling of temporal correlation in 1D signals."""
        # Create correlated signal (AR process)
        ar_coeffs = np.array([0.8, -0.3])  # AR(2) coefficients

        # Generate AR signal
        ar_signal = np.zeros(self.N, dtype=complex)
        noise = np.random.randn(self.N) + 1j * np.random.randn(self.N)

        for n in range(2, self.N):
            ar_signal[n] = (ar_coeffs[0] * ar_signal[n-1] +
                           ar_coeffs[1] * ar_signal[n-2] + noise[n])

        # Apply 1D IAA
        freq_grid = np.linspace(-self.fs/2, self.fs/2, 256)
        iaa_1d = IAA_1D(frequency_grid=freq_grid)
        result = iaa_1d.fit(ar_signal)

        # Should produce valid spectral estimate
        self.assertTrue(result.converged, "IAA failed on correlated 1D signal")
        self.assertTrue(np.all(result.power_spectrum >= 0),
                       "Negative power values in 1D spectral estimate")


class TestIAA2D(unittest.TestCase):
    """Test cases for 2D IAA implementation (range-Doppler imaging)."""

    def setUp(self):
        """Set up 2D range-Doppler test scenarios."""
        self.N_range = 64
        self.N_doppler = 32
        self.num_targets = 4

        # Target parameters (range, Doppler, RCS)
        self.targets = [
            {'range_idx': 20, 'doppler_idx': 8, 'rcs': 10.0},
            {'range_idx': 35, 'doppler_idx': 15, 'rcs': 8.0},
            {'range_idx': 45, 'doppler_idx': 20, 'rcs': 12.0},
            {'range_idx': 50, 'doppler_idx': 25, 'rcs': 6.0}
        ]

        # Generate 2D range-Doppler test data
        self.generate_2d_test_data()

    def generate_2d_test_data(self):
        """Generate synthetic 2D range-Doppler data."""
        # Create clean range-Doppler map
        self.clean_map = np.zeros((self.N_range, self.N_doppler), dtype=complex)

        for target in self.targets:
            r_idx = target['range_idx']
            d_idx = target['doppler_idx']
            rcs = 10**(target['rcs'] / 10)  # Convert to linear

            # Add target with some spread (realistic radar response)
            phase = np.random.uniform(0, 2*np.pi)
            self.clean_map[r_idx, d_idx] = np.sqrt(rcs) * np.exp(1j * phase)

            # Add some spread to adjacent cells
            for dr in [-1, 0, 1]:
                for dd in [-1, 0, 1]:
                    if (dr != 0 or dd != 0) and \
                       0 <= r_idx + dr < self.N_range and \
                       0 <= d_idx + dd < self.N_doppler:
                        spread_factor = 0.1 * np.exp(-(dr**2 + dd**2))
                        self.clean_map[r_idx + dr, d_idx + dd] += \
                            spread_factor * np.sqrt(rcs) * np.exp(1j * phase)

        # Add noise
        noise_power = 0.1  # Linear noise power
        noise = np.sqrt(noise_power / 2) * (
            np.random.randn(self.N_range, self.N_doppler) +
            1j * np.random.randn(self.N_range, self.N_doppler)
        )

        self.noisy_map = self.clean_map + noise

    def test_2d_target_detection(self):
        """Test 2D IAA target detection in range-Doppler space."""
        # Create range and Doppler grids
        range_grid = np.arange(self.N_range)
        doppler_grid = np.arange(self.N_doppler)

        iaa_2d = IAA_2D(range_grid=range_grid, doppler_grid=doppler_grid)
        result = iaa_2d.fit(self.noisy_map)

        # Should converge
        self.assertTrue(result.converged, "2D IAA failed to converge")

        # Find detected targets
        detected_targets = result.find_peaks_2d(threshold_db=3.0)

        # Should detect most targets
        self.assertGreaterEqual(len(detected_targets), len(self.targets) - 1,
                               "Failed to detect sufficient targets in 2D")

        # Check detection accuracy
        for target in self.targets:
            true_pos = (target['range_idx'], target['doppler_idx'])
            min_distance = min([np.sqrt((det[0] - true_pos[0])**2 +
                                      (det[1] - true_pos[1])**2)
                               for det in detected_targets])

            self.assertLess(min_distance, 3.0,
                           f"Target at {true_pos} not detected within 3 cells")

    def test_2d_resolution_improvement(self):
        """Test 2D IAA resolution improvement over standard FFT."""
        # Compare with standard 2D FFT
        fft_result = np.abs(np.fft.fft2(self.noisy_map))**2

        # Apply 2D IAA
        range_grid = np.arange(self.N_range)
        doppler_grid = np.arange(self.N_doppler)

        iaa_2d = IAA_2D(range_grid=range_grid, doppler_grid=doppler_grid)
        iaa_result = iaa_2d.fit(self.noisy_map)

        # Compare peak-to-sidelobe ratios
        for target in self.targets:
            r_idx, d_idx = target['range_idx'], target['doppler_idx']

            # IAA peak value
            iaa_peak = iaa_result.power_spectrum[r_idx, d_idx]

            # FFT peak value
            fft_peak = fft_result[r_idx, d_idx]

            # Check area around peak for sidelobes
            r_slice = slice(max(0, r_idx-3), min(self.N_range, r_idx+4))
            d_slice = slice(max(0, d_idx-3), min(self.N_doppler, d_idx+4))

            iaa_area = iaa_result.power_spectrum[r_slice, d_slice]
            fft_area = fft_result[r_slice, d_slice]

            # Remove peak from area
            iaa_area_no_peak = iaa_area.copy()
            fft_area_no_peak = fft_area.copy()
            iaa_area_no_peak[3, 3] = 0  # Center position
            fft_area_no_peak[3, 3] = 0

            # Peak-to-sidelobe ratios
            iaa_pslr = iaa_peak / (np.max(iaa_area_no_peak) + 1e-12)
            fft_pslr = fft_peak / (np.max(fft_area_no_peak) + 1e-12)

            # IAA should have better peak-to-sidelobe ratio
            if fft_pslr > 1.0:  # Only compare if FFT has reasonable peak
                self.assertGreater(iaa_pslr, fft_pslr,
                                  f"IAA PSLR {iaa_pslr:.2f} not better than FFT {fft_pslr:.2f}")


if __name__ == '__main__':
    # Run tests with detailed output
    unittest.main(verbosity=2)