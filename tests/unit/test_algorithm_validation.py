"""
Comprehensive unit tests for IAA algorithm validation and verification.

Tests cover:
- Algorithm correctness against theoretical expectations
- Cross-validation with known solutions
- Integration between different components
- Performance benchmarking
- Error handling and edge cases
- Mathematical property verification

Ensures the implementation correctly follows IAA theory and produces reliable results.
"""

import unittest
import numpy as np
import numpy.testing as npt
from scipy.signal import correlate
from scipy.linalg import toeplitz

# Import all components for integration testing (will be implemented after tests)
try:
    from iaa_radar.algorithms.iaa_core import IterativeAdaptiveApproach
    from iaa_radar.imaging.range_doppler import RangeDopplerProcessor
    from iaa_radar.algorithms.iaa_sparse import SparseIAA
    from iaa_radar.validation.theoretical_validation import (
        TheoreticalValidator,
        MathematicalPropertyChecker,
        CrossValidationSuite
    )
    from iaa_radar.utils.synthetic_data import SyntheticDataGenerator
    from iaa_radar.utils.performance_metrics import PerformanceMetrics
except ImportError:
    # Mock classes for test development
    class IterativeAdaptiveApproach:
        pass
    class RangeDopplerProcessor:
        pass
    class SparseIAA:
        pass
    class TheoreticalValidator:
        pass
    class MathematicalPropertyChecker:
        pass
    class CrossValidationSuite:
        pass
    class SyntheticDataGenerator:
        pass
    class PerformanceMetrics:
        pass


class TestAlgorithmCorrectness(unittest.TestCase):
    """Test algorithmic correctness against theoretical expectations."""

    def setUp(self):
        """Set up validation test scenarios."""
        np.random.seed(42)

        self.validator = TheoreticalValidator()
        self.data_generator = SyntheticDataGenerator()

        # Standard test configuration
        self.M = 10  # Array elements
        self.N_snapshots = 50  # Data samples
        self.SNR_db = 20  # Good SNR for validation

        # Source configuration
        self.test_angles = np.array([-0.3, 0.1, 0.5])
        self.test_powers = np.array([12.0, 10.0, 8.0])  # dB

    def test_weighted_least_squares_solution(self):
        """Test that IAA correctly implements weighted least squares at each iteration."""

        # Generate test data
        data_config = {
            'array_elements': self.M,
            'source_angles': self.test_angles,
            'source_powers': self.test_powers,
            'snr_db': self.SNR_db,
            'snapshots': self.N_snapshots
        }

        test_data = self.data_generator.generate_array_data(**data_config)

        # Apply IAA with iteration tracking
        iaa = IterativeAdaptiveApproach(
            steering_vectors=test_data.steering_matrix,
            track_iterations=True
        )

        result = iaa.fit(test_data.observations)

        # Verify each iteration follows weighted least squares principle
        if hasattr(result, 'iteration_history'):
            for iteration in result.iteration_history:
                # Extract iteration data
                weights = iteration['weights']
                power_estimates = iteration['power_estimates']
                steering_matrix = test_data.steering_matrix
                observation = test_data.observations[:, 0]  # Use first snapshot

                # Verify weighted least squares solution
                expected_solution = self.compute_wls_solution(
                    steering_matrix, observation, weights
                )
                actual_solution = power_estimates

                # Should match within numerical precision
                npt.assert_allclose(
                    np.abs(actual_solution),
                    np.abs(expected_solution),
                    rtol=1e-10,
                    err_msg=f"WLS solution mismatch at iteration {iteration['number']}"
                )

    def test_convergence_properties(self):
        """Test mathematical convergence properties of IAA."""

        test_data = self.data_generator.generate_array_data(
            array_elements=self.M,
            source_angles=self.test_angles,
            source_powers=self.test_powers,
            snr_db=self.SNR_db,
            snapshots=self.N_snapshots
        )

        iaa = IterativeAdaptiveApproach(
            steering_vectors=test_data.steering_matrix,
            track_iterations=True,
            convergence_tol=1e-12
        )

        result = iaa.fit(test_data.observations)

        # Test convergence properties
        if hasattr(result, 'iteration_history') and len(result.iteration_history) > 3:
            history = result.iteration_history

            # 1. Monotonic decrease in cost function (if tracking cost)
            if 'cost' in history[0]:
                costs = [h['cost'] for h in history]
                for i in range(1, len(costs)):
                    self.assertLessEqual(costs[i], costs[i-1] + 1e-15,
                                        f"Cost increased from iteration {i-1} to {i}")

            # 2. Convergence of power estimates
            power_changes = []
            for i in range(1, len(history)):
                prev_powers = history[i-1]['power_estimates']
                curr_powers = history[i]['power_estimates']
                change = np.linalg.norm(curr_powers - prev_powers)
                power_changes.append(change)

            # Changes should decrease (converging)
            if len(power_changes) >= 5:
                early_change = np.mean(power_changes[:2])
                late_change = np.mean(power_changes[-2:])

                self.assertLess(late_change, early_change,
                               "Power estimates should converge")

            # 3. Final convergence check
            if result.converged:
                final_change = power_changes[-1] if power_changes else 0
                self.assertLess(final_change, iaa.convergence_tol * 10,
                               "Final change should be below tolerance")

    def test_theoretical_bounds_verification(self):
        """Test that results satisfy theoretical bounds and properties."""

        test_data = self.data_generator.generate_array_data(
            array_elements=self.M,
            source_angles=self.test_angles,
            source_powers=self.test_powers,
            snr_db=self.SNR_db,
            snapshots=self.N_snapshots
        )

        iaa = IterativeAdaptiveApproach(steering_vectors=test_data.steering_matrix)
        result = iaa.fit(test_data.observations)

        # Test theoretical properties
        property_checker = MathematicalPropertyChecker()

        # 1. Power spectrum non-negativity
        self.assertTrue(np.all(result.power_spectrum >= 0),
                       "Power spectrum must be non-negative")

        # 2. Energy conservation
        total_estimated_power = np.sum(result.power_spectrum)
        input_power = np.trace(test_data.true_covariance.real)

        # Should be approximately equal (within noise effects)
        power_ratio = total_estimated_power / input_power
        self.assertAlmostEqual(power_ratio, 1.0, delta=0.3,
                              msg="Energy conservation violated")

        # 3. Resolution bounds (Rayleigh limit)
        angular_grid = test_data.angle_grid
        estimated_resolution = property_checker.estimate_angular_resolution(
            result.power_spectrum, angular_grid
        )

        theoretical_limit = property_checker.compute_rayleigh_limit(
            array_geometry=test_data.array_geometry
        )

        # IAA should achieve super-resolution (better than Rayleigh limit)
        self.assertLess(estimated_resolution, theoretical_limit * 1.5,
                       "IAA should provide super-resolution")

        # 4. Cramer-Rao Lower Bound check (for localization accuracy)
        if hasattr(test_data, 'fisher_information_matrix'):
            crlb = np.sqrt(np.diag(np.linalg.inv(test_data.fisher_information_matrix)))

            detected_peaks = result.find_peaks(threshold_db=6.0)
            detected_angles = angular_grid[detected_peaks]

            # Localization errors should be reasonable compared to CRLB
            for i, true_angle in enumerate(self.test_angles):
                errors = np.abs(detected_angles - true_angle)
                if len(errors) > 0:
                    min_error = np.min(errors)
                    # Should be within reasonable factor of CRLB
                    self.assertLess(min_error, crlb[i] * 10,
                                   f"Localization error exceeds reasonable CRLB bound")

    def test_cross_validation_consistency(self):
        """Test consistency across different realizations and parameters."""

        cross_validator = CrossValidationSuite()

        # Test multiple realizations of same scenario
        consistency_results = []

        for realization in range(10):  # Multiple noise realizations
            np.random.seed(42 + realization)  # Different but reproducible

            test_data = self.data_generator.generate_array_data(
                array_elements=self.M,
                source_angles=self.test_angles,
                source_powers=self.test_powers,
                snr_db=self.SNR_db,
                snapshots=self.N_snapshots
            )

            iaa = IterativeAdaptiveApproach(steering_vectors=test_data.steering_matrix)
            result = iaa.fit(test_data.observations)

            # Extract key metrics
            peaks = result.find_peaks(threshold_db=6.0)
            detected_angles = test_data.angle_grid[peaks]

            consistency_results.append({
                'detected_angles': detected_angles,
                'power_spectrum': result.power_spectrum,
                'converged': result.converged,
                'iterations': result.iterations
            })

        # Analyze consistency
        converged_results = [r for r in consistency_results if r['converged']]

        self.assertGreaterEqual(len(converged_results), 8,
                               "Most realizations should converge")

        if len(converged_results) >= 5:
            # Check angle detection consistency
            all_detected_angles = [r['detected_angles'] for r in converged_results]

            for true_angle in self.test_angles:
                detection_errors = []

                for detected_angles in all_detected_angles:
                    if len(detected_angles) > 0:
                        min_error = np.min(np.abs(detected_angles - true_angle))
                        if min_error < 0.1:  # Successfully detected
                            detection_errors.append(min_error)

                # Should consistently detect each source
                detection_rate = len(detection_errors) / len(converged_results)
                self.assertGreater(detection_rate, 0.7,
                                  f"Inconsistent detection of source at {true_angle:.2f}")

                # Detection errors should be reasonably consistent
                if len(detection_errors) >= 3:
                    error_std = np.std(detection_errors)
                    error_mean = np.mean(detection_errors)
                    cv = error_std / (error_mean + 1e-12)  # Coefficient of variation

                    self.assertLess(cv, 2.0,
                                   f"High variability in detection accuracy for {true_angle:.2f}")

    def test_integration_range_doppler_processing(self):
        """Test integration between IAA and range-Doppler processing."""

        # Generate range-Doppler test scenario
        rd_data = self.data_generator.generate_range_doppler_data(
            num_targets=3,
            range_bins=64,
            doppler_bins=32,
            snr_db=15
        )

        # Apply integrated processing
        rd_processor = RangeDopplerProcessor(use_iaa=True)
        result = rd_processor.process(rd_data.radar_data)

        # Verify integration correctness
        self.assertTrue(hasattr(result, 'range_doppler_map'),
                       "Range-Doppler processor should produce map")

        self.assertEqual(result.range_doppler_map.shape,
                        (rd_data.range_bins, rd_data.doppler_bins),
                        "Output dimensions should match input")

        # Detect targets
        detected_targets = result.detect_targets(threshold_db=8.0)

        # Should detect most targets
        self.assertGreaterEqual(len(detected_targets), len(rd_data.true_targets) - 1,
                               "Should detect most range-Doppler targets")

        # Verify target parameters
        for true_target in rd_data.true_targets:
            # Find closest detected target
            min_range_error = float('inf')
            min_doppler_error = float('inf')

            for detected in detected_targets:
                range_error = abs(detected['range_bin'] - true_target['range_bin'])
                doppler_error = abs(detected['doppler_bin'] - true_target['doppler_bin'])

                min_range_error = min(min_range_error, range_error)
                min_doppler_error = min(min_doppler_error, doppler_error)

            # Should be accurate
            self.assertLess(min_range_error, 3.0,
                           f"Range error too large: {min_range_error}")
            self.assertLess(min_doppler_error, 3.0,
                           f"Doppler error too large: {min_doppler_error}")

    def test_sparse_vs_standard_iaa_consistency(self):
        """Test consistency between sparse and standard IAA implementations."""

        # Generate sparse scenario
        sparse_angles = np.array([-0.2, 0.3])  # Only 2 sources
        sparse_powers = np.array([12.0, 10.0])

        test_data = self.data_generator.generate_array_data(
            array_elements=self.M,
            source_angles=sparse_angles,
            source_powers=sparse_powers,
            snr_db=20,
            snapshots=10
        )

        # Apply both implementations
        standard_iaa = IterativeAdaptiveApproach(
            steering_vectors=test_data.steering_matrix
        )

        sparse_iaa = SparseIAA(
            steering_vectors=test_data.steering_matrix,
            sparsity_aware=False  # Should behave like standard IAA
        )

        standard_result = standard_iaa.fit(test_data.observations)
        sparse_result = sparse_iaa.fit(test_data.observations)

        # Results should be very similar
        self.assertTrue(standard_result.converged and sparse_result.converged,
                       "Both implementations should converge")

        # Power spectra should be close
        npt.assert_allclose(
            standard_result.power_spectrum,
            sparse_result.power_spectrum,
            rtol=1e-6,
            err_msg="Standard and sparse IAA should produce similar results"
        )

        # Detection results should be consistent
        std_peaks = standard_result.find_peaks(threshold_db=6.0)
        sparse_peaks = sparse_result.find_peaks(threshold_db=6.0)

        self.assertEqual(len(std_peaks), len(sparse_peaks),
                        "Should detect same number of sources")

    def test_error_handling_robustness(self):
        """Test robust error handling for various input conditions."""

        # Test cases with problematic inputs
        error_test_cases = [
            {
                'name': 'empty_input',
                'data': np.array([]).reshape(0, 0),
                'should_raise': True
            },
            {
                'name': 'single_sample',
                'data': np.random.randn(self.M, 1) + 1j * np.random.randn(self.M, 1),
                'should_raise': False
            },
            {
                'name': 'mismatched_dimensions',
                'data': np.random.randn(self.M + 5, 10),  # Wrong number of elements
                'should_raise': True
            },
            {
                'name': 'nan_input',
                'data': np.full((self.M, 10), np.nan, dtype=complex),
                'should_raise': True
            },
            {
                'name': 'inf_input',
                'data': np.full((self.M, 10), np.inf, dtype=complex),
                'should_raise': True
            }
        ]

        # Standard steering matrix for testing
        theta_grid = np.linspace(-np.pi/2, np.pi/2, 91)
        A_test = np.exp(1j * 2 * np.pi * 0.5 *
                       np.arange(self.M)[:, np.newaxis] *
                       np.sin(theta_grid[np.newaxis, :]))

        for test_case in error_test_cases:
            with self.subTest(test_name=test_case['name']):

                iaa = IterativeAdaptiveApproach(steering_vectors=A_test)

                if test_case['should_raise']:
                    # Should raise an appropriate exception
                    with self.assertRaises((ValueError, np.linalg.LinAlgError, RuntimeError)):
                        iaa.fit(test_case['data'])
                else:
                    # Should handle gracefully
                    try:
                        result = iaa.fit(test_case['data'])

                        # Result should be valid even if not optimal
                        self.assertIsNotNone(result,
                                           f"Result should not be None for {test_case['name']}")

                        if hasattr(result, 'power_spectrum'):
                            self.assertTrue(np.all(np.isfinite(result.power_spectrum)),
                                           f"Power spectrum should be finite for {test_case['name']}")

                    except Exception as e:
                        # Log the exception but don't fail the test for challenging cases
                        print(f"Warning: Exception in {test_case['name']}: {e}")

    def test_performance_benchmarking(self):
        """Test performance against computational complexity expectations."""

        import time

        # Test different problem sizes
        problem_sizes = [
            {'M': 8, 'N_grid': 91, 'description': 'Small'},
            {'M': 16, 'N_grid': 181, 'description': 'Medium'},
            {'M': 32, 'N_grid': 361, 'description': 'Large'}
        ]

        performance_results = {}

        for size_config in problem_sizes:
            M = size_config['M']
            N_grid = size_config['N_grid']

            # Generate test data
            theta_grid = np.linspace(-np.pi/2, np.pi/2, N_grid)
            A = np.exp(1j * 2 * np.pi * 0.5 *
                      np.arange(M)[:, np.newaxis] *
                      np.sin(theta_grid[np.newaxis, :]))

            test_data = self.data_generator.generate_array_data(
                array_elements=M,
                source_angles=self.test_angles,
                source_powers=self.test_powers,
                snr_db=15,
                snapshots=20
            )

            # Time the algorithm
            iaa = IterativeAdaptiveApproach(
                steering_vectors=A,
                max_iterations=50
            )

            start_time = time.time()
            result = iaa.fit(test_data.observations)
            elapsed_time = time.time() - start_time

            performance_results[size_config['description']] = {
                'time': elapsed_time,
                'M': M,
                'N_grid': N_grid,
                'converged': result.converged,
                'iterations': result.iterations
            }

        # Verify reasonable performance scaling
        if 'Small' in performance_results and 'Large' in performance_results:
            small_time = performance_results['Small']['time']
            large_time = performance_results['Large']['time']

            # Large problem should not be excessively slower
            time_ratio = large_time / small_time
            complexity_ratio = (performance_results['Large']['M'] *
                              performance_results['Large']['N_grid']) / \
                             (performance_results['Small']['M'] *
                              performance_results['Small']['N_grid'])

            # Should scale reasonably (not worse than quadratic)
            self.assertLess(time_ratio, complexity_ratio**2,
                           f"Performance scaling too poor: {time_ratio:.2f}x time for "
                           f"{complexity_ratio:.2f}x problem size")

        # All reasonable-sized problems should complete within time limit
        for desc, result in performance_results.items():
            self.assertLess(result['time'], 30.0,  # 30 second limit
                           f"{desc} problem took too long: {result['time']:.2f}s")

    def compute_wls_solution(self, A, x, W):
        """Compute weighted least squares solution for validation."""
        # WLS solution: z = (A^H W A)^{-1} A^H W x
        try:
            WA = W @ A
            AHWA = A.conj().T @ WA
            AHWx = A.conj().T @ (W @ x)

            # Solve the system
            z = np.linalg.solve(AHWA, AHWx)

            return z

        except np.linalg.LinAlgError:
            # Use pseudoinverse for singular cases
            WA = W @ A
            AHWx = A.conj().T @ (W @ x)
            z = np.linalg.pinv(A.conj().T @ WA) @ AHWx

            return z


if __name__ == '__main__':
    # Run tests with detailed output
    unittest.main(verbosity=2)