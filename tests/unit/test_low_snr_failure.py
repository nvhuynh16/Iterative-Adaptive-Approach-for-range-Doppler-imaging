"""
Comprehensive unit tests for IAA low SNR failure cases and limitations.

Tests cover:
- Performance degradation at low SNR levels
- Noise sensitivity and amplification effects
- Matrix conditioning failures
- Convergence issues in noisy environments
- Regularization effectiveness
- Comparison with robust alternatives

Based on research showing IAA limitations:
- Non-full rank matrix issues in low SNR
- Noise amplification in iterative process
- Heavy-tailed noise vulnerability
"""

import unittest
import numpy as np
import numpy.testing as npt
from scipy.linalg import svd, cond
import warnings

# Import our implementations (will be implemented after tests)
try:
    from iaa_radar.algorithms.iaa_core import IterativeAdaptiveApproach
    from iaa_radar.algorithms.robust_iaa import (
        RegularizedIAA,
        WeightedIAA,
        RobustIAA
    )
    from iaa_radar.validation.performance_analysis import (
        SNRPerformanceAnalyzer,
        ConvergenceAnalyzer,
        NoiseAnalyzer
    )
except ImportError:
    # Mock classes for test development
    class IterativeAdaptiveApproach:
        pass
    class RegularizedIAA:
        pass
    class WeightedIAA:
        pass
    class RobustIAA:
        pass
    class SNRPerformanceAnalyzer:
        pass
    class ConvergenceAnalyzer:
        pass
    class NoiseAnalyzer:
        pass


class TestLowSNRFailureModes(unittest.TestCase):
    """Test cases for IAA failure modes in low SNR conditions."""

    def setUp(self):
        """Set up low SNR test scenarios."""
        np.random.seed(42)

        # Array parameters
        self.M = 8   # Small array for challenging conditions
        self.wavelength = 1.0
        self.d = self.wavelength / 2

        # Source parameters
        self.angles = np.array([-0.2, 0.3])
        self.powers = np.array([10.0, 8.0])  # dB

        # Angular grid
        self.N_grid = 121
        self.theta_grid = np.linspace(-np.pi/2, np.pi/2, self.N_grid)

        # Generate steering matrix
        self.A = np.exp(1j * 2 * np.pi * self.d *
                       np.arange(self.M)[:, np.newaxis] *
                       np.sin(self.theta_grid[np.newaxis, :]) / self.wavelength)

        # SNR test range (including very low values)
        self.snr_range = np.arange(-10, 31, 5)  # -10 to 30 dB

    def test_snr_performance_degradation(self):
        """Test systematic performance degradation as SNR decreases."""

        performance_analyzer = SNRPerformanceAnalyzer()
        results = {}

        for snr_db in self.snr_range:
            with self.subTest(snr_db=snr_db):

                # Generate data at specific SNR
                X = self.generate_low_snr_data(snr_db, snapshots=10)

                # Apply standard IAA
                iaa = IterativeAdaptiveApproach(
                    steering_vectors=self.A,
                    convergence_tol=1e-6,
                    max_iterations=100
                )

                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        result = iaa.fit(X)

                    # Analyze performance
                    performance_metrics = performance_analyzer.analyze_result(
                        result, self.angles, self.theta_grid
                    )

                    results[snr_db] = performance_metrics

                    # Basic sanity checks
                    if snr_db >= 10:
                        # Should work well at reasonable SNR
                        self.assertTrue(result.converged,
                                       f"IAA should converge at {snr_db} dB SNR")

                        self.assertGreaterEqual(performance_metrics.num_detected, len(self.angles),
                                               f"Should detect sources at {snr_db} dB")

                    elif snr_db <= -5:
                        # Expected to have difficulties at very low SNR
                        if result.converged:
                            # If it converges, accuracy may be poor
                            self.assertGreater(performance_metrics.avg_localization_error, 0.1,
                                              f"High localization error expected at {snr_db} dB")

                except Exception as e:
                    # Failure expected at very low SNR
                    results[snr_db] = {
                        'converged': False,
                        'error': str(e),
                        'snr_db': snr_db
                    }

                    if snr_db >= 0:
                        # Should not fail above 0 dB
                        self.fail(f"Unexpected failure at {snr_db} dB: {e}")

        # Analyze trends across SNR
        self.verify_snr_performance_trends(results)

    def test_noise_amplification_effects(self):
        """Test noise amplification in IAA iterative process."""

        noise_analyzer = NoiseAnalyzer()

        # Test at borderline SNR where noise amplification is critical
        snr_test = 3  # dB - challenging but should work
        X = self.generate_low_snr_data(snr_test, snapshots=5)

        # Track noise through iterations
        tracking_iaa = self.create_tracking_iaa()

        result = tracking_iaa.fit(X)

        if hasattr(tracking_iaa, 'iteration_history'):
            history = tracking_iaa.iteration_history

            # Analyze noise amplification
            noise_levels = []
            for iteration in history:
                # Estimate noise level in power spectrum
                power_spectrum = iteration['power_spectrum']
                noise_level = noise_analyzer.estimate_noise_floor(power_spectrum)
                noise_levels.append(noise_level)

            # Check for noise amplification
            if len(noise_levels) > 2:
                initial_noise = noise_levels[0]
                final_noise = noise_levels[-1]

                # Some noise amplification is expected, but should be bounded
                amplification_db = 10 * np.log10(final_noise / initial_noise)

                self.assertLess(amplification_db, 10.0,
                               f"Excessive noise amplification: {amplification_db:.1f} dB")

                # Check for noise amplification trend
                if len(noise_levels) > 5:
                    # Should stabilize, not keep growing
                    late_trend = np.mean(noise_levels[-3:]) - np.mean(noise_levels[-6:-3])
                    self.assertLess(late_trend, initial_noise * 0.1,
                                   "Noise should stabilize in later iterations")

    def test_matrix_conditioning_failures(self):
        """Test IAA failures due to poor matrix conditioning at low SNR."""

        # Test different snapshot counts and SNR levels
        test_cases = [
            {'snapshots': 1, 'snr_db': -5},  # Very challenging
            {'snapshots': 3, 'snr_db': 0},   # Challenging
            {'snapshots': 5, 'snr_db': 5},   # Moderate
        ]

        for case in test_cases:
            with self.subTest(**case):

                X = self.generate_low_snr_data(case['snr_db'], case['snapshots'])

                # Compute sample covariance matrix
                R_sample = (X @ X.conj().T) / case['snapshots']

                # Check conditioning
                cond_number = cond(R_sample)

                iaa = IterativeAdaptiveApproach(steering_vectors=self.A)

                if cond_number > 1e12:  # Severely ill-conditioned
                    # IAA may fail or produce poor results
                    try:
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            result = iaa.fit(X)

                        if result.converged:
                            # If it converges, check for numerical issues
                            self.assertTrue(np.all(np.isfinite(result.power_spectrum)),
                                           "Power spectrum contains invalid values")

                            # Performance should be degraded
                            peaks = result.find_peaks(threshold_db=3.0)
                            if len(peaks) == 0:
                                self.skipTest(f"No peaks detected at conditioning {cond_number:.2e}")

                    except (np.linalg.LinAlgError, RuntimeError, ValueError):
                        # Expected failure due to poor conditioning
                        pass

                else:
                    # Should handle reasonably conditioned problems
                    result = iaa.fit(X)

                    if case['snr_db'] >= 0:
                        self.assertTrue(result.converged or result.iterations > 5,
                                       f"Should make progress with conditioning {cond_number:.2e}")

    def test_convergence_failure_analysis(self):
        """Test convergence failure patterns at low SNR."""

        convergence_analyzer = ConvergenceAnalyzer()

        # Test scenarios likely to cause convergence issues
        difficult_scenarios = [
            {'snr_db': -5, 'snapshots': 1, 'description': 'Very low SNR, single snapshot'},
            {'snr_db': 0, 'snapshots': 2, 'description': 'Low SNR, few snapshots'},
            {'snr_db': 3, 'snapshots': 1, 'description': 'Moderate SNR, single snapshot'},
        ]

        for scenario in difficult_scenarios:
            with self.subTest(description=scenario['description']):

                X = self.generate_low_snr_data(scenario['snr_db'], scenario['snapshots'])

                # Different convergence tolerances
                tolerances = [1e-3, 1e-6, 1e-9]

                for tol in tolerances:
                    iaa = IterativeAdaptiveApproach(
                        steering_vectors=self.A,
                        convergence_tol=tol,
                        max_iterations=200  # Give it more chances
                    )

                    result = iaa.fit(X)

                    convergence_info = convergence_analyzer.analyze_convergence(result)

                    if scenario['snr_db'] <= -3:
                        # Very low SNR: convergence may fail
                        if not result.converged:
                            # Check that it's failing for the right reasons
                            self.assertGreater(result.iterations, 10,
                                             "Should attempt multiple iterations before giving up")

                        # If it converges, convergence might be to wrong solution
                        if result.converged and tol <= 1e-6:
                            # Very tight tolerance might cause issues
                            self.assertLess(result.iterations, 100,
                                           "Shouldn't need excessive iterations if truly converged")

                    else:
                        # Moderate SNR: should eventually converge with relaxed tolerance
                        if tol >= 1e-3:
                            self.assertTrue(result.converged or result.iterations >= 50,
                                           f"Should make significant progress at {scenario['snr_db']} dB")

    def test_regularization_effectiveness(self):
        """Test effectiveness of regularization in low SNR conditions."""

        # Compare standard IAA vs regularized versions
        snr_test = 2  # dB - challenging but should benefit from regularization
        X = self.generate_low_snr_data(snr_test, snapshots=3)

        algorithms = {
            'Standard': IterativeAdaptiveApproach(steering_vectors=self.A),
            'Regularized_Light': RegularizedIAA(steering_vectors=self.A,
                                               regularization=1e-6),
            'Regularized_Medium': RegularizedIAA(steering_vectors=self.A,
                                                regularization=1e-4),
            'Regularized_Heavy': RegularizedIAA(steering_vectors=self.A,
                                               regularization=1e-2),
        }

        results = {}

        for name, algorithm in algorithms.items():
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    result = algorithm.fit(X)

                results[name] = {
                    'converged': result.converged,
                    'iterations': result.iterations,
                    'power_spectrum': result.power_spectrum.copy(),
                    'final_error': getattr(result, 'final_error', None)
                }

            except Exception as e:
                results[name] = {'error': str(e), 'converged': False}

        # Analyze regularization effects
        for reg_name in ['Regularized_Light', 'Regularized_Medium', 'Regularized_Heavy']:
            if reg_name in results and results[reg_name]['converged']:
                reg_result = results[reg_name]
                std_result = results.get('Standard', {})

                if std_result.get('converged', False):
                    # Compare convergence rates
                    if 'iterations' in reg_result and 'iterations' in std_result:
                        # Regularized might converge faster
                        self.assertLessEqual(reg_result['iterations'],
                                           std_result['iterations'] * 1.5,
                                           f"{reg_name} should not be much slower")

                # Check for smoother power spectrum (reduced noise amplification)
                if 'power_spectrum' in reg_result:
                    spectrum = reg_result['power_spectrum']
                    self.assertTrue(np.all(np.isfinite(spectrum)),
                                   f"{reg_name} spectrum should be finite")

                    # Should not have excessive spikes (noise amplification)
                    dynamic_range = np.max(spectrum) / (np.mean(spectrum) + 1e-12)
                    self.assertLess(dynamic_range, 1e6,
                                   f"{reg_name} has excessive dynamic range: {dynamic_range}")

    def test_heavy_tailed_noise_vulnerability(self):
        """Test IAA vulnerability to heavy-tailed noise distributions."""

        noise_types = {
            'gaussian': lambda size: np.random.randn(*size) + 1j * np.random.randn(*size),
            'laplace': lambda size: np.random.laplace(0, 1/np.sqrt(2), size) +
                                   1j * np.random.laplace(0, 1/np.sqrt(2), size),
            'student_t': lambda size: np.random.standard_t(3, size) +
                                     1j * np.random.standard_t(3, size),
        }

        snr_test = 10  # dB - should work well with Gaussian noise

        for noise_type, noise_generator in noise_types.items():
            with self.subTest(noise_type=noise_type):

                # Generate clean signal
                X_clean = self.generate_clean_signal(snapshots=20)

                # Add specific type of noise
                noise_power = 10**(-snr_test / 10)
                noise = np.sqrt(noise_power / 2) * noise_generator(X_clean.shape)
                X_noisy = X_clean + noise

                # Apply IAA
                iaa = IterativeAdaptiveApproach(
                    steering_vectors=self.A,
                    convergence_tol=1e-6,
                    max_iterations=100
                )

                try:
                    result = iaa.fit(X_noisy)

                    # Check performance
                    if noise_type == 'gaussian':
                        # Should work well
                        self.assertTrue(result.converged,
                                       "IAA should handle Gaussian noise well")

                        peaks = result.find_peaks(threshold_db=6.0)
                        self.assertGreaterEqual(len(peaks), len(self.angles),
                                               "Should detect sources with Gaussian noise")

                    else:
                        # Heavy-tailed noise: performance may degrade
                        if result.converged:
                            peaks = result.find_peaks(threshold_db=6.0)

                            # May have false peaks or missed detections
                            if len(peaks) < len(self.angles):
                                # Some sources missed - expected with heavy-tailed noise
                                pass
                            elif len(peaks) > len(self.angles) * 2:
                                # Too many false peaks
                                self.fail(f"Excessive false peaks with {noise_type} noise: {len(peaks)}")

                        else:
                            # Convergence failure acceptable with heavy-tailed noise
                            pass

                except Exception as e:
                    if noise_type != 'gaussian':
                        # Failure acceptable for heavy-tailed noise
                        pass
                    else:
                        self.fail(f"Unexpected failure with Gaussian noise: {e}")

    def test_robust_alternatives_comparison(self):
        """Test robust IAA alternatives in challenging conditions."""

        snr_test = 1  # dB - very challenging
        X = self.generate_low_snr_data(snr_test, snapshots=5)

        algorithms = {
            'Standard_IAA': IterativeAdaptiveApproach(steering_vectors=self.A),
            'Robust_IAA_L1': RobustIAA(steering_vectors=self.A, norm='L1'),
            'Robust_IAA_Huber': RobustIAA(steering_vectors=self.A, norm='Huber'),
            'Weighted_IAA': WeightedIAA(steering_vectors=self.A, adaptive_weights=True)
        }

        performance_scores = {}

        for name, algorithm in algorithms.items():
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    result = algorithm.fit(X)

                if result.converged:
                    # Compute performance score
                    peaks = result.find_peaks(threshold_db=3.0)
                    detected_angles = self.theta_grid[peaks]

                    # Localization accuracy
                    total_error = 0
                    detected_count = 0

                    for true_angle in self.angles:
                        errors = np.abs(detected_angles - true_angle)
                        if len(errors) > 0:
                            min_error = np.min(errors)
                            if min_error < 0.2:  # Reasonable threshold
                                total_error += min_error
                                detected_count += 1

                    avg_error = total_error / max(detected_count, 1)
                    detection_rate = detected_count / len(self.angles)

                    # Combined score (lower is better)
                    performance_scores[name] = avg_error / (detection_rate + 0.1)

                else:
                    performance_scores[name] = float('inf')

            except Exception:
                performance_scores[name] = float('inf')

        # Check that robust methods don't perform significantly worse
        if performance_scores.get('Standard_IAA', float('inf')) != float('inf'):
            standard_score = performance_scores['Standard_IAA']

            for robust_name in ['Robust_IAA_L1', 'Robust_IAA_Huber', 'Weighted_IAA']:
                if robust_name in performance_scores:
                    robust_score = performance_scores[robust_name]

                    if robust_score != float('inf'):
                        # Robust methods should be competitive
                        self.assertLess(robust_score, standard_score * 3,
                                       f"{robust_name} performance much worse than standard")

    def generate_low_snr_data(self, snr_db, snapshots):
        """Generate synthetic data at specified low SNR."""
        # Clean signal
        X_clean = self.generate_clean_signal(snapshots)

        # Add noise at specified SNR
        signal_power = np.mean(np.abs(X_clean)**2)
        noise_power = signal_power * 10**(-snr_db / 10)

        noise = np.sqrt(noise_power / 2) * (
            np.random.randn(self.M, snapshots) +
            1j * np.random.randn(self.M, snapshots)
        )

        return X_clean + noise

    def generate_clean_signal(self, snapshots):
        """Generate clean signal without noise."""
        # True steering vectors
        A_true = np.exp(1j * 2 * np.pi * self.d *
                       np.arange(self.M)[:, np.newaxis] *
                       np.sin(self.angles[np.newaxis, :]) / self.wavelength)

        # Source signals
        powers_linear = 10**(self.powers / 10)
        S = np.random.randn(len(self.angles), snapshots) + \
            1j * np.random.randn(len(self.angles), snapshots)
        S *= np.sqrt(powers_linear)[:, np.newaxis]

        return A_true @ S

    def create_tracking_iaa(self):
        """Create IAA instance that tracks iteration history."""
        class TrackingIAA(IterativeAdaptiveApproach):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.iteration_history = []

            def _iteration_callback(self, iteration, weights, powers, error):
                self.iteration_history.append({
                    'iteration': iteration,
                    'weights': weights.copy(),
                    'power_spectrum': powers.copy(),
                    'error': error
                })
                return False  # Continue iterating

        return TrackingIAA(steering_vectors=self.A, max_iterations=50)

    def verify_snr_performance_trends(self, results):
        """Verify expected trends in SNR performance."""
        # Extract successful results
        snr_values = []
        error_values = []
        convergence_rates = []

        for snr_db, result in results.items():
            if isinstance(result, dict) and result.get('converged', False):
                snr_values.append(snr_db)

                if hasattr(result, 'avg_localization_error'):
                    error_values.append(result.avg_localization_error)

                convergence_rates.append(1.0)  # Converged
            else:
                convergence_rates.append(0.0)  # Failed

        if len(error_values) >= 3:
            # Error should generally increase as SNR decreases
            # (correlation should be negative)
            error_snr_correlation = np.corrcoef(snr_values[-len(error_values):], error_values)[0, 1]

            self.assertLess(error_snr_correlation, 0.1,
                           f"Expected negative correlation between SNR and error, got {error_snr_correlation:.3f}")


if __name__ == '__main__':
    # Run tests with detailed output
    unittest.main(verbosity=2)