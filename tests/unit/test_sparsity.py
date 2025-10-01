"""
Comprehensive unit tests for IAA sparsity advantages and sparse radar imaging.

Tests cover:
- Single snapshot sparse source localization
- High-resolution performance with minimal data
- Comparison with traditional methods (FFT, MUSIC, ESPRIT)
- Sparse target detection in range-Doppler space
- Resolution improvement metrics
- Computational efficiency with sparsity exploitation

Based on IAA sparsity theory and sparse signal processing principles.
"""

import unittest
import numpy as np
import numpy.testing as npt
from scipy.linalg import svd, pinv
from scipy.signal import find_peaks

# Import our sparsity-aware implementations (will be implemented after tests)
try:
    from iaa_radar.algorithms.iaa_sparse import (
        SparseIAA,
        SparsityMetrics,
        MethodComparison,
        ResolutionAnalyzer
    )
    from iaa_radar.algorithms.traditional_methods import (
        FFTSpectralEstimator,
        MUSICEstimator,
        ESPRITEstimator
    )
except ImportError:
    # Mock classes for test development
    class SparseIAA:
        pass
    class SparsityMetrics:
        pass
    class MethodComparison:
        pass
    class ResolutionAnalyzer:
        pass
    class FFTSpectralEstimator:
        pass
    class MUSICEstimator:
        pass
    class ESPRITEstimator:
        pass


class TestSparseScenarios(unittest.TestCase):
    """Test cases for sparse target scenarios where IAA excels."""

    def setUp(self):
        """Set up sparse signal scenarios."""
        np.random.seed(42)

        # Array geometry
        self.M = 16  # Array elements
        self.wavelength = 1.0
        self.d = self.wavelength / 2

        # Sparse scenario parameters
        self.N_grid = 181  # Dense angular grid
        self.theta_grid = np.linspace(-np.pi/2, np.pi/2, self.N_grid)

        # Generate steering matrix
        self.A_full = np.exp(1j * 2 * np.pi * self.d *
                           np.arange(self.M)[:, np.newaxis] *
                           np.sin(self.theta_grid[np.newaxis, :]) / self.wavelength)

        # Define sparse scenarios
        self.sparse_scenarios = {
            'very_sparse': {
                'angles': np.array([-0.2, 0.3]),
                'powers': np.array([15.0, 12.0]),
                'description': '2 sources in 181-point grid'
            },
            'moderately_sparse': {
                'angles': np.array([-0.4, -0.1, 0.2, 0.5]),
                'powers': np.array([10.0, 8.0, 12.0, 9.0]),
                'description': '4 sources in 181-point grid'
            },
            'single_dominant': {
                'angles': np.array([0.1]),
                'powers': np.array([20.0]),
                'description': '1 strong source'
            }
        }

        # SNR levels for testing
        self.snr_levels = [30, 20, 10, 5]  # dB

    def test_single_snapshot_sparse_localization(self):
        """Test IAA's single snapshot capability with sparse sources."""

        for scenario_name, scenario in self.sparse_scenarios.items():
            with self.subTest(scenario=scenario_name):

                # Generate single snapshot data
                X_single = self.generate_sparse_data(
                    scenario['angles'],
                    scenario['powers'],
                    snapshots=1,
                    snr_db=20
                )

                # Apply sparse IAA
                sparse_iaa = SparseIAA(
                    steering_vectors=self.A_full,
                    sparsity_aware=True
                )

                result = sparse_iaa.fit(X_single)

                # Should converge with single snapshot
                self.assertTrue(result.converged,
                               f"Sparse IAA failed to converge for {scenario['description']}")

                # Detect sources
                detected_peaks = result.find_peaks(threshold_db=6.0)
                detected_angles = self.theta_grid[detected_peaks]

                # Should detect all sources
                self.assertGreaterEqual(len(detected_peaks), len(scenario['angles']),
                                       f"Failed to detect all sources in {scenario['description']}")

                # Check localization accuracy
                for true_angle in scenario['angles']:
                    min_error = np.min(np.abs(detected_angles - true_angle))
                    self.assertLess(min_error, 0.05,  # 0.05 radian tolerance
                                   f"Localization error too large for angle {true_angle:.2f}")

    def test_resolution_improvement_over_fft(self):
        """Test IAA resolution improvement compared to FFT methods."""

        # Create challenging scenario: two closely spaced sources
        close_angles = np.array([-0.05, 0.05])  # 0.1 radian separation
        powers = np.array([10.0, 8.0])

        X = self.generate_sparse_data(close_angles, powers, snapshots=10, snr_db=15)

        # Apply different methods
        methods = {
            'FFT': FFTSpectralEstimator(theta_grid=self.theta_grid),
            'IAA_Standard': SparseIAA(steering_vectors=self.A_full, sparsity_aware=False),
            'IAA_Sparse': SparseIAA(steering_vectors=self.A_full, sparsity_aware=True)
        }

        results = {}
        for method_name, estimator in methods.items():
            results[method_name] = estimator.fit(X)

        # Compare resolution capabilities
        resolution_analyzer = ResolutionAnalyzer()

        for method_name, result in results.items():
            # Find peaks
            peaks = result.find_peaks(threshold_db=3.0)
            detected_angles = self.theta_grid[peaks]

            # Check if both sources are resolved
            resolved_sources = 0
            for true_angle in close_angles:
                if np.min(np.abs(detected_angles - true_angle)) < 0.02:
                    resolved_sources += 1

            # IAA should resolve both sources better than FFT
            if method_name == 'FFT':
                fft_resolved = resolved_sources
            elif method_name.startswith('IAA'):
                self.assertGreaterEqual(resolved_sources, fft_resolved,
                                       f"{method_name} should resolve at least as many sources as FFT")

        # IAA should have better resolution metrics
        iaa_resolution = resolution_analyzer.compute_resolution_metrics(
            results['IAA_Sparse'].power_spectrum, self.theta_grid
        )
        fft_resolution = resolution_analyzer.compute_resolution_metrics(
            results['FFT'].power_spectrum, self.theta_grid
        )

        self.assertLess(iaa_resolution.beamwidth, fft_resolution.beamwidth,
                       "IAA should have narrower beamwidth than FFT")

    def test_performance_vs_traditional_methods(self):
        """Compare IAA against MUSIC and ESPRIT in sparse scenarios."""

        scenario = self.sparse_scenarios['moderately_sparse']

        # Test with different numbers of snapshots
        snapshot_counts = [1, 5, 10, 20]

        for N_snapshots in snapshot_counts:
            with self.subTest(snapshots=N_snapshots):

                X = self.generate_sparse_data(
                    scenario['angles'],
                    scenario['powers'],
                    snapshots=N_snapshots,
                    snr_db=15
                )

                # Apply different methods
                methods = {
                    'IAA': SparseIAA(steering_vectors=self.A_full),
                    'MUSIC': MUSICEstimator(
                        steering_vectors=self.A_full,
                        num_sources=len(scenario['angles'])
                    ),
                    'ESPRIT': ESPRITEstimator(num_sources=len(scenario['angles']))
                }

                performance_metrics = {}

                for method_name, estimator in methods.items():
                    try:
                        result = estimator.fit(X)

                        # Calculate performance metrics
                        peaks = result.find_peaks(threshold_db=3.0)
                        detected_angles = self.theta_grid[peaks] if hasattr(result, 'power_spectrum') else result.angles

                        # Localization accuracy
                        total_error = 0
                        for true_angle in scenario['angles']:
                            min_error = np.min(np.abs(detected_angles - true_angle))
                            total_error += min_error

                        avg_error = total_error / len(scenario['angles'])

                        performance_metrics[method_name] = {
                            'avg_error': avg_error,
                            'num_detected': len(detected_angles),
                            'converged': result.converged if hasattr(result, 'converged') else True
                        }

                    except Exception as e:
                        performance_metrics[method_name] = {
                            'avg_error': float('inf'),
                            'num_detected': 0,
                            'converged': False,
                            'error': str(e)
                        }

                # IAA should work well especially with few snapshots
                if N_snapshots <= 5:
                    self.assertTrue(performance_metrics['IAA']['converged'],
                                   f"IAA should work with {N_snapshots} snapshots")

                    # IAA should have reasonable performance
                    self.assertLess(performance_metrics['IAA']['avg_error'], 0.1,
                                   f"IAA localization error too high with {N_snapshots} snapshots")

                # Compare with other methods when they work
                for method in ['MUSIC', 'ESPRIT']:
                    if performance_metrics[method]['converged']:
                        # IAA should be competitive or better
                        iaa_error = performance_metrics['IAA']['avg_error']
                        method_error = performance_metrics[method]['avg_error']

                        if N_snapshots == 1:
                            # IAA should be much better with single snapshot
                            self.assertLess(iaa_error, method_error * 2,
                                           f"IAA should outperform {method} with single snapshot")

    def test_sparse_range_doppler_imaging(self):
        """Test sparse target detection in range-Doppler space."""

        # Create sparse range-Doppler scenario
        N_range = 128
        N_doppler = 64

        # Sparse targets
        sparse_targets = [
            {'range_bin': 30, 'doppler_bin': 15, 'amplitude': 1.0},
            {'range_bin': 60, 'doppler_bin': 35, 'amplitude': 0.8},
            {'range_bin': 90, 'doppler_bin': 45, 'amplitude': 1.2}
        ]

        # Generate sparse range-Doppler data
        rd_data = np.zeros((N_range, N_doppler), dtype=complex)

        for target in sparse_targets:
            r_bin = target['range_bin']
            d_bin = target['doppler_bin']
            amp = target['amplitude']

            # Add target with random phase
            phase = np.random.uniform(0, 2*np.pi)
            rd_data[r_bin, d_bin] = amp * np.exp(1j * phase)

        # Add noise
        noise_power = 0.01
        noise = np.sqrt(noise_power/2) * (
            np.random.randn(N_range, N_doppler) +
            1j * np.random.randn(N_range, N_doppler)
        )
        noisy_rd_data = rd_data + noise

        # Apply 2D sparse processing
        sparse_processor = SparseIAA(
            dimensions=2,
            sparsity_prior='laplace',  # Encourage sparsity
            regularization=1e-6
        )

        result = sparse_processor.fit_2d(noisy_rd_data)

        # Detect targets in processed image
        detected_targets = result.find_peaks_2d(threshold_db=6.0)

        # Should detect all sparse targets
        self.assertGreaterEqual(len(detected_targets), len(sparse_targets),
                               "Failed to detect all sparse targets in range-Doppler space")

        # Check detection accuracy
        for target in sparse_targets:
            true_pos = (target['range_bin'], target['doppler_bin'])

            # Find closest detection
            min_dist = min([
                np.sqrt((det[0] - true_pos[0])**2 + (det[1] - true_pos[1])**2)
                for det in detected_targets
            ])

            self.assertLess(min_dist, 2.0,  # 2-bin tolerance
                           f"Target at {true_pos} not detected within tolerance")

    def test_sparsity_metrics_and_validation(self):
        """Test sparsity metrics and validation methods."""

        # Generate data with different sparsity levels
        sparsity_levels = [
            {'name': 'very_sparse', 'num_sources': 2, 'grid_size': 181},
            {'name': 'sparse', 'num_sources': 5, 'grid_size': 181},
            {'name': 'moderately_dense', 'num_sources': 10, 'grid_size': 181},
            {'name': 'dense', 'num_sources': 20, 'grid_size': 181}
        ]

        sparsity_analyzer = SparsityMetrics()

        for level in sparsity_levels:
            # Generate random angles and powers
            angles = np.random.uniform(-np.pi/3, np.pi/3, level['num_sources'])
            powers = np.random.uniform(8, 15, level['num_sources'])

            X = self.generate_sparse_data(angles, powers, snapshots=10, snr_db=15)

            # Apply sparse IAA
            sparse_iaa = SparseIAA(steering_vectors=self.A_full, sparsity_aware=True)
            result = sparse_iaa.fit(X)

            # Compute sparsity metrics
            metrics = sparsity_analyzer.compute_metrics(result.power_spectrum)

            # Validate sparsity characteristics
            expected_sparsity = 1 - (level['num_sources'] / level['grid_size'])

            self.assertAlmostEqual(metrics.gini_coefficient, expected_sparsity,
                                  delta=0.2,  # Allow some tolerance
                                  msg=f"Sparsity metric incorrect for {level['name']}")

            # Check L0 norm (number of significant peaks)
            detected_peaks = result.find_peaks(threshold_db=6.0)
            l0_norm = len(detected_peaks)

            self.assertLessEqual(l0_norm, level['num_sources'] + 2,  # Some tolerance for false positives
                                f"Too many peaks detected for {level['name']}: {l0_norm}")

            # L1/L2 ratio should indicate sparsity
            l1_norm = np.sum(np.abs(result.power_spectrum))
            l2_norm = np.sqrt(np.sum(result.power_spectrum**2))
            l1_l2_ratio = l1_norm / l2_norm

            if level['name'] == 'very_sparse':
                very_sparse_ratio = l1_l2_ratio
            elif level['name'] == 'dense':
                dense_ratio = l1_l2_ratio

                # Sparse signals should have lower L1/L2 ratios
                self.assertLess(very_sparse_ratio, dense_ratio * 1.2,
                               "Sparse signals should have different L1/L2 characteristics")

    def test_computational_efficiency_with_sparsity(self):
        """Test computational efficiency improvements with sparsity exploitation."""

        import time

        # Large grid size scenario
        N_grid_large = 512
        theta_large = np.linspace(-np.pi/2, np.pi/2, N_grid_large)
        A_large = np.exp(1j * 2 * np.pi * self.d *
                        np.arange(self.M)[:, np.newaxis] *
                        np.sin(theta_large[np.newaxis, :]) / self.wavelength)

        # Sparse scenario with few sources
        sparse_angles = np.array([-0.3, 0.1, 0.4])
        sparse_powers = np.array([12.0, 10.0, 11.0])

        X = self.generate_sparse_data(sparse_angles, sparse_powers,
                                     snapshots=5, snr_db=15)

        # Standard IAA
        standard_iaa = SparseIAA(steering_vectors=A_large, sparsity_aware=False)
        start_time = time.time()
        result_standard = standard_iaa.fit(X)
        time_standard = time.time() - start_time

        # Sparsity-aware IAA
        sparse_iaa = SparseIAA(steering_vectors=A_large, sparsity_aware=True)
        start_time = time.time()
        result_sparse = sparse_iaa.fit(X)
        time_sparse = time.time() - start_time

        # Sparsity-aware version should be faster or comparable
        self.assertLessEqual(time_sparse, time_standard * 1.5,
                           f"Sparse IAA took too long: {time_sparse:.3f}s vs {time_standard:.3f}s")

        # Should achieve similar accuracy
        peaks_standard = result_standard.find_peaks(threshold_db=6.0)
        peaks_sparse = result_sparse.find_peaks(threshold_db=6.0)

        self.assertGreaterEqual(len(peaks_sparse), len(sparse_angles) - 1,
                               "Sparse IAA should detect most sources")

        # Performance should be similar to standard IAA
        angles_standard = theta_large[peaks_standard]
        angles_sparse = theta_large[peaks_sparse]

        for true_angle in sparse_angles:
            error_standard = np.min(np.abs(angles_standard - true_angle))
            error_sparse = np.min(np.abs(angles_sparse - true_angle))

            self.assertLess(error_sparse, error_standard * 2,
                           "Sparse IAA accuracy should be comparable to standard IAA")

    def generate_sparse_data(self, angles, powers, snapshots, snr_db):
        """Generate synthetic sparse array data."""

        # Create steering vectors for true angles
        A_true = np.exp(1j * 2 * np.pi * self.d *
                       np.arange(self.M)[:, np.newaxis] *
                       np.sin(angles[np.newaxis, :]) / self.wavelength)

        # Source signals
        powers_linear = 10**(np.array(powers) / 10)
        S = np.random.randn(len(angles), snapshots) + 1j * np.random.randn(len(angles), snapshots)
        S *= np.sqrt(powers_linear)[:, np.newaxis]

        # Received signal
        X_clean = A_true @ S

        # Add noise
        noise_power = 10**(-snr_db / 10)
        noise = np.sqrt(noise_power / 2) * (
            np.random.randn(self.M, snapshots) +
            1j * np.random.randn(self.M, snapshots)
        )

        return X_clean + noise


class TestResolutionAnalysis(unittest.TestCase):
    """Test cases for resolution analysis and performance metrics."""

    def setUp(self):
        """Set up resolution analysis test scenarios."""
        self.resolution_analyzer = ResolutionAnalyzer()
        self.theta_grid = np.linspace(-np.pi/2, np.pi/2, 181)

    def test_beamwidth_measurement(self):
        """Test accurate beamwidth measurement from power spectra."""

        # Create synthetic power spectrum with known beamwidth
        center_idx = len(self.theta_grid) // 2
        sigma = 0.05  # Angular spread

        # Gaussian beam pattern
        gaussian_beam = np.exp(-0.5 * ((self.theta_grid - self.theta_grid[center_idx]) / sigma)**2)

        # Measure beamwidth
        beamwidth = self.resolution_analyzer.measure_beamwidth(
            gaussian_beam, self.theta_grid, method='3dB'
        )

        # Theoretical 3dB beamwidth for Gaussian
        theoretical_beamwidth = 2 * sigma * np.sqrt(2 * np.log(2))

        self.assertAlmostEqual(beamwidth, theoretical_beamwidth,
                              delta=theoretical_beamwidth * 0.1,
                              msg="Beamwidth measurement inaccurate")

    def test_peak_sidelobe_ratio(self):
        """Test peak sidelobe level measurement."""

        # Create spectrum with main peak and sidelobes
        spectrum = np.zeros(len(self.theta_grid))

        # Main peak
        spectrum[90] = 1.0  # Center

        # Sidelobes at -20 dB
        sidelobe_level = 0.01  # -20 dB
        spectrum[70] = sidelobe_level
        spectrum[110] = sidelobe_level

        # Measure PSR
        psr_db = self.resolution_analyzer.compute_peak_sidelobe_ratio(
            spectrum, self.theta_grid
        )

        expected_psr = 20.0  # dB
        self.assertAlmostEqual(psr_db, expected_psr, delta=1.0,
                              msg="Peak sidelobe ratio measurement incorrect")

    def test_resolution_comparison_metrics(self):
        """Test comparative resolution metrics between methods."""

        # Simulate two different spectral estimates
        # Method A: Narrow mainlobe, high sidelobes
        spectrum_a = np.zeros(len(self.theta_grid))
        spectrum_a[90] = 1.0
        spectrum_a[88:93] = np.array([0.05, 0.3, 1.0, 0.3, 0.05])  # Narrow peak
        spectrum_a[70:75] = 0.1  # High sidelobes

        # Method B: Wider mainlobe, low sidelobes
        spectrum_b = np.zeros(len(self.theta_grid))
        spectrum_b[85:96] = np.array([0.1, 0.3, 0.5, 0.7, 0.9, 1.0, 0.9, 0.7, 0.5, 0.3, 0.1])
        spectrum_b[70:75] = 0.01  # Low sidelobes

        # Compare resolution metrics
        metrics_a = self.resolution_analyzer.compute_resolution_metrics(spectrum_a, self.theta_grid)
        metrics_b = self.resolution_analyzer.compute_resolution_metrics(spectrum_b, self.theta_grid)

        # Method A should have narrower beamwidth
        self.assertLess(metrics_a.beamwidth, metrics_b.beamwidth,
                       "Method A should have narrower beamwidth")

        # Method B should have better sidelobe performance
        self.assertLess(metrics_b.peak_sidelobe_level, metrics_a.peak_sidelobe_level,
                       "Method B should have better sidelobe performance")

        # Overall resolution figure of merit
        self.assertIsInstance(metrics_a.resolution_figure_of_merit, float)
        self.assertIsInstance(metrics_b.resolution_figure_of_merit, float)


if __name__ == '__main__':
    # Run tests with detailed output
    unittest.main(verbosity=2)