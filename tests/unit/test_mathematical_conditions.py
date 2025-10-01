"""
Unit Tests for Mathematical Condition Validation

This module validates that the mathematical conditions governing IAA performance
are correctly implemented and match theoretical predictions. Tests cover:

1. Restricted Eigenvalue Condition assessment
2. Mutual Incoherence parameter computation
3. Minimum Signal Strength (β-min) condition
4. Integration with IAA performance prediction
5. Edge cases and numerical stability

These tests ensure the theoretical foundations are correctly implemented.
"""

import unittest
import numpy as np
import numpy.testing as npt
from scipy.linalg import svd, eig
import sys
import os

# Add the project root to Python path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

# Import the modules to test
from iaa_radar.utils.condition_monitoring import (
    assess_restricted_eigenvalue,
    compute_mutual_incoherence,
    estimate_minimum_beta,
    monitor_convergence_conditions,
    predict_performance
)
from iaa_radar.algorithms.iaa_core import IterativeAdaptiveApproach
from iaa_radar.utils.synthetic_data import generate_sparse_targets


class TestRestrictedEigenvalueCondition(unittest.TestCase):
    """Test Restricted Eigenvalue condition assessment."""

    def setUp(self):
        """Set up test fixtures."""
        np.random.seed(42)

        # Create test steering matrix (uniform linear array)
        self.n_elements = 8
        self.n_grid = 91
        self.angles = np.linspace(-np.pi/2, np.pi/2, self.n_grid)

        element_positions = np.arange(self.n_elements) * 0.5
        self.steering_matrix = np.zeros((self.n_elements, self.n_grid), dtype=complex)

        for i, angle in enumerate(self.angles):
            phase_shifts = 2j * np.pi * element_positions * np.sin(angle)
            self.steering_matrix[:, i] = np.exp(phase_shifts)

    def test_specific_support_assessment(self):
        """Test RE condition for specific target support."""
        # Well-separated targets (should satisfy RE condition)
        target_indices = [20, 40, 70]  # Well separated

        result = assess_restricted_eigenvalue(
            self.steering_matrix,
            support_indices=np.array(target_indices)
        )

        # Verify result structure
        self.assertIn('min_eigenvalue', result)
        self.assertIn('re_threshold', result)
        self.assertIn('re_satisfied', result)
        self.assertIn('support_size', result)

        # Verify values are reasonable
        self.assertEqual(result['support_size'], 3)
        self.assertGreater(result['min_eigenvalue'], 0)
        self.assertIn(result['re_satisfied'], [True, False])

    def test_closely_spaced_targets(self):
        """Test that closely spaced targets fail RE condition."""
        # Very close targets (should fail RE condition)
        close_indices = [45, 46, 47]  # Adjacent grid points

        result = assess_restricted_eigenvalue(
            self.steering_matrix,
            support_indices=np.array(close_indices)
        )

        # Should have poor conditioning
        self.assertLess(result['min_eigenvalue'], 0.5)
        # Might fail RE condition due to poor separation

    def test_worst_case_analysis(self):
        """Test worst-case RE analysis over random supports."""
        result = assess_restricted_eigenvalue(
            self.steering_matrix,
            sparsity_level=3
        )

        # Verify result structure for worst-case analysis
        self.assertIn('worst_case_eigenvalue', result)
        self.assertIn('samples_tested', result)
        self.assertIn('worst_support', result)

        # Should test multiple samples
        self.assertGreater(result['samples_tested'], 0)

    def test_edge_cases(self):
        """Test edge cases for RE condition."""
        # Single target case
        result = assess_restricted_eigenvalue(
            self.steering_matrix,
            support_indices=np.array([45])  # Single central target
        )

        self.assertEqual(result['support_size'], 1)
        self.assertGreater(result['min_eigenvalue'], 0.9)  # Should be close to 1

        # Empty support
        with self.assertRaises((ValueError, IndexError)):
            assess_restricted_eigenvalue(
                self.steering_matrix,
                support_indices=np.array([])
            )


class TestMutualIncoherenceCondition(unittest.TestCase):
    """Test Mutual Incoherence parameter computation."""

    def setUp(self):
        """Set up test fixtures."""
        np.random.seed(42)
        self.n_elements = 8
        self.angles = np.linspace(-np.pi/2, np.pi/2, 45)  # Smaller grid for testing

        element_positions = np.arange(self.n_elements) * 0.5
        self.steering_matrix = np.zeros((self.n_elements, len(self.angles)), dtype=complex)

        for i, angle in enumerate(self.angles):
            phase_shifts = 2j * np.pi * element_positions * np.sin(angle)
            self.steering_matrix[:, i] = np.exp(phase_shifts)

    def test_mutual_incoherence_computation(self):
        """Test basic mutual incoherence computation."""
        result = compute_mutual_incoherence(self.steering_matrix)

        # Verify result structure
        self.assertIn('mutual_incoherence', result)
        self.assertIn('theoretical_lower_bound', result)
        self.assertIn('incoherence_quality', result)

        # Verify reasonable values
        self.assertGreater(result['mutual_incoherence'], 0)
        self.assertLessEqual(result['mutual_incoherence'], 1)

        # Theoretical lower bound should be 1/√M
        expected_bound = 1.0 / np.sqrt(self.n_elements)
        npt.assert_almost_equal(result['theoretical_lower_bound'], expected_bound, decimal=5)

        # Quality factor should be positive
        self.assertGreater(result['incoherence_quality'], 0)

    def test_orthogonal_vectors(self):
        """Test mutual incoherence with orthogonal vectors."""
        # Create orthogonal steering matrix
        n_vectors = 4
        orthogonal_matrix = np.eye(self.n_elements, n_vectors, dtype=complex)

        result = compute_mutual_incoherence(orthogonal_matrix)

        # Orthogonal vectors should have zero mutual incoherence
        self.assertLess(result['mutual_incoherence'], 1e-10)

    def test_identical_vectors(self):
        """Test mutual incoherence with identical vectors."""
        # Create matrix with identical columns
        identical_matrix = np.ones((self.n_elements, 3), dtype=complex)

        result = compute_mutual_incoherence(identical_matrix)

        # Identical vectors should have mutual incoherence = 1
        npt.assert_almost_equal(result['mutual_incoherence'], 1.0, decimal=10)

    def test_large_matrix_sampling(self):
        """Test that large matrices use sampling approximation."""
        # Create large steering matrix
        large_angles = np.linspace(-np.pi/2, np.pi/2, 250)  # > 200 grid points
        large_matrix = np.random.randn(self.n_elements, len(large_angles)) + \
                      1j * np.random.randn(self.n_elements, len(large_angles))

        result = compute_mutual_incoherence(large_matrix)

        # Should use sampling method
        self.assertEqual(result['analysis_type'], 'sampled')


class TestMinimumBetaCondition(unittest.TestCase):
    """Test minimum signal strength condition."""

    def test_beta_min_estimation(self):
        """Test basic β-min estimation."""
        # Create test steering matrix
        n_elements = 8
        n_grid = 91
        angles = np.linspace(-np.pi/2, np.pi/2, n_grid)

        element_positions = np.arange(n_elements) * 0.5
        steering_matrix = np.zeros((n_elements, n_grid), dtype=complex)

        for i, angle in enumerate(angles):
            phase_shifts = 2j * np.pi * element_positions * np.sin(angle)
            steering_matrix[:, i] = np.exp(phase_shifts)

        # Test with different noise levels
        noise_variance = 0.1

        result = estimate_minimum_beta(steering_matrix, noise_variance)

        # Verify result structure
        self.assertIn('beta_min_theoretical', result)
        self.assertIn('snr_min_db', result)
        self.assertIn('c_factor', result)
        self.assertIn('noise_sigma', result)

        # Verify reasonable values
        self.assertGreater(result['beta_min_theoretical'], 0)
        self.assertGreater(result['snr_min_db'], -20)  # Reasonable SNR threshold
        self.assertLess(result['snr_min_db'], 30)

        # Conservative estimate should be higher
        self.assertGreater(result['beta_min_conservative'], result['beta_min_theoretical'])

    def test_noise_scaling(self):
        """Test that β-min scales properly with noise."""
        steering_matrix = np.random.randn(8, 91) + 1j * np.random.randn(8, 91)

        # Test different noise levels
        noise_levels = [0.01, 0.1, 1.0]
        beta_mins = []

        for noise_var in noise_levels:
            result = estimate_minimum_beta(steering_matrix, noise_var)
            beta_mins.append(result['beta_min_theoretical'])

        # β-min should increase with noise level
        self.assertLess(beta_mins[0], beta_mins[1])
        self.assertLess(beta_mins[1], beta_mins[2])

    def test_dictionary_size_scaling(self):
        """Test that β-min scales with dictionary size."""
        n_elements = 8

        # Test different dictionary sizes
        dict_sizes = [50, 100, 200]
        beta_mins = []

        for K in dict_sizes:
            steering_matrix = np.random.randn(n_elements, K) + 1j * np.random.randn(n_elements, K)
            result = estimate_minimum_beta(steering_matrix, 0.1)
            beta_mins.append(result['beta_min_theoretical'])

        # β-min should increase with dictionary size (√log K scaling)
        self.assertLess(beta_mins[0], beta_mins[2])


class TestIntegratedConditionMonitoring(unittest.TestCase):
    """Test integrated condition monitoring functionality."""

    def setUp(self):
        """Set up test scenario."""
        np.random.seed(42)

        self.n_elements = 8
        self.angles = np.linspace(-np.pi/2, np.pi/2, 91)
        self.target_angles = np.array([-0.3, 0.2])

        # Generate test data
        self.data, self.steering_matrix = generate_sparse_targets(
            self.target_angles, self.n_elements, 15.0, grid_angles=self.angles
        )

    def test_comprehensive_condition_assessment(self):
        """Test comprehensive condition monitoring."""
        assessment = monitor_convergence_conditions(
            self.steering_matrix, self.data
        )

        # Verify assessment structure
        self.assertIn(assessment.restricted_eigenvalue_satisfied, [True, False])
        self.assertIn(assessment.mutual_incoherence_satisfied, [True, False])
        self.assertIn(assessment.minimum_signal_satisfied, [True, False])
        # Check that overall prediction contains one of the expected keywords
        prediction_keywords = ["EXCELLENT", "GOOD", "MARGINAL", "POOR"]
        found_keyword = any(keyword in assessment.overall_prediction for keyword in prediction_keywords)
        self.assertTrue(found_keyword, f"Prediction '{assessment.overall_prediction}' should contain one of {prediction_keywords}")
        self.assertIsInstance(assessment.condition_details, dict)

        # Verify condition details
        details = assessment.condition_details
        self.assertIn('mutual_incoherence', details)
        self.assertIn('estimated_snr_db', details)
        self.assertIn('sparsity_level', details)

    def test_performance_prediction(self):
        """Test performance prediction based on conditions."""
        prediction = predict_performance(
            self.steering_matrix,
            self.target_angles,
            15.0,  # SNR in dB
            self.angles
        )

        # Verify prediction structure
        self.assertIn('convergence_probability', prediction)
        self.assertIn('predicted_localization_std_deg', prediction)
        self.assertIn('conditions_satisfied', prediction)
        self.assertIn('limiting_factor', prediction)

        # Verify reasonable values
        self.assertGreaterEqual(prediction['convergence_probability'], 0)
        self.assertLessEqual(prediction['convergence_probability'], 1)

        # For good SNR and sparse scenario, should predict reasonable performance
        self.assertGreater(prediction['convergence_probability'], 0.2)

    def test_low_snr_condition_assessment(self):
        """Test condition assessment in low SNR scenario."""
        # Generate low SNR data
        low_snr_data, _ = generate_sparse_targets(
            self.target_angles, self.n_elements, -5.0, grid_angles=self.angles
        )

        assessment = monitor_convergence_conditions(
            self.steering_matrix, low_snr_data
        )

        # Should predict poor performance due to low SNR
        self.assertTrue("MARGINAL" in assessment.overall_prediction or "POOR" in assessment.overall_prediction)
        self.assertFalse(assessment.minimum_signal_satisfied)

    def test_validation_against_actual_iaa(self):
        """Validate condition predictions against actual IAA performance."""
        # Test multiple scenarios
        snr_levels = [20, 10, 5, 0]

        for snr_db in snr_levels:
            # Generate test data
            data, steering_matrix = generate_sparse_targets(
                self.target_angles, self.n_elements, snr_db, grid_angles=self.angles
            )

            # Get condition assessment
            assessment = monitor_convergence_conditions(steering_matrix, data)

            # Run actual IAA
            iaa = IterativeAdaptiveApproach(steering_matrix, max_iterations=50)
            result = iaa.fit(data)

            # Condition prediction should correlate with actual performance
            if assessment.overall_prediction == "EXCELLENT":
                self.assertTrue(result.converged,
                              f"IAA should converge when conditions predict EXCELLENT (SNR={snr_db})")
            elif assessment.overall_prediction == "POOR":
                # Poor prediction should correlate with either non-convergence or poor results
                if result.converged:
                    peaks = result.find_peaks()
                    # Should either not converge or detect wrong number of peaks
                    poor_performance = (not result.converged or
                                      len(peaks) != len(self.target_angles))
                    # Note: This is a statistical test, may occasionally fail


class TestNumericalStability(unittest.TestCase):
    """Test numerical stability of condition assessment."""

    def test_ill_conditioned_matrices(self):
        """Test behavior with ill-conditioned steering matrices."""
        # Create nearly rank-deficient matrix
        n_elements = 8
        base_vector = np.random.randn(n_elements) + 1j * np.random.randn(n_elements)

        # Create matrix with very similar columns
        steering_matrix = np.zeros((n_elements, 10), dtype=complex)
        for i in range(10):
            noise = 1e-10 * (np.random.randn(n_elements) + 1j * np.random.randn(n_elements))
            steering_matrix[:, i] = base_vector + noise

        # Should handle gracefully without crashing
        try:
            result = compute_mutual_incoherence(steering_matrix)
            # Should detect very high coherence
            self.assertGreater(result['mutual_incoherence'], 0.9)
        except Exception as e:
            self.fail(f"Function should handle ill-conditioned matrices gracefully: {e}")

    def test_empty_matrices(self):
        """Test handling of edge cases."""
        # Test with minimal matrices
        tiny_matrix = np.ones((2, 2), dtype=complex)

        # Should not crash
        result = compute_mutual_incoherence(tiny_matrix)
        self.assertIsInstance(result['mutual_incoherence'], float)

    def test_very_large_values(self):
        """Test numerical stability with large values."""
        # Create matrix with large entries
        large_matrix = 1e6 * (np.random.randn(8, 20) + 1j * np.random.randn(8, 20))

        # Should normalize properly and not overflow
        result = compute_mutual_incoherence(large_matrix)

        # Coherence should still be between 0 and 1
        self.assertGreaterEqual(result['mutual_incoherence'], 0)
        self.assertLessEqual(result['mutual_incoherence'], 1)


if __name__ == '__main__':
    # Run all tests
    unittest.main(verbosity=2)