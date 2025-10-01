"""
Sparse-Aware Iterative Adaptive Approach (IAA) Implementations

This module provides sparse-aware variants of IAA that exploit the sparsity
characteristics of radar signals. These implementations are optimized for
scenarios with few sources relative to the grid size.

Classes:
    SparseIAA: Main sparse-aware IAA implementation
    SparsityMetrics: Sparsity measurement and analysis tools
    MethodComparison: Comparison with traditional methods
    ResolutionAnalyzer: Resolution analysis tools

References:
    [1] Yang, Z., et al. "Sparse iterative adaptive approach with application to
        source localization." IEEE ICASSP, 2013.
    [2] Stoica, P., et al. "Sparsity constrained deconvolution approaches for
        acoustic source mapping." Journal of Sound and Vibration, 2008.
"""

import numpy as np
import warnings
from typing import Optional, Union, Tuple, Dict, Any, List
from dataclasses import dataclass
from scipy.linalg import svd, norm
from scipy.signal import find_peaks
import logging

from .iaa_core import IterativeAdaptiveApproach, IAAResult, WeightedLeastSquaresSolver

logger = logging.getLogger(__name__)


@dataclass
class SparsityMetrics:
    """
    Container for sparsity analysis metrics.

    Attributes:
        gini_coefficient : float
            Gini coefficient measuring sparsity (0=uniform, 1=maximally sparse)
        l0_norm : int
            Number of non-zero (significant) elements
        l1_l2_ratio : float
            Ratio of L1 to L2 norms (lower for sparser signals)
        entropy : float
            Spectral entropy measure
        support_size : int
            Effective support size of the signal
    """
    gini_coefficient: float
    l0_norm: int
    l1_l2_ratio: float
    entropy: float
    support_size: int


class SparseIAA(IterativeAdaptiveApproach):
    """
    Sparse-aware Iterative Adaptive Approach implementation.

    This class extends the standard IAA with sparsity-aware optimizations
    and regularization techniques. It's particularly effective for scenarios
    with few sources relative to the grid size.

    Parameters
    ----------
    steering_vectors : ndarray, shape (M, K)
        Steering vectors matrix
    sparsity_aware : bool, default=True
        Whether to use sparsity-aware optimizations
    sparsity_prior : str, default='laplace'
        Sparsity prior: 'laplace', 'student_t', or 'none'
    sparsity_weight : float, default=1e-3
        Weight for sparsity regularization
    adaptive_grid : bool, default=False
        Whether to use adaptive grid refinement
    **kwargs
        Additional arguments passed to parent class

    Examples
    --------
    >>> # Sparse scenario with 2 sources in 181-point grid
    >>> M, K = 16, 181
    >>> angles = np.linspace(-np.pi/2, np.pi/2, K)
    >>> A = generate_steering_vectors(M, angles)
    >>>
    >>> sparse_iaa = SparseIAA(A, sparsity_aware=True)
    >>> result = sparse_iaa.fit(observations)
    >>>
    >>> # Should achieve better resolution than standard IAA
    >>> peaks = result.find_peaks(threshold_db=6.0)
    """

    def __init__(
        self,
        steering_vectors: np.ndarray,
        sparsity_aware: bool = True,
        sparsity_prior: str = 'laplace',
        sparsity_weight: float = 1e-3,
        adaptive_grid: bool = False,
        dimensions: int = 1,
        **kwargs
    ):
        super().__init__(steering_vectors, **kwargs)

        self.sparsity_aware = sparsity_aware
        self.sparsity_prior = sparsity_prior
        self.sparsity_weight = sparsity_weight
        self.adaptive_grid = adaptive_grid
        self.dimensions = dimensions

        # Validate sparsity prior
        valid_priors = ['laplace', 'student_t', 'none']
        if sparsity_prior not in valid_priors:
            raise ValueError(f"sparsity_prior must be one of {valid_priors}")

        logger.info(f"Sparse IAA initialized with {sparsity_prior} prior, weight={sparsity_weight}")

    def fit(self, observations: np.ndarray) -> IAAResult:
        """
        Apply sparse IAA algorithm.

        Parameters
        ----------
        observations : ndarray, shape (M, N)
            Array observations

        Returns
        -------
        result : IAAResult
            Sparse IAA results with enhanced resolution
        """
        if not self.sparsity_aware:
            # Fall back to standard IAA
            return super().fit(observations)

        # Apply sparsity-aware processing
        return self._fit_sparse(observations)

    def fit_2d(self, data_2d: np.ndarray) -> IAAResult:
        """
        Apply 2D sparse IAA for range-Doppler processing.

        Parameters
        ----------
        data_2d : ndarray, shape (Nr, Nd)
            2D range-Doppler data

        Returns
        -------
        result : IAAResult
            2D sparse IAA results
        """
        if data_2d.ndim != 2:
            raise ValueError("Input must be 2D array")

        # Vectorize for processing
        observations = data_2d.flatten()[:, np.newaxis]

        # Apply sparse IAA
        result = self.fit(observations)

        # Reshape power spectrum back to 2D
        if result.converged:
            result.power_spectrum = result.power_spectrum.reshape(data_2d.shape)

        return result

    def _fit_sparse(self, observations: np.ndarray) -> IAAResult:
        """Internal sparse-aware fitting implementation."""
        import time
        start_time = time.time()

        # Validate input
        X = self._validate_input(observations)
        N = X.shape[1]

        # Initialize with sparsity-aware method
        P = self._initialize_sparse_power_spectrum(X)

        # Track sparsity evolution
        sparsity_history = []
        iteration_history = [] if self.track_iterations else None
        condition_numbers = []

        converged = False
        final_error = float('inf')

        try:
            for iteration in range(self.max_iterations):
                # Standard IAA update
                R = self._compute_covariance_matrix(P)

                # Track conditioning
                cond_num = np.linalg.cond(R)
                condition_numbers.append(cond_num)

                # Update power estimates with sparsity regularization
                P_new = self._update_sparse_power_estimates(X, R, P)

                # Apply sparsity constraints
                P_new = self._apply_sparsity_constraints(P_new)

                # Compute error
                error = self._compute_error(P, P_new)
                final_error = error

                # Track sparsity metrics
                sparsity_metrics = self._compute_sparsity_metrics(P_new)
                sparsity_history.append(sparsity_metrics)

                # Track iteration
                if self.track_iterations:
                    iteration_history.append({
                        'iteration': iteration,
                        'power_estimates': P_new.copy(),
                        'error': error,
                        'sparsity_metrics': sparsity_metrics,
                        'condition_number': cond_num
                    })

                # Check convergence
                if error < self.convergence_tol:
                    converged = True
                    logger.info(f"Sparse IAA converged after {iteration + 1} iterations")
                    break

                P = P_new

                # Early stopping for divergence
                if error > 1e6 or not np.all(np.isfinite(P)):
                    logger.error(f"Sparse IAA diverged at iteration {iteration}")
                    break

        except Exception as e:
            logger.error(f"Sparse IAA failed: {e}")
            return IAAResult(
                power_spectrum=np.zeros(self.K),
                converged=False,
                iterations=iteration,
                final_error=float('inf'),
                computation_time=time.time() - start_time,
                error_message=str(e)
            )

        computation_time = time.time() - start_time

        # Create enhanced result with sparsity information
        result = IAAResult(
            power_spectrum=P,
            converged=converged,
            iterations=iteration + 1,
            final_error=final_error,
            computation_time=computation_time,
            condition_numbers=condition_numbers,
            iteration_history=iteration_history
        )

        # Add sparsity metrics to result
        result.sparsity_history = sparsity_history
        result.final_sparsity = sparsity_history[-1] if sparsity_history else None

        return result

    def _initialize_sparse_power_spectrum(self, X: np.ndarray) -> np.ndarray:
        """Initialize power spectrum with sparsity awareness."""
        # Start with standard initialization
        P_init = self._initialize_power_spectrum(X)

        if self.sparsity_prior == 'laplace':
            # Apply soft thresholding to encourage sparsity
            threshold = self.sparsity_weight * np.max(P_init)
            P_init = np.maximum(P_init - threshold, 0.1 * P_init)

        elif self.sparsity_prior == 'student_t':
            # Use heavy-tailed prior initialization
            # Keep only strongest components
            sorted_indices = np.argsort(P_init)[::-1]
            n_keep = max(1, self.K // 10)  # Keep top 10%
            P_sparse = np.zeros_like(P_init)
            P_sparse[sorted_indices[:n_keep]] = P_init[sorted_indices[:n_keep]]
            P_init = P_sparse + 1e-3 * np.max(P_init)

        return P_init

    def _update_sparse_power_estimates(
        self,
        X: np.ndarray,
        R: np.ndarray,
        P_prev: np.ndarray
    ) -> np.ndarray:
        """Update power estimates with sparsity regularization."""
        # Standard IAA update
        P_standard = self._update_power_estimates(X, R)

        if self.sparsity_prior == 'none':
            return P_standard

        # Apply sparsity regularization
        if self.sparsity_prior == 'laplace':
            # Soft thresholding (L1 regularization)
            threshold = self.sparsity_weight * np.max(P_standard)
            P_sparse = self._soft_threshold(P_standard, threshold)

        elif self.sparsity_prior == 'student_t':
            # Iterative reweighted approach
            P_sparse = self._iterative_reweighted_update(P_standard, P_prev)

        else:
            P_sparse = P_standard

        return P_sparse

    def _apply_sparsity_constraints(self, P: np.ndarray) -> np.ndarray:
        """Apply additional sparsity constraints."""
        # Ensure minimum power level
        P_constrained = np.maximum(P, 1e-6 * np.max(P))

        # Optional: Apply hard thresholding to enforce strict sparsity
        if hasattr(self, 'hard_threshold') and self.hard_threshold:
            # Keep only strongest peaks
            threshold = 0.01 * np.max(P_constrained)  # 1% of maximum
            P_constrained[P_constrained < threshold] = 1e-12

        return P_constrained

    def _soft_threshold(self, x: np.ndarray, threshold: float) -> np.ndarray:
        """Apply soft thresholding operator."""
        return np.sign(x) * np.maximum(np.abs(x) - threshold, 0.1 * np.abs(x))

    def _iterative_reweighted_update(self, P_new: np.ndarray, P_prev: np.ndarray) -> np.ndarray:
        """Apply iterative reweighted least squares for sparsity."""
        # Compute weights based on previous iteration
        epsilon = 1e-6 * np.max(P_prev)
        weights = 1.0 / (P_prev + epsilon)

        # Weighted update (simplified version)
        P_weighted = P_new / (1 + self.sparsity_weight * weights)

        return P_weighted

    def _compute_sparsity_metrics(self, P: np.ndarray) -> SparsityMetrics:
        """Compute comprehensive sparsity metrics."""
        # Normalize power spectrum
        P_norm = P / (np.sum(P) + 1e-12)

        # Gini coefficient
        sorted_P = np.sort(P_norm)
        n = len(P_norm)
        index = np.arange(1, n + 1)
        gini = 2 * np.sum(index * sorted_P) / (n * np.sum(sorted_P)) - (n + 1) / n

        # L0 norm (number of significant components)
        threshold = 0.01 * np.max(P)  # 1% threshold
        l0_norm = np.sum(P > threshold)

        # L1/L2 ratio
        l1_norm = np.sum(P_norm)
        l2_norm = np.sqrt(np.sum(P_norm**2))
        l1_l2_ratio = l1_norm / (l2_norm + 1e-12)

        # Entropy
        entropy = -np.sum(P_norm * np.log(P_norm + 1e-12))

        # Effective support size (90% energy)
        sorted_indices = np.argsort(P)[::-1]
        cumulative_energy = np.cumsum(P[sorted_indices])
        total_energy = cumulative_energy[-1]
        support_size = np.sum(cumulative_energy <= 0.9 * total_energy) + 1

        return SparsityMetrics(
            gini_coefficient=gini,
            l0_norm=int(l0_norm),
            l1_l2_ratio=l1_l2_ratio,
            entropy=entropy,
            support_size=int(support_size)
        )


class MethodComparison:
    """
    Comparison framework for different spectral estimation methods.

    This class provides tools for comparing sparse IAA with traditional
    methods like FFT, MUSIC, and ESPRIT.
    """

    def __init__(self):
        self.methods = {}
        self.results = {}

    def add_method(self, name: str, estimator) -> None:
        """Add a method for comparison."""
        self.methods[name] = estimator

    def compare_methods(
        self,
        observations: np.ndarray,
        true_parameters: Optional[Dict] = None
    ) -> Dict[str, Any]:
        """
        Compare all registered methods on given observations.

        Parameters
        ----------
        observations : ndarray
            Input observations
        true_parameters : dict, optional
            True source parameters for performance evaluation

        Returns
        -------
        comparison_results : dict
            Comprehensive comparison results
        """
        results = {}

        for method_name, estimator in self.methods.items():
            try:
                import time
                start_time = time.time()

                # Apply method
                if hasattr(estimator, 'fit'):
                    result = estimator.fit(observations)
                else:
                    result = estimator(observations)

                elapsed_time = time.time() - start_time

                # Store results
                results[method_name] = {
                    'result': result,
                    'computation_time': elapsed_time,
                    'converged': getattr(result, 'converged', True),
                    'error': None
                }

                # Evaluate performance if true parameters available
                if true_parameters is not None:
                    performance = self._evaluate_performance(result, true_parameters)
                    results[method_name]['performance'] = performance

            except Exception as e:
                logger.error(f"Method {method_name} failed: {e}")
                results[method_name] = {
                    'result': None,
                    'computation_time': float('inf'),
                    'converged': False,
                    'error': str(e)
                }

        return results

    def _evaluate_performance(self, result, true_parameters: Dict) -> Dict[str, float]:
        """Evaluate performance against true parameters."""
        performance = {}

        # Extract power spectrum
        if hasattr(result, 'power_spectrum'):
            power_spectrum = result.power_spectrum
        else:
            power_spectrum = result

        # Find peaks
        if hasattr(result, 'find_peaks'):
            peaks = result.find_peaks(threshold_db=6.0)
        else:
            # Simple peak finding
            peaks, _ = find_peaks(power_spectrum, height=0.1*np.max(power_spectrum))

        # Compute metrics
        true_angles = true_parameters.get('angles', [])
        angle_grid = true_parameters.get('angle_grid', np.arange(len(power_spectrum)))

        if len(true_angles) > 0 and len(peaks) > 0:
            detected_angles = angle_grid[peaks]

            # Localization accuracy
            errors = []
            for true_angle in true_angles:
                min_error = np.min(np.abs(detected_angles - true_angle))
                errors.append(min_error)

            performance['mean_localization_error'] = np.mean(errors)
            performance['max_localization_error'] = np.max(errors)

        # Detection metrics
        performance['num_detected'] = len(peaks)
        performance['num_true'] = len(true_angles)
        performance['detection_rate'] = min(len(peaks) / max(len(true_angles), 1), 2.0)

        # Resolution metrics
        if len(power_spectrum) > 0:
            performance['peak_to_average'] = np.max(power_spectrum) / np.mean(power_spectrum)
            performance['dynamic_range_db'] = 10 * np.log10(
                np.max(power_spectrum) / (np.min(power_spectrum) + 1e-12)
            )

        return performance


class ResolutionAnalyzer:
    """
    Tools for analyzing resolution performance of spectral estimators.

    This class provides methods for measuring resolution, beamwidth,
    and other performance characteristics.
    """

    def __init__(self):
        pass

    def compute_resolution_metrics(
        self,
        power_spectrum: np.ndarray,
        grid: np.ndarray
    ) -> 'ResolutionMetrics':
        """
        Compute comprehensive resolution metrics.

        Parameters
        ----------
        power_spectrum : ndarray
            Power spectrum to analyze
        grid : ndarray
            Grid points (e.g., angles, frequencies)

        Returns
        -------
        metrics : ResolutionMetrics
            Resolution analysis results
        """
        # Find main peak
        peak_idx = np.argmax(power_spectrum)
        peak_power = power_spectrum[peak_idx]

        # Measure beamwidth
        beamwidth = self.measure_beamwidth(power_spectrum, grid, method='3dB')

        # Measure peak sidelobe level
        peak_sidelobe_level = self.compute_peak_sidelobe_ratio(power_spectrum, grid)

        # Measure integrated sidelobe level
        integrated_sidelobe_level = self.compute_integrated_sidelobe_level(
            power_spectrum, peak_idx
        )

        # Resolution figure of merit (combines beamwidth and sidelobe performance)
        resolution_fom = beamwidth * (10**(-peak_sidelobe_level/10))  # Lower is better

        return ResolutionMetrics(
            beamwidth=beamwidth,
            peak_sidelobe_level=peak_sidelobe_level,
            integrated_sidelobe_level=integrated_sidelobe_level,
            resolution_figure_of_merit=resolution_fom,
            peak_location=grid[peak_idx],
            peak_power_db=10 * np.log10(peak_power + 1e-12)
        )

    def measure_beamwidth(
        self,
        power_spectrum: np.ndarray,
        grid: np.ndarray,
        method: str = '3dB'
    ) -> float:
        """
        Measure beamwidth of main lobe.

        Parameters
        ----------
        power_spectrum : ndarray
            Power spectrum
        grid : ndarray
            Grid points
        method : str, default='3dB'
            Beamwidth measurement method ('3dB', '6dB', 'HPBW')

        Returns
        -------
        beamwidth : float
            Measured beamwidth in grid units
        """
        peak_idx = np.argmax(power_spectrum)
        peak_power = power_spectrum[peak_idx]

        # Determine threshold based on method
        if method == '3dB' or method == 'HPBW':
            threshold = peak_power / 2  # Half power
        elif method == '6dB':
            threshold = peak_power / 4  # Quarter power
        else:
            raise ValueError(f"Unknown beamwidth method: {method}")

        # Find points where power drops below threshold
        left_idx = peak_idx
        right_idx = peak_idx

        while left_idx > 0 and power_spectrum[left_idx] > threshold:
            left_idx -= 1

        while right_idx < len(power_spectrum) - 1 and power_spectrum[right_idx] > threshold:
            right_idx += 1

        # Interpolate for more accurate measurement
        if left_idx < len(grid) - 1 and right_idx < len(grid):
            beamwidth = grid[right_idx] - grid[left_idx]
        else:
            beamwidth = float('inf')  # Very wide beam

        return beamwidth

    def compute_peak_sidelobe_ratio(
        self,
        power_spectrum: np.ndarray,
        grid: np.ndarray
    ) -> float:
        """
        Compute peak sidelobe level relative to main peak.

        Parameters
        ----------
        power_spectrum : ndarray
            Power spectrum
        grid : ndarray
            Grid points

        Returns
        -------
        psl_db : float
            Peak sidelobe level in dB (negative value)
        """
        peak_idx = np.argmax(power_spectrum)
        peak_power = power_spectrum[peak_idx]

        # Exclude main lobe region (±10% of spectrum)
        exclusion_width = max(1, len(power_spectrum) // 10)
        left_bound = max(0, peak_idx - exclusion_width)
        right_bound = min(len(power_spectrum), peak_idx + exclusion_width)

        # Find maximum sidelobe
        left_sidelobes = power_spectrum[:left_bound] if left_bound > 0 else []
        right_sidelobes = power_spectrum[right_bound:] if right_bound < len(power_spectrum) else []

        max_sidelobe_power = 0
        if len(left_sidelobes) > 0:
            max_sidelobe_power = max(max_sidelobe_power, np.max(left_sidelobes))
        if len(right_sidelobes) > 0:
            max_sidelobe_power = max(max_sidelobe_power, np.max(right_sidelobes))

        # Convert to dB
        psl_db = 10 * np.log10(max_sidelobe_power / (peak_power + 1e-12))

        return psl_db

    def compute_integrated_sidelobe_level(
        self,
        power_spectrum: np.ndarray,
        peak_idx: int
    ) -> float:
        """Compute integrated sidelobe level."""
        # Exclude main lobe region
        exclusion_width = max(1, len(power_spectrum) // 20)  # ±5%
        left_bound = max(0, peak_idx - exclusion_width)
        right_bound = min(len(power_spectrum), peak_idx + exclusion_width)

        # Integrate sidelobes
        sidelobe_power = (np.sum(power_spectrum[:left_bound]) +
                         np.sum(power_spectrum[right_bound:]))

        total_power = np.sum(power_spectrum)

        # Convert to dB
        isl_db = 10 * np.log10(sidelobe_power / (total_power + 1e-12))

        return isl_db


@dataclass
class ResolutionMetrics:
    """Container for resolution analysis metrics."""
    beamwidth: float
    peak_sidelobe_level: float
    integrated_sidelobe_level: float
    resolution_figure_of_merit: float
    peak_location: float
    peak_power_db: float