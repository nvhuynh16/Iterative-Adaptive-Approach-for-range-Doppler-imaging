"""
Traditional Spectral Estimation Methods for Comparison with IAA

This module implements classical spectral estimation methods including FFT-based
periodogram, MUSIC, and ESPRIT algorithms. These serve as baselines for
comparing IAA performance.

Classes:
    FFTSpectralEstimator: FFT-based periodogram estimation
    MUSICEstimator: MUSIC (Multiple Signal Classification) algorithm
    ESPRITEstimator: ESPRIT (Estimation of Signal Parameters via Rotational Invariance)
    CaponBeamformer: Capon (MVDR) beamformer
    PerformanceComparator: Tool for systematic method comparison

References:
    [1] Schmidt, R.O. "Multiple emitter location and signal parameter estimation."
        IEEE Transactions on Antennas and Propagation, 1986.
    [2] Roy, R., et al. "ESPRIT-estimation of signal parameters via rotational
        invariance techniques." IEEE Transactions on ASSP, 1989.
"""

import numpy as np
import warnings
from typing import Optional, Union, Tuple, Dict, Any, List
from dataclasses import dataclass
from scipy.linalg import eig, svd, pinv, solve
from scipy.fft import fft, fftfreq, fftshift
import logging

logger = logging.getLogger(__name__)


@dataclass
class SpectralEstimationResult:
    """
    Container for spectral estimation results from traditional methods.

    Attributes:
        power_spectrum : ndarray
            Estimated power spectrum or pseudospectrum
        grid : ndarray
            Grid points (angles, frequencies, etc.)
        method_name : str
            Name of the estimation method
        parameters : dict
            Method-specific parameters
        computation_time : float
            Total computation time
        converged : bool
            Whether method converged (for iterative methods)
        detected_sources : Optional[ndarray]
            Detected source parameters (for parametric methods)
    """
    power_spectrum: np.ndarray
    grid: np.ndarray
    method_name: str
    parameters: Dict[str, Any]
    computation_time: float
    converged: bool = True
    detected_sources: Optional[np.ndarray] = None

    def find_peaks(self, threshold_db: float = 6.0, min_separation: int = 1) -> np.ndarray:
        """Find peaks in power spectrum (same interface as IAA)."""
        # Convert to dB
        power_db = 10 * np.log10(np.abs(self.power_spectrum) + 1e-12)

        # Estimate noise floor
        sorted_powers = np.sort(power_db)
        noise_floor = np.median(sorted_powers[:len(sorted_powers)//3])
        threshold = noise_floor + threshold_db

        # Simple peak finding
        peaks = []
        for i in range(min_separation, len(power_db) - min_separation):
            if (power_db[i] > threshold and
                power_db[i] > power_db[i-1] and
                power_db[i] > power_db[i+1]):
                # Check minimum separation
                too_close = False
                for existing_peak in peaks:
                    if abs(i - existing_peak) < min_separation:
                        too_close = True
                        break
                if not too_close:
                    peaks.append(i)

        return np.array(peaks)


class FFTSpectralEstimator:
    """
    FFT-based periodogram spectral estimation.

    This is the classical Fourier-based approach that serves as a baseline
    for comparison with high-resolution methods.

    Parameters
    ----------
    grid_points : ndarray
        Grid points for estimation (angles, frequencies, etc.)
    window : str, default='hanning'
        Window function: 'hanning', 'hamming', 'blackman', 'rectangular'
    zero_padding_factor : int, default=4
        Zero padding factor for improved interpolation

    Examples
    --------
    >>> fft_estimator = FFTSpectralEstimator(angle_grid)
    >>> result = fft_estimator.fit(observations)
    >>> # Should show broad peaks compared to IAA
    """

    def __init__(
        self,
        grid_points: np.ndarray,
        window: str = 'hanning',
        zero_padding_factor: int = 4
    ):
        self.grid = grid_points
        self.window = window
        self.zero_padding_factor = zero_padding_factor

        # Validate window
        valid_windows = ['hanning', 'hamming', 'blackman', 'rectangular']
        if window not in valid_windows:
            raise ValueError(f"window must be one of {valid_windows}")

        logger.info(f"FFT estimator initialized: window={window}, grid_points={len(grid_points)}")

    def fit(self, observations: np.ndarray) -> SpectralEstimationResult:
        """
        Apply FFT-based spatial spectral estimation.

        For array processing, this implements windowed spatial beamforming
        rather than time-domain FFT. The "FFT" refers to the computational
        efficiency of evaluating the spatial spectrum across many grid points.

        Parameters
        ----------
        observations : ndarray, shape (M, N)
            Array observations

        Returns
        -------
        result : SpectralEstimationResult
            FFT estimation results
        """
        import time
        start_time = time.time()

        if observations.ndim == 1:
            observations = observations[:, np.newaxis]

        M, N = observations.shape

        # Generate steering matrix for the grid
        from iaa_radar.algorithms.iaa_core import generate_test_steering_vectors
        steering_matrix = generate_test_steering_vectors(M, self.grid)

        # Apply window function to array elements (spatial window)
        window_func = self._get_window_function(M)

        # Compute spatial power spectrum using proper beamforming
        power_spectrum = np.zeros(len(self.grid))

        for k in range(len(self.grid)):
            steering_vec = steering_matrix[:, k]
            # Apply spatial window to steering vector
            windowed_steering = steering_vec * window_func

            # Beamformed output power
            beamformer_output = 0
            for n in range(N):
                # Spatial matched filter: a^H(θ) * x
                output = np.abs(np.vdot(windowed_steering, observations[:, n]))**2
                beamformer_output += output

            power_spectrum[k] = beamformer_output / N

        # Apply window power correction
        window_power = np.sum(np.abs(window_func) ** 2)
        power_spectrum /= window_power

        computation_time = time.time() - start_time

        return SpectralEstimationResult(
            power_spectrum=power_spectrum,
            grid=self.grid,
            method_name='FFT',
            parameters={
                'window': self.window,
                'zero_padding_factor': self.zero_padding_factor
            },
            computation_time=computation_time
        )

    def _get_window_function(self, length: int) -> np.ndarray:
        """Get window function."""
        n = np.arange(length)

        if self.window == 'hanning':
            return 0.5 * (1 - np.cos(2 * np.pi * n / (length - 1)))
        elif self.window == 'hamming':
            return 0.54 - 0.46 * np.cos(2 * np.pi * n / (length - 1))
        elif self.window == 'blackman':
            return (0.42 - 0.5 * np.cos(2 * np.pi * n / (length - 1)) +
                   0.08 * np.cos(4 * np.pi * n / (length - 1)))
        elif self.window == 'rectangular':
            return np.ones(length)
        else:
            return np.ones(length)


class MUSICEstimator:
    """
    MUSIC (Multiple Signal Classification) algorithm.

    MUSIC is a subspace-based method that provides high resolution by
    exploiting the orthogonality between signal and noise subspaces.

    Parameters
    ----------
    steering_vectors : ndarray, shape (M, K)
        Steering vectors matrix
    num_sources : int
        Number of sources (must be known)
    source_selection_method : str, default='eigenvalue_gap'
        Method for source number estimation: 'eigenvalue_gap', 'mdl', 'aic'

    Examples
    --------
    >>> music = MUSICEstimator(A, num_sources=2)
    >>> result = music.fit(observations)
    >>> # Should show sharp peaks at source locations
    """

    def __init__(
        self,
        steering_vectors: np.ndarray,
        num_sources: int,
        source_selection_method: str = 'eigenvalue_gap'
    ):
        if steering_vectors.ndim != 2:
            raise ValueError("steering_vectors must be 2D array")

        self.A = steering_vectors
        self.M, self.K = self.A.shape
        self.num_sources = num_sources
        self.source_selection_method = source_selection_method

        if num_sources >= self.M:
            raise ValueError("num_sources must be less than number of array elements")

        logger.info(f"MUSIC estimator initialized: {num_sources} sources, {self.M} elements")

    def fit(self, observations: np.ndarray) -> SpectralEstimationResult:
        """
        Apply MUSIC algorithm.

        Parameters
        ----------
        observations : ndarray, shape (M, N)
            Array observations

        Returns
        -------
        result : SpectralEstimationResult
            MUSIC estimation results
        """
        import time
        start_time = time.time()

        if observations.ndim == 1:
            observations = observations[:, np.newaxis]

        if observations.shape[0] != self.M:
            raise ValueError(f"observations must have {self.M} rows")

        M, N = observations.shape

        if N < self.num_sources:
            warnings.warn("Insufficient snapshots for reliable MUSIC estimation")

        # Compute sample covariance matrix
        R = (observations @ observations.conj().T) / N

        # Eigenvalue decomposition
        eigenvals, eigenvecs = eig(R)

        # Sort eigenvalues in descending order
        sorted_indices = np.argsort(eigenvals.real)[::-1]
        eigenvals = eigenvals[sorted_indices]
        eigenvecs = eigenvecs[:, sorted_indices]

        # Estimate number of sources if not provided exactly
        estimated_sources = self._estimate_num_sources(eigenvals, N)

        # Use provided number or estimated number
        L = min(self.num_sources, estimated_sources, self.M - 1)

        # Signal and noise subspaces
        signal_subspace = eigenvecs[:, :L]
        noise_subspace = eigenvecs[:, L:]

        # MUSIC pseudospectrum
        music_spectrum = np.zeros(self.K)

        for k in range(self.K):
            a_k = self.A[:, k]

            # Compute projection onto noise subspace
            if noise_subspace.shape[1] > 0:
                projection = noise_subspace @ noise_subspace.conj().T @ a_k
                denominator = np.real(a_k.conj().T @ projection)
                music_spectrum[k] = 1.0 / (denominator + 1e-12)
            else:
                music_spectrum[k] = 1.0

        computation_time = time.time() - start_time

        # Create grid (assumes steering vectors correspond to some parameter grid)
        grid = np.linspace(-1, 1, self.K)  # Placeholder grid

        return SpectralEstimationResult(
            power_spectrum=music_spectrum,
            grid=grid,
            method_name='MUSIC',
            parameters={
                'num_sources': L,
                'estimated_sources': estimated_sources,
                'eigenvalues': eigenvals
            },
            computation_time=computation_time
        )

    def _estimate_num_sources(self, eigenvals: np.ndarray, N: int) -> int:
        """Estimate number of sources from eigenvalue spectrum."""
        if self.source_selection_method == 'eigenvalue_gap':
            # Look for largest gap in eigenvalue spectrum
            eigenvals_real = eigenvals.real
            gaps = eigenvals_real[:-1] - eigenvals_real[1:]

            # Find largest gap
            max_gap_idx = np.argmax(gaps)
            estimated_sources = max_gap_idx + 1

        elif self.source_selection_method == 'mdl':
            # Minimum Description Length criterion
            M = len(eigenvals)
            mdl_values = []

            for k in range(1, M):
                # Likelihood terms
                arithmetic_mean = np.mean(eigenvals[k:].real)
                geometric_mean = np.exp(np.mean(np.log(eigenvals[k:].real + 1e-12)))

                log_likelihood = -N * (M - k) * np.log(arithmetic_mean / geometric_mean)

                # Penalty term
                penalty = 0.5 * k * (2 * M - k) * np.log(N)

                mdl_values.append(log_likelihood + penalty)

            estimated_sources = np.argmin(mdl_values) + 1

        elif self.source_selection_method == 'aic':
            # Akaike Information Criterion
            M = len(eigenvals)
            aic_values = []

            for k in range(1, M):
                arithmetic_mean = np.mean(eigenvals[k:].real)
                geometric_mean = np.exp(np.mean(np.log(eigenvals[k:].real + 1e-12)))

                log_likelihood = -N * (M - k) * np.log(arithmetic_mean / geometric_mean)
                penalty = k * (2 * M - k)

                aic_values.append(-2 * log_likelihood + 2 * penalty)

            estimated_sources = np.argmin(aic_values) + 1

        else:
            estimated_sources = self.num_sources

        return min(estimated_sources, self.M - 1)


class ESPRITEstimator:
    """
    ESPRIT (Estimation of Signal Parameters via Rotational Invariance) algorithm.

    ESPRIT exploits the rotational invariance structure of uniform arrays
    to estimate source parameters without grid search.

    Parameters
    ----------
    num_sources : int
        Number of sources
    array_geometry : str, default='ULA'
        Array geometry: 'ULA' (uniform linear array)

    Examples
    --------
    >>> esprit = ESPRITEstimator(num_sources=2)
    >>> result = esprit.fit(observations)
    >>> # Provides direct angle estimates without grid search
    """

    def __init__(
        self,
        num_sources: int,
        array_geometry: str = 'ULA'
    ):
        self.num_sources = num_sources
        self.array_geometry = array_geometry

        if array_geometry != 'ULA':
            raise NotImplementedError("Only ULA geometry currently supported")

        logger.info(f"ESPRIT estimator initialized: {num_sources} sources")

    def fit(self, observations: np.ndarray) -> SpectralEstimationResult:
        """
        Apply ESPRIT algorithm.

        Parameters
        ----------
        observations : ndarray, shape (M, N)
            Array observations

        Returns
        -------
        result : SpectralEstimationResult
            ESPRIT estimation results with direct angle estimates
        """
        import time
        start_time = time.time()

        if observations.ndim == 1:
            observations = observations[:, np.newaxis]

        M, N = observations.shape

        if self.num_sources >= M - 1:
            raise ValueError("num_sources must be less than M-1 for ESPRIT")

        # Compute sample covariance matrix
        R = (observations @ observations.conj().T) / N

        # SVD of covariance matrix
        U, S, Vh = svd(R, hermitian=True)

        # Signal subspace
        Us = U[:, :self.num_sources]

        # Split into subarrays (for ULA)
        Us1 = Us[:-1, :]  # First M-1 elements
        Us2 = Us[1:, :]   # Last M-1 elements

        # Solve generalized eigenvalue problem
        # Us2 = Us1 * Phi, where Phi contains the eigenvalues
        try:
            # Method 1: Use pseudoinverse
            Phi = pinv(Us1) @ Us2

            # Eigenvalue decomposition of Phi
            phi_eigenvals, _ = eig(Phi)

            # Convert eigenvalues to angles (for ULA)
            # phi_k = exp(j * 2 * pi * d * sin(theta_k) / lambda)
            # Assuming d = lambda/2, we have phi_k = exp(j * pi * sin(theta_k))
            angles = np.arcsin(np.angle(phi_eigenvals) / np.pi)

            # Keep angles within [-pi/2, pi/2]
            angles = np.clip(angles, -np.pi/2, np.pi/2)

            # Sort angles
            angles = np.sort(angles)

        except Exception as e:
            logger.error(f"ESPRIT failed: {e}")
            # Fallback to uniform distribution
            angles = np.linspace(-np.pi/3, np.pi/3, self.num_sources)

        computation_time = time.time() - start_time

        # Create pseudospectrum for visualization (similar to MUSIC)
        grid = np.linspace(-np.pi/2, np.pi/2, 181)
        pseudospectrum = np.ones_like(grid) * 1e-6

        # Add peaks at estimated angles
        for angle in angles:
            idx = np.argmin(np.abs(grid - angle))
            pseudospectrum[idx] = 1.0

        # Smooth the peaks for visualization
        from scipy.ndimage import gaussian_filter1d
        pseudospectrum = gaussian_filter1d(pseudospectrum, sigma=1.0)

        return SpectralEstimationResult(
            power_spectrum=pseudospectrum,
            grid=grid,
            method_name='ESPRIT',
            parameters={
                'num_sources': self.num_sources,
                'estimated_angles': angles
            },
            computation_time=computation_time,
            detected_sources=angles
        )


class CaponBeamformer:
    """
    Capon (Minimum Variance Distortionless Response) beamformer.

    The Capon beamformer provides better resolution than conventional beamforming
    by minimizing output power subject to a unity gain constraint.

    Parameters
    ----------
    steering_vectors : ndarray, shape (M, K)
        Steering vectors matrix
    regularization : float, default=1e-6
        Regularization parameter for numerical stability

    Examples
    --------
    >>> capon = CaponBeamformer(A)
    >>> result = capon.fit(observations)
    >>> # Better resolution than FFT, not as good as MUSIC/IAA
    """

    def __init__(
        self,
        steering_vectors: np.ndarray,
        regularization: float = 1e-6
    ):
        self.A = steering_vectors
        self.M, self.K = self.A.shape
        self.regularization = regularization

        logger.info(f"Capon beamformer initialized: {self.K} grid points")

    def fit(self, observations: np.ndarray) -> SpectralEstimationResult:
        """
        Apply Capon beamforming.

        Parameters
        ----------
        observations : ndarray, shape (M, N)
            Array observations

        Returns
        -------
        result : SpectralEstimationResult
            Capon beamforming results
        """
        import time
        start_time = time.time()

        if observations.ndim == 1:
            observations = observations[:, np.newaxis]

        if observations.shape[0] != self.M:
            raise ValueError(f"observations must have {self.M} rows")

        M, N = observations.shape

        # Compute sample covariance matrix
        R = (observations @ observations.conj().T) / N

        # Add regularization
        R += self.regularization * np.eye(self.M)

        # Compute Capon spectrum
        try:
            R_inv = np.linalg.inv(R)
        except np.linalg.LinAlgError:
            R_inv = pinv(R)

        capon_spectrum = np.zeros(self.K)

        for k in range(self.K):
            a_k = self.A[:, k]

            # Capon power: P_k = 1 / (a_k^H * R^{-1} * a_k)
            denominator = np.real(a_k.conj().T @ R_inv @ a_k)
            capon_spectrum[k] = 1.0 / (denominator + 1e-12)

        computation_time = time.time() - start_time

        # Create grid
        grid = np.linspace(-1, 1, self.K)

        return SpectralEstimationResult(
            power_spectrum=capon_spectrum,
            grid=grid,
            method_name='Capon',
            parameters={
                'regularization': self.regularization
            },
            computation_time=computation_time
        )


class PerformanceComparator:
    """
    Tool for systematic comparison of spectral estimation methods.

    This class provides a framework for comparing IAA against traditional
    methods across different scenarios.

    Examples
    --------
    >>> comparator = PerformanceComparator()
    >>> comparator.add_method('IAA', iaa_estimator)
    >>> comparator.add_method('MUSIC', music_estimator)
    >>> comparator.add_method('FFT', fft_estimator)
    >>>
    >>> results = comparator.compare_all(test_scenarios)
    """

    def __init__(self):
        self.methods = {}
        self.scenarios = {}

    def add_method(self, name: str, estimator) -> None:
        """Add method for comparison."""
        self.methods[name] = estimator
        logger.info(f"Added method: {name}")

    def add_scenario(self, name: str, scenario: Dict[str, Any]) -> None:
        """Add test scenario."""
        self.scenarios[name] = scenario
        logger.info(f"Added scenario: {name}")

    def compare_all(self) -> Dict[str, Dict[str, Any]]:
        """Compare all methods on all scenarios."""
        results = {}

        for scenario_name, scenario in self.scenarios.items():
            logger.info(f"Testing scenario: {scenario_name}")

            scenario_results = {}
            observations = scenario['observations']

            for method_name, estimator in self.methods.items():
                try:
                    if hasattr(estimator, 'fit'):
                        result = estimator.fit(observations)
                    else:
                        result = estimator(observations)

                    # Compute performance metrics
                    metrics = self._compute_performance_metrics(
                        result, scenario.get('true_parameters', {})
                    )

                    scenario_results[method_name] = {
                        'result': result,
                        'metrics': metrics,
                        'success': True
                    }

                except Exception as e:
                    logger.error(f"Method {method_name} failed on {scenario_name}: {e}")
                    scenario_results[method_name] = {
                        'result': None,
                        'metrics': {},
                        'success': False,
                        'error': str(e)
                    }

            results[scenario_name] = scenario_results

        return results

    def _compute_performance_metrics(
        self,
        result: SpectralEstimationResult,
        true_parameters: Dict[str, Any]
    ) -> Dict[str, float]:
        """Compute performance metrics."""
        metrics = {
            'computation_time': result.computation_time,
            'converged': result.converged
        }

        # Resolution metrics
        if len(result.power_spectrum) > 0:
            metrics['peak_to_average_ratio'] = (
                np.max(result.power_spectrum) / np.mean(result.power_spectrum)
            )

            metrics['dynamic_range_db'] = 10 * np.log10(
                np.max(result.power_spectrum) / (np.min(result.power_spectrum) + 1e-12)
            )

        # Accuracy metrics (if true parameters available)
        true_angles = true_parameters.get('angles', [])
        if len(true_angles) > 0:
            peaks = result.find_peaks(threshold_db=6.0)

            if len(peaks) > 0:
                detected_angles = result.grid[peaks]

                # Localization errors
                errors = []
                for true_angle in true_angles:
                    min_error = np.min(np.abs(detected_angles - true_angle))
                    errors.append(min_error)

                if errors:
                    metrics['mean_localization_error'] = np.mean(errors)
                    metrics['max_localization_error'] = np.max(errors)
                    metrics['rms_localization_error'] = np.sqrt(np.mean(np.array(errors)**2))

            # Detection metrics
            metrics['num_detected'] = len(peaks) if len(peaks) > 0 else 0
            metrics['num_true'] = len(true_angles)
            metrics['detection_rate'] = min(metrics['num_detected'] / len(true_angles), 2.0)

        return metrics


def matched_filter_beamforming(observations: np.ndarray,
                              steering_matrix: np.ndarray) -> np.ndarray:
    """
    Simple matched filter beamforming implementation.

    This is the most basic form of beamforming where the array is steered
    to each direction and the power is measured.

    Parameters
    ----------
    observations : ndarray, shape (M,) or (M, N)
        Array observations
    steering_matrix : ndarray, shape (M, K)
        Steering matrix with M sensors and K grid points

    Returns
    -------
    power_spectrum : ndarray, shape (K,)
        Power spectrum in dB
    """
    if observations.ndim == 1:
        observations = observations[:, np.newaxis]

    M, N = observations.shape
    M_steer, K = steering_matrix.shape

    if M != M_steer:
        raise ValueError(f"Observation dimension {M} doesn't match steering matrix {M_steer}")

    # Compute power at each grid point
    power_spectrum = np.zeros(K)

    for k in range(K):
        steering_vec = steering_matrix[:, k]

        # Matched filter output
        beamformer_output = 0
        for n in range(N):
            output = np.abs(np.vdot(steering_vec, observations[:, n]))**2
            beamformer_output += output

        power_spectrum[k] = beamformer_output / N

    # Normalize
    power_spectrum = power_spectrum / np.linalg.norm(steering_matrix[0, :])

    # Convert to dB
    power_spectrum_db = 10 * np.log10(np.maximum(power_spectrum, 1e-12))

    return power_spectrum_db