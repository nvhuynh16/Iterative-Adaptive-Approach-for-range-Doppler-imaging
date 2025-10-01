"""
Robust Iterative Adaptive Approach (IAA) Implementations

This module provides robust variants of IAA designed to handle challenging
conditions such as low SNR, heavy-tailed noise, and ill-conditioned problems.

Classes:
    RegularizedIAA: IAA with regularization for numerical stability
    WeightedIAA: IAA with adaptive weighting strategies
    RobustIAA: IAA robust to heavy-tailed noise distributions
    AdaptiveRegularizationIAA: IAA with adaptive regularization

References:
    [1] Yardibi, T., et al. "A regularized covariance matching approach for
        direction-of-arrival estimation." IEEE ICASSP, 2010.
    [2] Stoica, P., et al. "ℓp-norm based iterative adaptive approach for
        robust spectral analysis." Signal Processing, 2013.
"""

import numpy as np
import warnings
from typing import Optional, Union, Tuple, Dict, Any, List
from dataclasses import dataclass
from scipy.linalg import svd, norm, LinAlgError, solve, inv, pinv
from scipy.optimize import minimize_scalar
import logging

from .iaa_core import IterativeAdaptiveApproach, IAAResult, WeightedLeastSquaresSolver

logger = logging.getLogger(__name__)


class RegularizedIAA(IterativeAdaptiveApproach):
    """
    Regularized IAA for improved numerical stability and low SNR performance.

    This implementation adds regularization to the covariance matrix updates
    and uses singular value decomposition (SVD) for robust matrix operations.

    Parameters
    ----------
    steering_vectors : ndarray, shape (M, K)
        Steering vectors matrix
    regularization : float, default=1e-6
        Regularization parameter
    regularization_method : str, default='diagonal'
        Regularization method: 'diagonal', 'scaled_identity', 'svd_truncate'
    min_eigenvalue : float, default=1e-8
        Minimum eigenvalue for regularization
    **kwargs
        Additional arguments passed to parent class

    Examples
    --------
    >>> # Low SNR scenario where standard IAA might fail
    >>> riaa = RegularizedIAA(A, regularization=1e-4)
    >>> result = riaa.fit(low_snr_observations)
    >>>
    >>> # Should be more stable than standard IAA
    >>> assert result.converged
    """

    def __init__(
        self,
        steering_vectors: np.ndarray,
        regularization: float = 1e-6,
        regularization_method: str = 'diagonal',
        min_eigenvalue: float = 1e-8,
        adaptive_regularization: bool = True,
        **kwargs
    ):
        super().__init__(steering_vectors, **kwargs)

        self.regularization = regularization
        self.regularization_method = regularization_method
        self.min_eigenvalue = min_eigenvalue
        self.adaptive_regularization = adaptive_regularization

        # Validate regularization method
        valid_methods = ['diagonal', 'scaled_identity', 'svd_truncate', 'adaptive']
        if regularization_method not in valid_methods:
            raise ValueError(f"regularization_method must be one of {valid_methods}")

        logger.info(f"Regularized IAA initialized: method={regularization_method}, "
                   f"regularization={regularization}")

    def _compute_covariance_matrix(self, P: np.ndarray) -> np.ndarray:
        """Compute regularized covariance matrix."""
        # Standard covariance computation
        R = super()._compute_covariance_matrix(P)

        # Apply regularization based on method
        if self.regularization_method == 'diagonal':
            R += self.regularization * np.diag(np.diag(R))

        elif self.regularization_method == 'scaled_identity':
            trace_R = np.trace(R).real
            R += (self.regularization * trace_R / self.M) * np.eye(self.M)

        elif self.regularization_method == 'svd_truncate':
            R = self._svd_regularize(R)

        elif self.regularization_method == 'adaptive':
            R = self._adaptive_regularize(R)

        return R

    def _svd_regularize(self, R: np.ndarray) -> np.ndarray:
        """Apply SVD-based regularization."""
        try:
            # SVD decomposition
            U, S, Vh = svd(R, hermitian=True)

            # Regularize singular values
            S_reg = np.maximum(S, self.min_eigenvalue)

            # Optional: truncate very small singular values
            threshold = self.regularization * np.max(S)
            S_reg = np.where(S < threshold, threshold, S_reg)

            # Reconstruct matrix
            R_reg = U @ np.diag(S_reg) @ Vh

            return R_reg

        except LinAlgError:
            logger.warning("SVD regularization failed, using diagonal regularization")
            return R + self.regularization * np.eye(self.M)

    def _adaptive_regularize(self, R: np.ndarray) -> np.ndarray:
        """Apply adaptive regularization based on condition number."""
        cond_num = np.linalg.cond(R)

        if cond_num > 1e12:
            # Heavy regularization for ill-conditioned matrices
            reg_param = 1e-3 * np.trace(R).real / self.M
        elif cond_num > 1e8:
            # Medium regularization
            reg_param = 1e-4 * np.trace(R).real / self.M
        else:
            # Light regularization
            reg_param = self.regularization

        R_reg = R + reg_param * np.eye(self.M)

        logger.debug(f"Adaptive regularization: cond={cond_num:.2e}, reg={reg_param:.2e}")

        return R_reg

    def _update_power_estimates(self, X: np.ndarray, R: np.ndarray) -> np.ndarray:
        """Update power estimates with robust matrix inversion."""
        try:
            # Use regularized inverse
            R_inv = self._robust_inverse(R)

        except LinAlgError:
            logger.warning("Robust inverse failed, using pseudoinverse")
            R_inv = pinv(R)

        P_new = np.zeros(self.K, dtype=float)
        N = X.shape[1]

        for k in range(self.K):
            a_k = self.A[:, k]

            power_sum = 0.0
            for n in range(N):
                x_n = X[:, n]

                numerator = np.abs(a_k.conj().T @ R_inv @ x_n) ** 2
                denominator = np.real(a_k.conj().T @ R_inv @ a_k)

                # Add small regularization to denominator
                power_sum += numerator / (denominator + self.min_eigenvalue)

            P_new[k] = power_sum / N

        # Ensure positivity and finite values
        P_new = np.maximum(P_new, self.min_eigenvalue)

        return P_new

    def _robust_inverse(self, R: np.ndarray) -> np.ndarray:
        """Compute robust matrix inverse."""
        try:
            return inv(R)
        except LinAlgError:
            # Try Cholesky decomposition
            try:
                from scipy.linalg import cho_factor, cho_solve
                cho_fac = cho_factor(R)
                return cho_solve(cho_fac, np.eye(self.M))
            except LinAlgError:
                # Fall back to SVD-based pseudoinverse
                return pinv(R)


class WeightedIAA(IterativeAdaptiveApproach):
    """
    Weighted IAA with adaptive weighting strategies.

    This implementation uses adaptive weights to improve performance in
    challenging scenarios, including unequal source powers and correlated noise.

    Parameters
    ----------
    steering_vectors : ndarray, shape (M, K)
        Steering vectors matrix
    adaptive_weights : bool, default=True
        Whether to use adaptive weighting
    weight_update_method : str, default='power_based'
        Weight update method: 'power_based', 'snr_based', 'uncertainty_based'
    weight_smoothing : float, default=0.1
        Smoothing factor for weight updates (0=no smoothing, 1=full smoothing)
    **kwargs
        Additional arguments passed to parent class
    """

    def __init__(
        self,
        steering_vectors: np.ndarray,
        adaptive_weights: bool = True,
        weight_update_method: str = 'power_based',
        weight_smoothing: float = 0.1,
        **kwargs
    ):
        super().__init__(steering_vectors, **kwargs)

        self.adaptive_weights = adaptive_weights
        self.weight_update_method = weight_update_method
        self.weight_smoothing = weight_smoothing

        # Initialize weights
        self.weights = np.ones(self.K, dtype=float)

        valid_methods = ['power_based', 'snr_based', 'uncertainty_based']
        if weight_update_method not in valid_methods:
            raise ValueError(f"weight_update_method must be one of {valid_methods}")

        logger.info(f"Weighted IAA initialized: method={weight_update_method}")

    def _update_power_estimates(self, X: np.ndarray, R: np.ndarray) -> np.ndarray:
        """Update power estimates with adaptive weighting."""
        # Standard power update
        P_new = super()._update_power_estimates(X, R)

        if self.adaptive_weights:
            # Update weights based on current estimates
            self._update_weights(P_new, X, R)

            # Apply weights to power estimates
            P_weighted = self.weights * P_new

            return P_weighted
        else:
            return P_new

    def _update_weights(self, P: np.ndarray, X: np.ndarray, R: np.ndarray) -> None:
        """Update adaptive weights."""
        if self.weight_update_method == 'power_based':
            # Weight based on power estimates
            new_weights = np.sqrt(P / (np.mean(P) + 1e-12))

        elif self.weight_update_method == 'snr_based':
            # Weight based on estimated SNR
            new_weights = self._compute_snr_weights(P, R)

        elif self.weight_update_method == 'uncertainty_based':
            # Weight based on estimation uncertainty
            new_weights = self._compute_uncertainty_weights(P, X, R)

        else:
            new_weights = np.ones_like(self.weights)

        # Apply smoothing
        self.weights = ((1 - self.weight_smoothing) * self.weights +
                       self.weight_smoothing * new_weights)

        # Normalize weights
        self.weights /= (np.mean(self.weights) + 1e-12)

    def _compute_snr_weights(self, P: np.ndarray, R: np.ndarray) -> np.ndarray:
        """Compute weights based on estimated SNR."""
        # Estimate noise power from minimum power
        noise_power = np.min(P) * 0.1

        # Compute SNR for each grid point
        snr_estimates = P / (noise_power + 1e-12)

        # Convert to weights (higher SNR -> higher weight)
        weights = np.sqrt(snr_estimates) / np.sqrt(np.mean(snr_estimates))

        return weights

    def _compute_uncertainty_weights(
        self,
        P: np.ndarray,
        X: np.ndarray,
        R: np.ndarray
    ) -> np.ndarray:
        """Compute weights based on estimation uncertainty."""
        try:
            R_inv = inv(R)
        except LinAlgError:
            R_inv = pinv(R)

        weights = np.zeros(self.K)

        for k in range(self.K):
            a_k = self.A[:, k]

            # Estimate uncertainty from Cramér-Rao bound approximation
            fisher_info = np.real(a_k.conj().T @ R_inv @ a_k)
            uncertainty = 1.0 / (fisher_info + 1e-12)

            # Inverse relationship: lower uncertainty -> higher weight
            weights[k] = 1.0 / (uncertainty + 1e-6)

        # Normalize
        weights /= (np.mean(weights) + 1e-12)

        return weights


class RobustIAA(IterativeAdaptiveApproach):
    """
    Robust IAA implementation for heavy-tailed noise distributions.

    This implementation replaces the L2-norm optimization with Lp-norm
    optimization to provide robustness against outliers and heavy-tailed noise.

    Parameters
    ----------
    steering_vectors : ndarray, shape (M, K)
        Steering vectors matrix
    norm : str, default='L2'
        Norm type: 'L2', 'L1', 'Huber', 'Student-t'
    huber_threshold : float, default=1.345
        Threshold parameter for Huber norm
    student_t_dof : float, default=3.0
        Degrees of freedom for Student-t norm
    **kwargs
        Additional arguments passed to parent class

    Examples
    --------
    >>> # Heavy-tailed noise scenario
    >>> robust_iaa = RobustIAA(A, norm='Huber')
    >>> result = robust_iaa.fit(heavy_tailed_observations)
    >>>
    >>> # Should be more robust than standard L2-norm IAA
    """

    def __init__(
        self,
        steering_vectors: np.ndarray,
        norm: str = 'L2',
        huber_threshold: float = 1.345,
        student_t_dof: float = 3.0,
        **kwargs
    ):
        super().__init__(steering_vectors, **kwargs)

        self.norm = norm
        self.huber_threshold = huber_threshold
        self.student_t_dof = student_t_dof

        valid_norms = ['L2', 'L1', 'Huber', 'Student-t']
        if norm not in valid_norms:
            raise ValueError(f"norm must be one of {valid_norms}")

        logger.info(f"Robust IAA initialized with {norm} norm")

    def _update_power_estimates(self, X: np.ndarray, R: np.ndarray) -> np.ndarray:
        """Update power estimates using robust norm."""
        if self.norm == 'L2':
            return super()._update_power_estimates(X, R)

        # Robust power estimation
        P_new = np.zeros(self.K, dtype=float)

        try:
            R_inv = inv(R)
        except LinAlgError:
            R_inv = pinv(R)

        N = X.shape[1]

        for k in range(self.K):
            a_k = self.A[:, k]

            power_sum = 0.0
            for n in range(N):
                x_n = X[:, n]

                # Compute residual
                residual = x_n - (a_k.conj().T @ R_inv @ x_n) * a_k / (a_k.conj().T @ R_inv @ a_k)

                # Apply robust norm
                if self.norm == 'L1':
                    power_contribution = self._l1_power_estimate(x_n, a_k, R_inv)
                elif self.norm == 'Huber':
                    power_contribution = self._huber_power_estimate(x_n, a_k, R_inv, residual)
                elif self.norm == 'Student-t':
                    power_contribution = self._student_t_power_estimate(x_n, a_k, R_inv, residual)
                else:
                    power_contribution = 0.0

                power_sum += power_contribution

            P_new[k] = power_sum / N

        P_new = np.maximum(P_new, 1e-12)

        return P_new

    def _l1_power_estimate(self, x: np.ndarray, a: np.ndarray, R_inv: np.ndarray) -> float:
        """Compute power estimate using L1 norm."""
        # L1-norm based estimation (simplified)
        numerator = np.abs(a.conj().T @ R_inv @ x)  # Remove square for L1
        denominator = np.real(a.conj().T @ R_inv @ a)

        return numerator / (denominator + 1e-12)

    def _huber_power_estimate(
        self,
        x: np.ndarray,
        a: np.ndarray,
        R_inv: np.ndarray,
        residual: np.ndarray
    ) -> float:
        """Compute power estimate using Huber norm."""
        # Standard estimate
        numerator = np.abs(a.conj().T @ R_inv @ x) ** 2
        denominator = np.real(a.conj().T @ R_inv @ a)

        standard_estimate = numerator / (denominator + 1e-12)

        # Apply Huber weighting
        residual_norm = np.linalg.norm(residual)

        if residual_norm <= self.huber_threshold:
            # Quadratic region
            weight = 1.0
        else:
            # Linear region
            weight = self.huber_threshold / residual_norm

        return weight * standard_estimate

    def _student_t_power_estimate(
        self,
        x: np.ndarray,
        a: np.ndarray,
        R_inv: np.ndarray,
        residual: np.ndarray
    ) -> float:
        """Compute power estimate using Student-t distribution."""
        # Standard estimate
        numerator = np.abs(a.conj().T @ R_inv @ x) ** 2
        denominator = np.real(a.conj().T @ R_inv @ a)

        standard_estimate = numerator / (denominator + 1e-12)

        # Student-t weighting
        residual_norm_sq = np.sum(np.abs(residual)**2)
        weight = (self.student_t_dof + self.M) / (self.student_t_dof + residual_norm_sq)

        return weight * standard_estimate

    def _compute_covariance_matrix(self, P: np.ndarray) -> np.ndarray:
        """Compute robust covariance matrix."""
        R = super()._compute_covariance_matrix(P)

        # Apply robust covariance estimation if needed
        if self.norm in ['Huber', 'Student-t']:
            # Add extra regularization for robust methods
            extra_reg = 1e-6 * np.trace(R).real / self.M
            R += extra_reg * np.eye(self.M)

        return R


class AdaptiveRegularizationIAA(RegularizedIAA):
    """
    IAA with adaptive regularization parameter selection.

    This implementation automatically adjusts the regularization parameter
    based on the data characteristics and iteration progress.

    Parameters
    ----------
    steering_vectors : ndarray, shape (M, K)
        Steering vectors matrix
    initial_regularization : float, default=1e-6
        Initial regularization parameter
    adaptation_method : str, default='L_curve'
        Adaptation method: 'L_curve', 'GCV', 'condition_based'
    **kwargs
        Additional arguments passed to parent class
    """

    def __init__(
        self,
        steering_vectors: np.ndarray,
        initial_regularization: float = 1e-6,
        adaptation_method: str = 'condition_based',
        **kwargs
    ):
        super().__init__(steering_vectors, regularization=initial_regularization, **kwargs)

        self.initial_regularization = initial_regularization
        self.adaptation_method = adaptation_method

        valid_methods = ['L_curve', 'GCV', 'condition_based']
        if adaptation_method not in valid_methods:
            raise ValueError(f"adaptation_method must be one of {valid_methods}")

        logger.info(f"Adaptive regularization IAA: method={adaptation_method}")

    def fit(self, observations: np.ndarray) -> IAAResult:
        """Apply IAA with adaptive regularization."""
        # Store regularization history
        self.regularization_history = []

        return super().fit(observations)

    def _compute_covariance_matrix(self, P: np.ndarray) -> np.ndarray:
        """Compute covariance matrix with adaptive regularization."""
        # Compute base covariance
        R_base = np.zeros((self.M, self.M), dtype=complex)
        for k in range(self.K):
            a_k = self.A[:, k]
            R_base += P[k] * np.outer(a_k, a_k.conj())

        # Adapt regularization parameter
        if self.adaptation_method == 'condition_based':
            self.regularization = self._adapt_regularization_condition_based(R_base)
        elif self.adaptation_method == 'L_curve':
            self.regularization = self._adapt_regularization_l_curve(R_base)
        elif self.adaptation_method == 'GCV':
            self.regularization = self._adapt_regularization_gcv(R_base)

        self.regularization_history.append(self.regularization)

        # Apply regularization
        R = R_base + self.regularization * np.eye(self.M)

        return R

    def _adapt_regularization_condition_based(self, R: np.ndarray) -> float:
        """Adapt regularization based on condition number."""
        cond_num = np.linalg.cond(R)

        if cond_num > 1e14:
            reg_param = 1e-2 * np.trace(R).real / self.M
        elif cond_num > 1e12:
            reg_param = 1e-3 * np.trace(R).real / self.M
        elif cond_num > 1e10:
            reg_param = 1e-4 * np.trace(R).real / self.M
        elif cond_num > 1e8:
            reg_param = 1e-5 * np.trace(R).real / self.M
        else:
            reg_param = self.initial_regularization

        return reg_param

    def _adapt_regularization_l_curve(self, R: np.ndarray) -> float:
        """Adapt regularization using L-curve method (simplified)."""
        # Simplified L-curve approach
        # In practice, would need optimization over multiple regularization values

        eigenvals = np.linalg.eigvals(R).real
        eigenvals = np.sort(eigenvals)[::-1]  # Sort descending

        # Find elbow point in eigenvalue spectrum
        if len(eigenvals) > 2:
            # Simple heuristic: regularization based on eigenvalue gap
            ratio = eigenvals[0] / (eigenvals[-1] + 1e-12)

            if ratio > 1e10:
                reg_param = eigenvals[-1] * 0.1
            elif ratio > 1e6:
                reg_param = eigenvals[-1] * 0.01
            else:
                reg_param = self.initial_regularization
        else:
            reg_param = self.initial_regularization

        return reg_param

    def _adapt_regularization_gcv(self, R: np.ndarray) -> float:
        """Adapt regularization using Generalized Cross-Validation (simplified)."""
        # Simplified GCV approach
        # Would need access to observations for full implementation

        trace_R = np.trace(R).real

        # Use trace as proxy for data fit vs. smoothness trade-off
        reg_param = 1e-6 * trace_R / self.M

        return reg_param