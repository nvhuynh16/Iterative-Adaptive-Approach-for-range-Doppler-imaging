"""
Performance Metrics for IAA Algorithm Validation

This module provides comprehensive performance analysis tools for evaluating
IAA algorithms against theoretical predictions and comparing with classical methods.
Includes detection probability, localization accuracy, resolution analysis, and
failure mode characterization.
"""

import numpy as np
from typing import List, Tuple, Optional, Dict, Union
from scipy import stats
from scipy.optimize import minimize_scalar


def compute_detection_probability(detected_angles: np.ndarray,
                                 true_angles: np.ndarray,
                                 tolerance: float = 0.05) -> float:
    """
    Compute detection probability for target localization.

    Parameters
    ----------
    detected_angles : ndarray
        Array of detected target angles (radians)
    true_angles : ndarray
        Array of true target angles (radians)
    tolerance : float, default=0.05
        Angular tolerance for successful detection (radians)

    Returns
    -------
    detection_prob : float
        Detection probability [0, 1]
    """
    if len(detected_angles) != len(true_angles):
        return 0.0

    if len(true_angles) == 0:
        return 1.0 if len(detected_angles) == 0 else 0.0

    # Find optimal assignment using Hungarian algorithm approximation
    n_targets = len(true_angles)
    detected_sorted = np.sort(detected_angles)
    true_sorted = np.sort(true_angles)

    # Simple assignment: match sorted arrays
    errors = np.abs(detected_sorted - true_sorted)
    successful_detections = np.sum(errors <= tolerance)

    return successful_detections / n_targets


def compute_localization_error(detected_angles: np.ndarray,
                              true_angles: np.ndarray) -> float:
    """
    Compute root mean square localization error.

    Parameters
    ----------
    detected_angles : ndarray
        Detected target angles (radians)
    true_angles : ndarray
        True target angles (radians)

    Returns
    -------
    rmse : float
        Root mean square error in radians
    """
    if len(detected_angles) != len(true_angles):
        return np.inf

    if len(true_angles) == 0:
        return 0.0 if len(detected_angles) == 0 else np.inf

    # Optimal assignment for error computation
    detected_sorted = np.sort(detected_angles)
    true_sorted = np.sort(true_angles)

    errors = detected_sorted - true_sorted
    rmse = np.sqrt(np.mean(errors**2))

    return rmse


def compute_detection_metrics(result_spectrum: np.ndarray,
                             angle_grid: np.ndarray,
                             true_angles: np.ndarray,
                             threshold_db: float = 6.0) -> Dict[str, float]:
    """
    Comprehensive detection performance metrics.

    Parameters
    ----------
    result_spectrum : ndarray
        Power spectrum from IAA algorithm
    angle_grid : ndarray
        Angular grid corresponding to spectrum
    true_angles : ndarray
        True target angles for comparison
    threshold_db : float, default=6.0
        Detection threshold above noise floor (dB)

    Returns
    -------
    metrics : dict
        Dictionary containing various detection metrics
    """
    # Convert to dB
    spectrum_db = 10 * np.log10(np.maximum(result_spectrum, 1e-12))

    # Estimate noise floor
    noise_floor = np.percentile(spectrum_db, 75)
    threshold = noise_floor + threshold_db

    # Find peaks
    peaks = []
    for i in range(1, len(spectrum_db) - 1):
        if (spectrum_db[i] > threshold and
            spectrum_db[i] > spectrum_db[i-1] and
            spectrum_db[i] > spectrum_db[i+1]):
            peaks.append(i)

    detected_angles = angle_grid[peaks] if peaks else np.array([])

    # Compute metrics
    n_detections = len(detected_angles)
    n_true_targets = len(true_angles)

    detection_prob = compute_detection_probability(detected_angles, true_angles)
    localization_rmse = compute_localization_error(detected_angles, true_angles)

    # False alarm rate
    if n_detections > n_true_targets:
        false_alarms = n_detections - n_true_targets
        far = false_alarms / len(spectrum_db)  # Normalized by grid size
    else:
        far = 0.0

    # Missed detection rate
    mdr = 1.0 - detection_prob

    metrics = {
        'detection_probability': detection_prob,
        'localization_rmse': localization_rmse,
        'false_alarm_rate': far,
        'missed_detection_rate': mdr,
        'n_detections': n_detections,
        'n_true_targets': n_true_targets,
        'peak_snr_db': np.max(spectrum_db) - noise_floor,
        'dynamic_range_db': np.max(spectrum_db) - np.min(spectrum_db)
    }

    return metrics


def compute_resolution_performance(angle_separations: np.ndarray,
                                  detection_probabilities: np.ndarray,
                                  threshold: float = 0.9) -> Dict[str, float]:
    """
    Analyze resolution performance from separation vs detection probability.

    Parameters
    ----------
    angle_separations : ndarray
        Target angular separations tested (radians)
    detection_probabilities : ndarray
        Detection probabilities for each separation
    threshold : float, default=0.9
        Detection probability threshold for resolution limit

    Returns
    -------
    resolution_metrics : dict
        Resolution performance metrics
    """
    # Find resolution limit
    valid_indices = np.where(detection_probabilities >= threshold)[0]

    if len(valid_indices) > 0:
        resolution_limit = angle_separations[valid_indices[0]]
    else:
        resolution_limit = np.inf

    # Convert to beamwidths (approximate)
    beamwidth_factor = 16  # Typical array size for normalization
    resolution_limit_bw = resolution_limit * beamwidth_factor / 0.88

    # Additional metrics
    rayleigh_limit = 0.88 / beamwidth_factor  # Rayleigh resolution limit
    super_resolution_factor = rayleigh_limit / resolution_limit if resolution_limit > 0 else 0

    resolution_metrics = {
        'resolution_limit_rad': resolution_limit,
        'resolution_limit_beamwidths': resolution_limit_bw,
        'rayleigh_limit_rad': rayleigh_limit,
        'super_resolution_factor': super_resolution_factor,
        'achieved_90_percent': len(valid_indices) > 0
    }

    return resolution_metrics


def compute_snr_threshold(snr_range: np.ndarray,
                         detection_probabilities: np.ndarray,
                         threshold: float = 0.9) -> float:
    """
    Compute SNR threshold where detection probability exceeds threshold.

    Parameters
    ----------
    snr_range : ndarray
        SNR values tested (dB)
    detection_probabilities : ndarray
        Detection probabilities for each SNR
    threshold : float, default=0.9
        Detection probability threshold

    Returns
    -------
    snr_threshold : float
        SNR threshold in dB
    """
    valid_indices = np.where(np.array(detection_probabilities) >= threshold)[0]

    if len(valid_indices) > 0:
        return float(snr_range[valid_indices[0]])
    else:
        return float(snr_range[-1])  # Return max SNR if threshold never reached


class StatisticalValidator:
    """
    Comprehensive statistical validation framework for IAA algorithm performance.

    Provides Monte Carlo testing, confidence intervals, statistical significance
    testing, and robust performance assessment with proper statistical rigor.
    """

    def __init__(self, confidence_level: float = 0.95, min_trials: int = 100):
        """
        Initialize statistical validator.

        Parameters
        ----------
        confidence_level : float, default=0.95
            Statistical confidence level for confidence intervals
        min_trials : int, default=100
            Minimum number of Monte Carlo trials for statistical validity
        """
        self.confidence_level = confidence_level
        self.min_trials = min_trials
        self.alpha = 1.0 - confidence_level

    def monte_carlo_performance_assessment(self,
                                         algorithm_func,
                                         test_scenarios: List[Dict],
                                         n_trials: int = 200) -> Dict[str, Dict]:
        """
        Comprehensive Monte Carlo performance assessment with statistical rigor.

        Parameters
        ----------
        algorithm_func : callable
            Function that takes scenario parameters and returns detection results
        test_scenarios : list of dict
            List of test scenarios with parameters
        n_trials : int, default=200
            Number of Monte Carlo trials per scenario

        Returns
        -------
        results : dict
            Statistical assessment results with confidence intervals
        """
        if n_trials < self.min_trials:
            raise ValueError(f"n_trials ({n_trials}) must be >= min_trials ({self.min_trials})")

        results = {}

        for i, scenario in enumerate(test_scenarios):
            scenario_name = scenario.get('name', f'scenario_{i}')
            print(f"Evaluating {scenario_name} with {n_trials} trials...")

            # Collect performance metrics over trials
            trial_results = []

            for trial in range(n_trials):
                np.random.seed(trial + hash(scenario_name) % 10000)  # Reproducible yet varied

                try:
                    result = algorithm_func(scenario)
                    trial_results.append(result)
                except Exception as e:
                    print(f"Trial {trial} failed: {e}")
                    continue

            if len(trial_results) == 0:
                results[scenario_name] = {'status': 'failed', 'error': 'All trials failed'}
                continue

            # Statistical analysis of results
            scenario_stats = self._compute_scenario_statistics(trial_results, scenario_name)
            results[scenario_name] = scenario_stats

        return results

    def _compute_scenario_statistics(self, trial_results: List[Dict], scenario_name: str) -> Dict:
        """Compute comprehensive statistics for a test scenario."""
        n_trials = len(trial_results)

        # Extract key metrics
        detection_probs = [r.get('detection_probability', 0.0) for r in trial_results]
        rmse_values = [r.get('localization_rmse', np.inf) for r in trial_results if np.isfinite(r.get('localization_rmse', np.inf))]
        convergence_rates = [1.0 if r.get('converged', False) else 0.0 for r in trial_results]
        n_iterations = [r.get('n_iterations', 0) for r in trial_results]

        # Compute statistics with confidence intervals
        stats = {
            'scenario': scenario_name,
            'n_trials': n_trials,
            'n_successful': len([r for r in trial_results if r.get('detection_probability', 0) > 0]),

            # Detection probability statistics
            'detection_probability': {
                'mean': np.mean(detection_probs),
                'std': np.std(detection_probs),
                'median': np.median(detection_probs),
                'ci_lower': np.percentile(detection_probs, 100 * self.alpha/2),
                'ci_upper': np.percentile(detection_probs, 100 * (1 - self.alpha/2)),
                'min': np.min(detection_probs),
                'max': np.max(detection_probs)
            },

            # Localization accuracy statistics (finite values only)
            'localization_rmse': self._compute_metric_stats(rmse_values) if rmse_values else None,

            # Convergence statistics
            'convergence_rate': {
                'rate': np.mean(convergence_rates),
                'ci_lower': self._binomial_ci_lower(np.sum(convergence_rates), n_trials),
                'ci_upper': self._binomial_ci_upper(np.sum(convergence_rates), n_trials),
                'n_converged': int(np.sum(convergence_rates))
            },

            # Iteration statistics
            'iterations': self._compute_metric_stats(n_iterations),

            # Overall assessment
            'performance_grade': self._assign_performance_grade(detection_probs, convergence_rates)
        }

        return stats

    def _compute_metric_stats(self, values: List[float]) -> Dict:
        """Compute statistics for a metric with confidence intervals."""
        if not values:
            return None

        values = np.array(values)
        return {
            'mean': np.mean(values),
            'std': np.std(values),
            'median': np.median(values),
            'ci_lower': np.percentile(values, 100 * self.alpha/2),
            'ci_upper': np.percentile(values, 100 * (1 - self.alpha/2)),
            'min': np.min(values),
            'max': np.max(values)
        }

    def _binomial_ci_lower(self, successes: int, trials: int) -> float:
        """Compute lower bound of binomial confidence interval."""
        if successes == 0:
            return 0.0
        return stats.beta.ppf(self.alpha/2, successes, trials - successes + 1)

    def _binomial_ci_upper(self, successes: int, trials: int) -> float:
        """Compute upper bound of binomial confidence interval."""
        if successes == trials:
            return 1.0
        return stats.beta.ppf(1 - self.alpha/2, successes + 1, trials - successes)

    def _assign_performance_grade(self, detection_probs: List[float], convergence_rates: List[float]) -> str:
        """Assign overall performance grade based on statistical criteria."""
        mean_detection = np.mean(detection_probs)
        mean_convergence = np.mean(convergence_rates)

        if mean_detection >= 0.9 and mean_convergence >= 0.95:
            return 'A'  # Excellent
        elif mean_detection >= 0.7 and mean_convergence >= 0.8:
            return 'B'  # Good
        elif mean_detection >= 0.5 and mean_convergence >= 0.6:
            return 'C'  # Acceptable
        elif mean_detection >= 0.2 and mean_convergence >= 0.3:
            return 'D'  # Poor but functional
        else:
            return 'F'  # Failing

    def statistical_significance_test(self,
                                    algorithm_results: Dict,
                                    baseline_results: Dict,
                                    metric: str = 'detection_probability') -> Dict:
        """
        Test statistical significance of performance difference vs baseline.

        Parameters
        ----------
        algorithm_results : dict
            Results from algorithm under test
        baseline_results : dict
            Results from baseline method
        metric : str, default='detection_probability'
            Metric to compare

        Returns
        -------
        test_results : dict
            Statistical test results including p-value and significance
        """
        if metric not in algorithm_results or metric not in baseline_results:
            return {'error': f'Metric {metric} not found in results'}

        alg_data = algorithm_results[metric]
        base_data = baseline_results[metric]

        # Extract mean values and confidence intervals
        alg_mean = alg_data['mean']
        base_mean = base_data['mean']

        # Compute effect size
        pooled_std = np.sqrt((alg_data['std']**2 + base_data['std']**2) / 2)
        effect_size = (alg_mean - base_mean) / pooled_std if pooled_std > 0 else 0

        # Statistical test (assuming normality for large samples)
        n_alg = algorithm_results.get('n_trials', 100)
        n_base = baseline_results.get('n_trials', 100)

        se_diff = pooled_std * np.sqrt(1/n_alg + 1/n_base)
        t_stat = (alg_mean - base_mean) / se_diff if se_diff > 0 else 0

        # Degrees of freedom (Welch's approximation)
        df = (alg_data['std']**2/n_alg + base_data['std']**2/n_base)**2 / \
             ((alg_data['std']**2/n_alg)**2/(n_alg-1) + (base_data['std']**2/n_base)**2/(n_base-1))

        # Two-tailed p-value
        p_value = 2 * (1 - stats.t.cdf(np.abs(t_stat), df))

        # Significance determination
        is_significant = p_value < self.alpha

        return {
            'metric': metric,
            'algorithm_mean': alg_mean,
            'baseline_mean': base_mean,
            'difference': alg_mean - base_mean,
            'effect_size': effect_size,
            't_statistic': t_stat,
            'p_value': p_value,
            'is_significant': is_significant,
            'confidence_level': self.confidence_level,
            'interpretation': self._interpret_significance(p_value, effect_size, alg_mean > base_mean)
        }

    def _interpret_significance(self, p_value: float, effect_size: float, algorithm_better: bool) -> str:
        """Interpret statistical significance results."""
        direction = "better" if algorithm_better else "worse"

        if p_value < 0.001:
            significance = "highly significant"
        elif p_value < 0.01:
            significance = "significant"
        elif p_value < 0.05:
            significance = "marginally significant"
        else:
            significance = "not significant"

        if abs(effect_size) > 0.8:
            magnitude = "large"
        elif abs(effect_size) > 0.5:
            magnitude = "medium"
        elif abs(effect_size) > 0.2:
            magnitude = "small"
        else:
            magnitude = "negligible"

        return f"Algorithm performs {direction} than baseline ({significance}, {magnitude} effect size)"

    def generate_validation_report(self, results: Dict[str, Dict]) -> str:
        """Generate comprehensive validation report."""
        report_lines = [
            "IAA ALGORITHM STATISTICAL VALIDATION REPORT",
            "=" * 50,
            f"Confidence Level: {self.confidence_level*100:.1f}%",
            f"Total Scenarios: {len(results)}",
            ""
        ]

        for scenario_name, scenario_results in results.items():
            if 'error' in scenario_results:
                report_lines.extend([
                    f"SCENARIO: {scenario_name}",
                    f"Status: FAILED - {scenario_results['error']}",
                    ""
                ])
                continue

            det_prob = scenario_results['detection_probability']
            conv_rate = scenario_results['convergence_rate']
            grade = scenario_results['performance_grade']

            report_lines.extend([
                f"SCENARIO: {scenario_name}",
                f"Performance Grade: {grade}",
                f"Trials: {scenario_results['n_trials']}",
                "",
                f"Detection Probability: {det_prob['mean']:.3f} ± {det_prob['std']:.3f}",
                f"  95% CI: [{det_prob['ci_lower']:.3f}, {det_prob['ci_upper']:.3f}]",
                f"  Range: [{det_prob['min']:.3f}, {det_prob['max']:.3f}]",
                "",
                f"Convergence Rate: {conv_rate['rate']:.3f}",
                f"  95% CI: [{conv_rate['ci_lower']:.3f}, {conv_rate['ci_upper']:.3f}]",
                f"  Converged: {conv_rate['n_converged']}/{scenario_results['n_trials']}",
                "",
                "-" * 40,
                ""
            ])

        return "\n".join(report_lines)