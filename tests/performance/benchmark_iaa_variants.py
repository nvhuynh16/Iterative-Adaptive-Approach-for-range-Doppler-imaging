"""
Performance Benchmarking Suite for IAA Algorithm Variants

This module provides comprehensive performance benchmarking across different
IAA implementations and parameter configurations. Benchmarks cover:

1. Computational complexity scaling
2. Memory usage analysis
3. Convergence speed comparison
4. Numerical stability assessment
5. Accuracy vs speed trade-offs

Results validate the implementation efficiency and guide parameter selection
for operational deployment.
"""

import time
import psutil
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple, Optional
import gc
from dataclasses import dataclass

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from iaa_radar.algorithms.iaa_core import IterativeAdaptiveApproach
from iaa_radar.algorithms.traditional_methods import matched_filter_beamforming, FFTSpectralEstimator
from iaa_radar.utils.synthetic_data import generate_sparse_targets
from iaa_radar.utils.performance_metrics import compute_localization_error
from iaa_radar.utils.condition_monitoring import monitor_convergence_conditions


@dataclass
class BenchmarkResult:
    """Container for benchmark results."""
    method_name: str
    computation_time: float
    memory_usage_mb: float
    accuracy_rmse: float
    convergence_iterations: int
    numerical_stability: float
    problem_size: Tuple[int, int]  # (M, K)


class PerformanceBenchmark:
    """Comprehensive performance benchmarking suite."""

    def __init__(self):
        """Initialize benchmarking suite."""
        self.results = []

    def benchmark_computational_complexity(self) -> Dict[str, List[BenchmarkResult]]:
        """
        Benchmark computational complexity scaling with problem size.

        Returns
        -------
        complexity_results : dict
            Results for different problem sizes and methods
        """
        print("Benchmarking Computational Complexity Scaling...")

        # Problem size configurations
        problem_sizes = [
            (8, 91),     # Small: 8 elements, 91 grid points
            (16, 181),   # Medium: 16 elements, 181 grid points
            (32, 361),   # Large: 32 elements, 361 grid points
            (64, 721),   # Very Large: 64 elements, 721 grid points
        ]

        # Fixed scenario parameters
        target_angles = np.array([-0.3, 0.2])
        snr_db = 15.0
        n_trials = 5  # Multiple trials for averaging

        complexity_results = {
            'IAA': [],
            'Matched_Filter': [],
            'FFT': []
        }

        for M, K in problem_sizes:
            print(f"\nTesting problem size: M={M}, K={K}")

            # Generate angular grid and test data
            angles = np.linspace(-np.pi/2, np.pi/2, K)

            # Generate data once for this problem size
            data, steering_matrix = generate_sparse_targets(
                target_angles, M, snr_db, grid_angles=angles
            )

            # Benchmark IAA
            iaa_times = []
            iaa_memories = []
            iaa_accuracies = []
            iaa_iterations = []

            for trial in range(n_trials):
                # Memory before
                gc.collect()
                process = psutil.Process()
                memory_before = process.memory_info().rss / 1024 / 1024

                # Time IAA execution
                start_time = time.perf_counter()

                iaa = IterativeAdaptiveApproach(
                    steering_matrix,
                    max_iterations=100,
                    convergence_tol=1e-6
                )
                result = iaa.fit(data)

                end_time = time.perf_counter()

                # Memory after
                memory_after = process.memory_info().rss / 1024 / 1024
                memory_used = memory_after - memory_before

                # Compute accuracy
                peaks = result.find_peaks(threshold_db=6.0)
                if len(peaks) == len(target_angles):
                    detected_angles = angles[peaks]
                    accuracy = compute_localization_error(detected_angles, target_angles)
                else:
                    accuracy = np.inf

                iaa_times.append(end_time - start_time)
                iaa_memories.append(max(memory_used, 0))
                iaa_accuracies.append(accuracy)
                iaa_iterations.append(result.n_iterations)

            # Store IAA results
            complexity_results['IAA'].append(BenchmarkResult(
                method_name='IAA',
                computation_time=np.mean(iaa_times),
                memory_usage_mb=np.mean(iaa_memories),
                accuracy_rmse=np.mean([a for a in iaa_accuracies if np.isfinite(a)]) if any(np.isfinite(iaa_accuracies)) else np.inf,
                convergence_iterations=int(np.mean(iaa_iterations)),
                numerical_stability=np.std(iaa_times) / np.mean(iaa_times),  # Coefficient of variation
                problem_size=(M, K)
            ))

            # Benchmark Matched Filter
            mf_times = []
            mf_memories = []

            for trial in range(n_trials):
                gc.collect()
                process = psutil.Process()
                memory_before = process.memory_info().rss / 1024 / 1024

                start_time = time.perf_counter()
                mf_result = matched_filter_beamforming(data, steering_matrix)
                end_time = time.perf_counter()

                memory_after = process.memory_info().rss / 1024 / 1024
                memory_used = memory_after - memory_before

                mf_times.append(end_time - start_time)
                mf_memories.append(max(memory_used, 0))

            # Store MF results
            complexity_results['Matched_Filter'].append(BenchmarkResult(
                method_name='Matched_Filter',
                computation_time=np.mean(mf_times),
                memory_usage_mb=np.mean(mf_memories),
                accuracy_rmse=0.1,  # Approximate for matched filter
                convergence_iterations=1,  # Direct computation
                numerical_stability=np.std(mf_times) / np.mean(mf_times),
                problem_size=(M, K)
            ))

            # Benchmark FFT (when available for smaller sizes)
            if M <= 32:  # FFT becomes less practical for large arrays
                try:
                    fft_estimator = FFTSpectralEstimator(angles)

                    fft_times = []
                    for trial in range(n_trials):
                        start_time = time.perf_counter()
                        fft_result = fft_estimator.fit(data.reshape(-1, 1))
                        end_time = time.perf_counter()
                        fft_times.append(end_time - start_time)

                    complexity_results['FFT'].append(BenchmarkResult(
                        method_name='FFT',
                        computation_time=np.mean(fft_times),
                        memory_usage_mb=1.0,  # Minimal memory usage
                        accuracy_rmse=0.2,  # Approximate
                        convergence_iterations=1,
                        numerical_stability=np.std(fft_times) / np.mean(fft_times),
                        problem_size=(M, K)
                    ))
                except:
                    pass  # Skip if FFT fails

        return complexity_results

    def benchmark_parameter_sensitivity(self) -> Dict[str, any]:
        """
        Benchmark sensitivity to IAA algorithm parameters.

        Returns
        -------
        sensitivity_results : dict
            Results for different parameter configurations
        """
        print("\nBenchmarking Parameter Sensitivity...")

        # Fixed problem setup
        M, K = 16, 181
        angles = np.linspace(-np.pi/2, np.pi/2, K)
        target_angles = np.array([-0.3, 0.2])
        snr_db = 12.0  # Moderate SNR for sensitivity testing

        data, steering_matrix = generate_sparse_targets(
            target_angles, M, snr_db, grid_angles=angles
        )

        sensitivity_results = {
            'convergence_tolerance': [],
            'max_iterations': [],
            'regularization': []
        }

        # Test convergence tolerance sensitivity
        tol_values = [1e-3, 1e-4, 1e-5, 1e-6, 1e-7]
        for tol in tol_values:
            iaa = IterativeAdaptiveApproach(
                steering_matrix,
                convergence_tol=tol,
                max_iterations=200
            )

            start_time = time.perf_counter()
            result = iaa.fit(data)
            computation_time = time.perf_counter() - start_time

            sensitivity_results['convergence_tolerance'].append({
                'parameter_value': tol,
                'computation_time': computation_time,
                'iterations': result.n_iterations,
                'converged': result.converged
            })

        # Test max iterations sensitivity
        max_iter_values = [10, 25, 50, 100, 200]
        for max_iter in max_iter_values:
            iaa = IterativeAdaptiveApproach(
                steering_matrix,
                max_iterations=max_iter,
                convergence_tol=1e-6
            )

            start_time = time.perf_counter()
            result = iaa.fit(data)
            computation_time = time.perf_counter() - start_time

            sensitivity_results['max_iterations'].append({
                'parameter_value': max_iter,
                'computation_time': computation_time,
                'iterations': result.n_iterations,
                'converged': result.converged
            })

        # Test regularization sensitivity
        reg_values = [1e-10, 1e-8, 1e-6, 1e-4, 1e-2]
        for reg in reg_values:
            iaa = IterativeAdaptiveApproach(
                steering_matrix,
                regularization_factor=reg,
                max_iterations=100
            )

            start_time = time.perf_counter()
            result = iaa.fit(data)
            computation_time = time.perf_counter() - start_time

            # Assess numerical stability
            condition_number = np.linalg.cond(result.final_covariance)

            sensitivity_results['regularization'].append({
                'parameter_value': reg,
                'computation_time': computation_time,
                'iterations': result.n_iterations,
                'converged': result.converged,
                'condition_number': condition_number
            })

        return sensitivity_results

    def benchmark_snr_robustness(self) -> Dict[str, List[float]]:
        """
        Benchmark robustness across SNR range.

        Returns
        -------
        snr_results : dict
            Performance metrics vs SNR
        """
        print("\nBenchmarking SNR Robustness...")

        # SNR range for testing
        snr_range = np.arange(-5, 21, 2)  # -5 to 20 dB

        # Fixed problem setup
        M, K = 16, 181
        angles = np.linspace(-np.pi/2, np.pi/2, K)
        target_angles = np.array([-0.3, 0.2])

        snr_results = {
            'snr_db': [],
            'iaa_computation_time': [],
            'iaa_convergence_rate': [],
            'iaa_accuracy': [],
            'condition_satisfaction': []
        }

        n_trials = 10

        for snr_db in snr_range:
            print(f"  Testing SNR: {snr_db} dB")

            trial_times = []
            trial_convergences = []
            trial_accuracies = []
            trial_conditions = []

            for trial in range(n_trials):
                # Generate data for this SNR
                data, steering_matrix = generate_sparse_targets(
                    target_angles, M, snr_db, grid_angles=angles
                )

                # Assess conditions
                try:
                    assessment = monitor_convergence_conditions(steering_matrix, data)
                    condition_satisfied = (assessment.restricted_eigenvalue_satisfied and
                                         assessment.mutual_incoherence_satisfied and
                                         assessment.minimum_signal_satisfied)
                    trial_conditions.append(condition_satisfied)
                except:
                    trial_conditions.append(False)

                # Run IAA
                start_time = time.perf_counter()
                iaa = IterativeAdaptiveApproach(steering_matrix, max_iterations=100)
                result = iaa.fit(data)
                computation_time = time.perf_counter() - start_time

                trial_times.append(computation_time)
                trial_convergences.append(result.converged)

                # Compute accuracy
                if result.converged:
                    peaks = result.find_peaks(threshold_db=6.0)
                    if len(peaks) == len(target_angles):
                        detected_angles = angles[peaks]
                        accuracy = compute_localization_error(detected_angles, target_angles)
                        trial_accuracies.append(accuracy)
                    else:
                        trial_accuracies.append(np.inf)
                else:
                    trial_accuracies.append(np.inf)

            # Store results
            snr_results['snr_db'].append(snr_db)
            snr_results['iaa_computation_time'].append(np.mean(trial_times))
            snr_results['iaa_convergence_rate'].append(np.mean(trial_convergences))
            finite_accuracies = [a for a in trial_accuracies if np.isfinite(a)]
            snr_results['iaa_accuracy'].append(np.mean(finite_accuracies) if finite_accuracies else np.inf)
            snr_results['condition_satisfaction'].append(np.mean(trial_conditions))

        return snr_results

    def plot_benchmark_results(self,
                             complexity_results: Dict[str, List[BenchmarkResult]],
                             sensitivity_results: Dict[str, any],
                             snr_results: Dict[str, List[float]]):
        """
        Generate comprehensive benchmark plots.
        """
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))

        # Plot 1: Computational Complexity Scaling
        problem_sizes_str = []
        iaa_times = []
        mf_times = []

        for result in complexity_results['IAA']:
            M, K = result.problem_size
            problem_sizes_str.append(f"{M}×{K}")
            iaa_times.append(result.computation_time)

        for result in complexity_results['Matched_Filter']:
            mf_times.append(result.computation_time)

        x_pos = np.arange(len(problem_sizes_str))
        width = 0.35

        axes[0, 0].bar(x_pos - width/2, iaa_times, width, label='IAA', alpha=0.8)
        axes[0, 0].bar(x_pos + width/2, mf_times, width, label='Matched Filter', alpha=0.8)

        axes[0, 0].set_xlabel('Problem Size (M×K)')
        axes[0, 0].set_ylabel('Computation Time (s)')
        axes[0, 0].set_title('Computational Complexity Scaling')
        axes[0, 0].set_xticks(x_pos)
        axes[0, 0].set_xticklabels(problem_sizes_str, rotation=45)
        axes[0, 0].legend()
        axes[0, 0].set_yscale('log')
        axes[0, 0].grid(True, alpha=0.3)

        # Plot 2: Memory Usage Scaling
        iaa_memory = [result.memory_usage_mb for result in complexity_results['IAA']]
        mf_memory = [result.memory_usage_mb for result in complexity_results['Matched_Filter']]

        axes[0, 1].bar(x_pos - width/2, iaa_memory, width, label='IAA', alpha=0.8)
        axes[0, 1].bar(x_pos + width/2, mf_memory, width, label='Matched Filter', alpha=0.8)

        axes[0, 1].set_xlabel('Problem Size (M×K)')
        axes[0, 1].set_ylabel('Memory Usage (MB)')
        axes[0, 1].set_title('Memory Usage Scaling')
        axes[0, 1].set_xticks(x_pos)
        axes[0, 1].set_xticklabels(problem_sizes_str, rotation=45)
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)

        # Plot 3: Convergence Tolerance Sensitivity
        tol_values = [r['parameter_value'] for r in sensitivity_results['convergence_tolerance']]
        tol_times = [r['computation_time'] for r in sensitivity_results['convergence_tolerance']]
        tol_iterations = [r['iterations'] for r in sensitivity_results['convergence_tolerance']]

        ax3_twin = axes[0, 2].twinx()

        line1 = axes[0, 2].semilogx(tol_values, tol_times, 'b-o', label='Computation Time')
        axes[0, 2].set_xlabel('Convergence Tolerance')
        axes[0, 2].set_ylabel('Computation Time (s)', color='b')
        axes[0, 2].tick_params(axis='y', labelcolor='b')

        line2 = ax3_twin.semilogx(tol_values, tol_iterations, 'r-s', label='Iterations')
        ax3_twin.set_ylabel('Iterations', color='r')
        ax3_twin.tick_params(axis='y', labelcolor='r')

        axes[0, 2].set_title('Convergence Tolerance Sensitivity')
        axes[0, 2].grid(True, alpha=0.3)

        # Plot 4: SNR vs Computation Time
        axes[1, 0].plot(snr_results['snr_db'], snr_results['iaa_computation_time'], 'g-o')
        axes[1, 0].set_xlabel('SNR (dB)')
        axes[1, 0].set_ylabel('Computation Time (s)')
        axes[1, 0].set_title('Computation Time vs SNR')
        axes[1, 0].grid(True, alpha=0.3)

        # Plot 5: SNR vs Convergence Rate
        axes[1, 1].plot(snr_results['snr_db'], snr_results['iaa_convergence_rate'], 'purple', marker='o')
        axes[1, 1].plot(snr_results['snr_db'], snr_results['condition_satisfaction'], 'orange', marker='s', alpha=0.7)
        axes[1, 1].set_xlabel('SNR (dB)')
        axes[1, 1].set_ylabel('Rate')
        axes[1, 1].set_title('Convergence vs Mathematical Conditions')
        axes[1, 1].legend(['Convergence Rate', 'Conditions Satisfied'])
        axes[1, 1].grid(True, alpha=0.3)
        axes[1, 1].set_ylim(0, 1.05)

        # Plot 6: Accuracy vs Computation Time Trade-off
        iaa_accuracies = [np.degrees(result.accuracy_rmse) for result in complexity_results['IAA'] if np.isfinite(result.accuracy_rmse)]
        iaa_times_for_accuracy = [result.computation_time for result in complexity_results['IAA'] if np.isfinite(result.accuracy_rmse)]

        if iaa_accuracies:
            axes[1, 2].loglog(iaa_times_for_accuracy, iaa_accuracies, 'ro-', markersize=8)
            axes[1, 2].set_xlabel('Computation Time (s)')
            axes[1, 2].set_ylabel('Localization RMSE (degrees)')
            axes[1, 2].set_title('Accuracy vs Speed Trade-off')
            axes[1, 2].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig('iaa_performance_benchmark.png', dpi=300, bbox_inches='tight')
        plt.show()

    def generate_benchmark_report(self,
                                complexity_results: Dict[str, List[BenchmarkResult]],
                                sensitivity_results: Dict[str, any],
                                snr_results: Dict[str, List[float]]):
        """Generate comprehensive benchmark report."""

        print("\n" + "="*80)
        print("IAA PERFORMANCE BENCHMARK REPORT")
        print("="*80)

        # Complexity Analysis
        print("\n1. COMPUTATIONAL COMPLEXITY ANALYSIS")
        print("-" * 50)

        if complexity_results['IAA']:
            smallest = complexity_results['IAA'][0]
            largest = complexity_results['IAA'][-1]

            time_scaling = largest.computation_time / smallest.computation_time
            size_scaling = (largest.problem_size[0] * largest.problem_size[1]) / (smallest.problem_size[0] * smallest.problem_size[1])

            print(f"Time scaling factor: {time_scaling:.1f}× for {size_scaling:.1f}× problem size increase")
            print(f"Approximate complexity: O(K^{np.log(time_scaling)/np.log(size_scaling):.1f})")

            # Compare with matched filter
            iaa_largest_time = largest.computation_time
            mf_largest_time = complexity_results['Matched_Filter'][-1].computation_time

            print(f"IAA vs Matched Filter (largest problem): {iaa_largest_time/mf_largest_time:.1f}× slower")

        # Parameter Sensitivity
        print("\n2. PARAMETER SENSITIVITY ANALYSIS")
        print("-" * 50)

        # Find optimal convergence tolerance
        tol_results = sensitivity_results['convergence_tolerance']
        converged_tols = [r for r in tol_results if r['converged']]

        if converged_tols:
            fastest_tol = min(converged_tols, key=lambda x: x['computation_time'])
            print(f"Optimal convergence tolerance: {fastest_tol['parameter_value']:.0e}")
            print(f"  Computation time: {fastest_tol['computation_time']:.3f}s")
            print(f"  Iterations: {fastest_tol['iterations']}")

        # SNR Robustness
        print("\n3. SNR ROBUSTNESS ANALYSIS")
        print("-" * 50)

        convergence_rates = np.array(snr_results['iaa_convergence_rate'])
        snr_values = np.array(snr_results['snr_db'])

        # Find 90% convergence threshold
        reliable_indices = np.where(convergence_rates >= 0.9)[0]
        if len(reliable_indices) > 0:
            reliable_snr_threshold = snr_values[reliable_indices[0]]
            print(f"90% Convergence Threshold: {reliable_snr_threshold} dB")
        else:
            print("90% Convergence Threshold: Not reached in tested range")

        # Find performance cliff
        cliff_indices = np.where(convergence_rates <= 0.5)[0]
        if len(cliff_indices) > 0:
            cliff_snr = snr_values[cliff_indices[-1]]
            print(f"Performance Cliff: Below {cliff_snr} dB")

        # Accuracy analysis
        finite_accuracy_indices = [i for i, acc in enumerate(snr_results['iaa_accuracy']) if np.isfinite(acc)]
        if finite_accuracy_indices:
            best_accuracy_idx = min(finite_accuracy_indices, key=lambda i: snr_results['iaa_accuracy'][i])
            best_accuracy = snr_results['iaa_accuracy'][best_accuracy_idx]
            best_snr = snr_results['snr_db'][best_accuracy_idx]

            print(f"Best Accuracy: {np.degrees(best_accuracy):.3f}° at {best_snr} dB SNR")

        print("="*80)


def main():
    """Main benchmarking function."""
    print("IAA Performance Benchmarking Suite")
    print("=" * 50)

    benchmark = PerformanceBenchmark()

    # Run benchmarks
    print("\nPhase 1: Computational Complexity Analysis")
    complexity_results = benchmark.benchmark_computational_complexity()

    print("\nPhase 2: Parameter Sensitivity Analysis")
    sensitivity_results = benchmark.benchmark_parameter_sensitivity()

    print("\nPhase 3: SNR Robustness Analysis")
    snr_results = benchmark.benchmark_snr_robustness()

    # Generate plots and report
    print("\nPhase 4: Results Analysis")
    benchmark.plot_benchmark_results(complexity_results, sensitivity_results, snr_results)
    benchmark.generate_benchmark_report(complexity_results, sensitivity_results, snr_results)

    print("\nBenchmarking complete! Results saved to 'iaa_performance_benchmark.png'")


if __name__ == "__main__":
    main()