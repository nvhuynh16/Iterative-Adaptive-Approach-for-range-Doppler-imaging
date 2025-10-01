"""
Validation and Analysis Module

This module provides validation and performance analysis tools:
- Theoretical validation against known solutions
- Performance analysis across different scenarios
- Cross-validation suites
- Statistical analysis tools
- Convergence analysis

Classes:
    TheoreticalValidator: Validate against theoretical expectations
    PerformanceAnalyzer: Analyze algorithm performance
    CrossValidationSuite: Cross-validation testing
    ConvergenceAnalyzer: Analyze convergence behavior
    NoiseAnalyzer: Analyze noise effects
"""

from .theoretical_validation import TheoreticalValidator, MathematicalPropertyChecker, CrossValidationSuite
from .performance_analysis import SNRPerformanceAnalyzer, ConvergenceAnalyzer, NoiseAnalyzer

__all__ = [
    'TheoreticalValidator',
    'MathematicalPropertyChecker',
    'CrossValidationSuite',
    'SNRPerformanceAnalyzer',
    'ConvergenceAnalyzer',
    'NoiseAnalyzer'
]