"""
Range-Doppler Radar Imaging Implementation

This module provides comprehensive range-Doppler processing capabilities for
radar systems, including pulse compression, Doppler processing, and IAA-enhanced
imaging with cross-ambiguity function analysis.

Classes:
    RangeDopplerProcessor: Main range-Doppler processing pipeline
    PulseCompressor: Pulse compression and matched filtering
    DopplerProcessor: Doppler processing and coherent integration
    CrossAmbiguityFunction: Cross-ambiguity function computation
    CoherentProcessingInterval: CPI management and optimization
    RangeDopplerResult: Container for processing results

References:
    [1] Richards, M.A. "Fundamentals of Radar Signal Processing." McGraw-Hill, 2005.
    [2] Mahafza, B.R. "Radar Systems Analysis and Design Using MATLAB." CRC Press, 2013.
    [3] Stoica, P., et al. "Iterative adaptive approaches to MIMO radar imaging."
"""

import numpy as np
import warnings
from typing import Optional, Union, Tuple, Dict, Any, List
from dataclasses import dataclass, field
from scipy.signal import correlate, windows, hilbert, find_peaks
from scipy.fft import fft, fft2, fftshift, fftfreq, ifft
from scipy.interpolate import interp1d
import logging

logger = logging.getLogger(__name__)


@dataclass
class RangeDopplerResult:
    """
    Container for range-Doppler processing results.

    Attributes:
        range_doppler_map : ndarray, shape (N_range, N_doppler)
            Processed range-Doppler map
        range_axis : ndarray
            Range axis values (meters or time)
        doppler_axis : ndarray
            Doppler axis values (Hz or velocity)
        processing_parameters : dict
            Processing parameters used
        detection_list : Optional[List[Dict]]
            Detected targets with parameters
        performance_metrics : Optional[Dict]
            Performance analysis metrics
        computation_time : float
            Total processing time
    """
    range_doppler_map: np.ndarray
    range_axis: np.ndarray
    doppler_axis: np.ndarray
    processing_parameters: Dict[str, Any]
    computation_time: float
    detection_list: Optional[List[Dict[str, Any]]] = None
    performance_metrics: Optional[Dict[str, float]] = None

    def detect_targets(
        self,
        threshold_db: float = 10.0,
        min_separation_range: int = 3,
        min_separation_doppler: int = 2
    ) -> List[Dict[str, Any]]:
        """
        Detect targets in range-Doppler map.

        Parameters
        ----------
        threshold_db : float, default=10.0
            Detection threshold in dB above noise floor
        min_separation_range : int, default=3
            Minimum separation in range bins
        min_separation_doppler : int, default=2
            Minimum separation in Doppler bins

        Returns
        -------
        detections : List[Dict[str, Any]]
            List of detected targets with range, Doppler, and power
        """
        # Convert to dB scale
        power_db = 10 * np.log10(np.abs(self.range_doppler_map)**2 + 1e-12)

        # Estimate noise floor
        noise_floor = np.median(power_db)
        detection_threshold = noise_floor + threshold_db

        # Find local maxima above threshold
        detections = []
        rows, cols = power_db.shape

        for i in range(min_separation_range, rows - min_separation_range):
            for j in range(min_separation_doppler, cols - min_separation_doppler):
                if power_db[i, j] > detection_threshold:
                    # Check local maximum in neighborhood
                    is_peak = True
                    for di in range(-min_separation_range, min_separation_range + 1):
                        for dj in range(-min_separation_doppler, min_separation_doppler + 1):
                            if (di != 0 or dj != 0) and \
                               power_db[i + di, j + dj] >= power_db[i, j]:
                                is_peak = False
                                break
                        if not is_peak:
                            break

                    if is_peak:
                        # Refined peak location using interpolation
                        range_refined, doppler_refined = self._refine_peak_location(
                            power_db, i, j
                        )

                        detection = {
                            'range_bin': i,
                            'doppler_bin': j,
                            'range': self.range_axis[i],
                            'doppler': self.doppler_axis[j],
                            'range_refined': range_refined,
                            'doppler_refined': doppler_refined,
                            'power_db': power_db[i, j],
                            'snr_db': power_db[i, j] - noise_floor
                        }

                        # Add velocity if available
                        if hasattr(self, 'velocity_axis'):
                            detection['velocity'] = self.velocity_axis[j]

                        detections.append(detection)

        self.detection_list = detections
        return detections

    def _refine_peak_location(
        self,
        power_db: np.ndarray,
        peak_i: int,
        peak_j: int
    ) -> Tuple[float, float]:
        """Refine peak location using parabolic interpolation."""
        try:
            # Range direction interpolation
            if 1 <= peak_i < power_db.shape[0] - 1:
                y1, y2, y3 = power_db[peak_i-1, peak_j], power_db[peak_i, peak_j], power_db[peak_i+1, peak_j]
                a = (y1 - 2*y2 + y3) / 2
                if abs(a) > 1e-12:
                    range_offset = -(y3 - y1) / (4 * a)
                    range_refined = self.range_axis[peak_i] + range_offset * (
                        self.range_axis[1] - self.range_axis[0]
                    )
                else:
                    range_refined = self.range_axis[peak_i]
            else:
                range_refined = self.range_axis[peak_i]

            # Doppler direction interpolation
            if 1 <= peak_j < power_db.shape[1] - 1:
                y1, y2, y3 = power_db[peak_i, peak_j-1], power_db[peak_i, peak_j], power_db[peak_i, peak_j+1]
                a = (y1 - 2*y2 + y3) / 2
                if abs(a) > 1e-12:
                    doppler_offset = -(y3 - y1) / (4 * a)
                    doppler_refined = self.doppler_axis[peak_j] + doppler_offset * (
                        self.doppler_axis[1] - self.doppler_axis[0]
                    )
                else:
                    doppler_refined = self.doppler_axis[peak_j]
            else:
                doppler_refined = self.doppler_axis[peak_j]

        except (IndexError, ZeroDivisionError):
            # Fallback to grid values
            range_refined = self.range_axis[peak_i]
            doppler_refined = self.doppler_axis[peak_j]

        return range_refined, doppler_refined


class PulseCompressor:
    """
    Pulse compression implementation for range processing.

    Handles matched filtering, pulse compression, and range resolution
    improvement through various waveform types and windowing techniques.

    Parameters
    ----------
    reference_waveform : ndarray
        Reference waveform for matched filtering
    window : str, default='rectangular'
        Window function: 'rectangular', 'hamming', 'hanning', 'blackman'
    range_weighting : bool, default=False
        Whether to apply range weighting for sidelobe suppression

    Examples
    --------
    >>> # Create chirp reference waveform
    >>> t = np.arange(1000) / 100e6  # 100 MHz sampling
    >>> chirp = np.exp(1j * 2 * np.pi * 25e6 * t**2)  # 50 MHz bandwidth
    >>>
    >>> compressor = PulseCompressor(chirp, window='hamming')
    >>> compressed = compressor.compress(received_signal)
    """

    def __init__(
        self,
        reference_waveform: np.ndarray,
        window: str = 'rectangular',
        range_weighting: bool = False
    ):
        self.reference_waveform = reference_waveform.astype(complex, copy=False)
        self.window = window
        self.range_weighting = range_weighting

        # Apply window to reference waveform
        self.windowed_reference = self._apply_window(self.reference_waveform)

        logger.info(f"Pulse compressor initialized: {len(reference_waveform)} samples, "
                   f"window={window}")

    def compress(self, received_signal: np.ndarray) -> np.ndarray:
        """
        Perform pulse compression via matched filtering.

        Parameters
        ----------
        received_signal : ndarray
            Received signal to be compressed

        Returns
        -------
        compressed_signal : ndarray
            Pulse compressed signal
        """
        # Ensure complex dtype
        signal = received_signal.astype(complex, copy=False)

        # Matched filtering
        # Cross-correlation with time-reversed conjugate reference
        reference_matched = np.conj(self.windowed_reference[::-1])

        if signal.ndim == 1:
            # Single pulse compression
            compressed = correlate(signal, reference_matched, mode='full')
        else:
            # Multiple pulse compression
            compressed = np.zeros(
                (signal.shape[0], signal.shape[1] + len(reference_matched) - 1),
                dtype=complex
            )

            for i in range(signal.shape[0]):
                compressed[i, :] = correlate(signal[i, :], reference_matched, mode='full')

        # Apply range weighting if requested
        if self.range_weighting:
            compressed = self._apply_range_weighting(compressed)

        return compressed

    def _apply_window(self, waveform: np.ndarray) -> np.ndarray:
        """Apply window function to waveform."""
        N = len(waveform)

        if self.window == 'hamming':
            window_func = windows.hamming(N)
        elif self.window == 'hanning':
            window_func = windows.hann(N)
        elif self.window == 'blackman':
            window_func = windows.blackman(N)
        elif self.window == 'rectangular':
            window_func = np.ones(N)
        else:
            logger.warning(f"Unknown window {self.window}, using rectangular")
            window_func = np.ones(N)

        return waveform * window_func

    def _apply_range_weighting(self, signal: np.ndarray) -> np.ndarray:
        """Apply range weighting for further sidelobe suppression."""
        # Simple range weighting (could be more sophisticated)
        if signal.ndim == 1:
            # Apply gentle tapering
            N = len(signal)
            weight = np.ones(N)
            taper_length = N // 10

            # Taper start and end
            weight[:taper_length] = np.linspace(0.1, 1.0, taper_length)
            weight[-taper_length:] = np.linspace(1.0, 0.1, taper_length)

            return signal * weight
        else:
            # Apply to each row
            weighted = np.zeros_like(signal)
            for i in range(signal.shape[0]):
                weighted[i, :] = self._apply_range_weighting(signal[i, :])
            return weighted

    def measure_compression_performance(self) -> Dict[str, float]:
        """
        Measure pulse compression performance metrics.

        Returns
        -------
        metrics : Dict[str, float]
            Performance metrics including compression ratio, ISLR, PSLR
        """
        # Compress reference with itself for analysis
        autocorr = self.compress(self.reference_waveform)

        # Find peak
        peak_idx = np.argmax(np.abs(autocorr))
        peak_power = np.abs(autocorr[peak_idx])**2

        # Measure pulse width at -3dB
        half_power = peak_power / 2
        left_idx = right_idx = peak_idx

        while left_idx > 0 and np.abs(autocorr[left_idx])**2 > half_power:
            left_idx -= 1
        while right_idx < len(autocorr) - 1 and np.abs(autocorr[right_idx])**2 > half_power:
            right_idx += 1

        pulse_width_samples = right_idx - left_idx

        # Compression ratio
        uncompressed_width = len(self.reference_waveform)
        compression_ratio = uncompressed_width / max(pulse_width_samples, 1)

        # Peak Sidelobe Level Ratio (PSLR)
        # Exclude mainlobe region
        mainlobe_exclude = max(10, pulse_width_samples * 2)
        left_bound = max(0, peak_idx - mainlobe_exclude)
        right_bound = min(len(autocorr), peak_idx + mainlobe_exclude)

        sidelobes = np.concatenate([
            autocorr[:left_bound] if left_bound > 0 else [],
            autocorr[right_bound:] if right_bound < len(autocorr) else []
        ])

        if len(sidelobes) > 0:
            max_sidelobe_power = np.max(np.abs(sidelobes)**2)
            pslr_db = 10 * np.log10(max_sidelobe_power / peak_power)
        else:
            pslr_db = -60.0  # Very good if no sidelobes

        # Integrated Sidelobe Level Ratio (ISLR)
        if len(sidelobes) > 0:
            integrated_sidelobe_power = np.sum(np.abs(sidelobes)**2)
            islr_db = 10 * np.log10(integrated_sidelobe_power / peak_power)
        else:
            islr_db = -60.0

        return {
            'compression_ratio': compression_ratio,
            'pulse_width_samples': pulse_width_samples,
            'pslr_db': pslr_db,
            'islr_db': islr_db,
            'peak_power_db': 10 * np.log10(peak_power)
        }


class DopplerProcessor:
    """
    Doppler processing implementation for coherent integration.

    Handles Doppler FFT processing, coherent processing intervals,
    and Doppler resolution enhancement.

    Parameters
    ----------
    prf : float
        Pulse repetition frequency (Hz)
    N_pulses : int
        Number of pulses in coherent processing interval
    window : str, default='hanning'
        Window function for Doppler FFT

    Examples
    --------
    >>> # Process 64 pulses with 1 kHz PRF
    >>> doppler_proc = DopplerProcessor(prf=1000, N_pulses=64)
    >>> doppler_spectrum = doppler_proc.process(pulse_train)
    """

    def __init__(
        self,
        prf: float,
        N_pulses: int,
        window: str = 'hanning'
    ):
        self.prf = prf
        self.N_pulses = N_pulses
        self.window = window

        # Doppler parameters
        self.doppler_resolution = prf / N_pulses
        self.max_unambiguous_doppler = prf / 2

        # Create window function
        self.doppler_window = self._create_doppler_window()

        logger.info(f"Doppler processor initialized: PRF={prf} Hz, {N_pulses} pulses, "
                   f"resolution={self.doppler_resolution:.2f} Hz")

    def process(self, pulse_data: np.ndarray) -> np.ndarray:
        """
        Process Doppler spectrum via FFT.

        Parameters
        ----------
        pulse_data : ndarray, shape (N_pulses,) or (N_range, N_pulses)
            Pulse train data

        Returns
        -------
        doppler_spectrum : ndarray
            Doppler spectrum (same shape as input but FFT'd over pulse dimension)
        """
        # Ensure correct dimensions
        if pulse_data.ndim == 1:
            if len(pulse_data) != self.N_pulses:
                raise ValueError(f"Expected {self.N_pulses} pulses, got {len(pulse_data)}")

            # Apply window and FFT
            windowed_data = pulse_data * self.doppler_window
            doppler_spectrum = fft(windowed_data)

        else:
            if pulse_data.shape[1] != self.N_pulses:
                raise ValueError(f"Expected {self.N_pulses} pulses, got {pulse_data.shape[1]}")

            # Process each range bin
            doppler_spectrum = np.zeros_like(pulse_data, dtype=complex)

            for range_bin in range(pulse_data.shape[0]):
                windowed_data = pulse_data[range_bin, :] * self.doppler_window
                doppler_spectrum[range_bin, :] = fft(windowed_data)

        return doppler_spectrum

    def _create_doppler_window(self) -> np.ndarray:
        """Create Doppler window function."""
        if self.window == 'hanning':
            return windows.hann(self.N_pulses)
        elif self.window == 'hamming':
            return windows.hamming(self.N_pulses)
        elif self.window == 'blackman':
            return windows.blackman(self.N_pulses)
        elif self.window == 'rectangular':
            return np.ones(self.N_pulses)
        else:
            logger.warning(f"Unknown window {self.window}, using Hanning")
            return windows.hann(self.N_pulses)

    def compute_doppler_axis(self, centered: bool = True) -> np.ndarray:
        """
        Compute Doppler frequency axis.

        Parameters
        ----------
        centered : bool, default=True
            Whether to center frequencies around zero

        Returns
        -------
        doppler_axis : ndarray
            Doppler frequency axis in Hz
        """
        freq_axis = fftfreq(self.N_pulses, 1/self.prf)

        if centered:
            return fftshift(freq_axis)
        else:
            return freq_axis

    def doppler_to_velocity(
        self,
        doppler_freq: np.ndarray,
        carrier_frequency: float,
        c: float = 3e8
    ) -> np.ndarray:
        """
        Convert Doppler frequency to radial velocity.

        Parameters
        ----------
        doppler_freq : ndarray
            Doppler frequencies in Hz
        carrier_frequency : float
            Radar carrier frequency in Hz
        c : float, default=3e8
            Speed of light in m/s

        Returns
        -------
        velocity : ndarray
            Radial velocities in m/s
        """
        return doppler_freq * c / (2 * carrier_frequency)


class CrossAmbiguityFunction:
    """
    Cross-ambiguity function computation for range-Doppler analysis.

    The cross-ambiguity function characterizes the radar's ability to
    resolve targets in range and Doppler simultaneously.

    Parameters
    ----------
    reference_signal : ndarray
        Reference signal for ambiguity function
    max_delay_samples : int, default=100
        Maximum delay in samples
    max_doppler_hz : float, default=1000
        Maximum Doppler frequency in Hz
    sample_rate : float, default=1.0
        Signal sample rate in Hz

    Examples
    --------
    >>> caf = CrossAmbiguityFunction(reference_chirp)
    >>> result = caf.compute(received_signal,
    ...                     delay_range=(-50, 50),
    ...                     doppler_range=(-500, 500))
    """

    def __init__(
        self,
        reference_signal: np.ndarray,
        max_delay_samples: int = 100,
        max_doppler_hz: float = 1000,
        sample_rate: float = 1.0
    ):
        self.reference_signal = reference_signal.astype(complex, copy=False)
        self.max_delay_samples = max_delay_samples
        self.max_doppler_hz = max_doppler_hz
        self.sample_rate = sample_rate
        self.N = len(reference_signal)

        logger.info(f"Cross-ambiguity function initialized: {self.N} samples, "
                   f"max_delay={max_delay_samples}, max_doppler={max_doppler_hz} Hz")

    def compute(
        self,
        test_signal: np.ndarray,
        delay_range: Tuple[int, int] = None,
        doppler_range: Tuple[float, float] = None,
        delay_resolution: int = 1,
        doppler_resolution: float = 1.0
    ) -> 'AmbiguityFunctionResult':
        """
        Compute cross-ambiguity function.

        Parameters
        ----------
        test_signal : ndarray
            Test signal to correlate with reference
        delay_range : Tuple[int, int], optional
            Range of delays to compute (samples)
        doppler_range : Tuple[float, float], optional
            Range of Doppler frequencies to compute (Hz)
        delay_resolution : int, default=1
            Delay sampling resolution
        doppler_resolution : float, default=1.0
            Doppler sampling resolution

        Returns
        -------
        result : AmbiguityFunctionResult
            Computed ambiguity function surface
        """
        import time
        start_time = time.time()

        # Set default ranges
        if delay_range is None:
            delay_range = (-self.max_delay_samples, self.max_delay_samples)
        if doppler_range is None:
            doppler_range = (-self.max_doppler_hz, self.max_doppler_hz)

        # Create delay and Doppler axes
        delay_samples = np.arange(
            delay_range[0], delay_range[1] + 1, delay_resolution
        )
        doppler_freqs = np.arange(
            doppler_range[0], doppler_range[1] + doppler_resolution, doppler_resolution
        )

        # Ensure test signal is complex
        test_signal = test_signal.astype(complex, copy=False)

        # Initialize ambiguity surface
        ambiguity_surface = np.zeros((len(delay_samples), len(doppler_freqs)), dtype=complex)

        # Time axis for Doppler shifting
        t = np.arange(len(self.reference_signal)) / self.sample_rate

        for i, delay in enumerate(delay_samples):
            for j, doppler in enumerate(doppler_freqs):
                # Apply Doppler shift to reference
                doppler_shifted_ref = self.reference_signal * np.exp(
                    1j * 2 * np.pi * doppler * t
                )

                # Apply delay to test signal
                if delay >= 0:
                    # Positive delay: shift test signal right
                    if delay < len(test_signal):
                        delayed_test = np.concatenate([
                            np.zeros(delay, dtype=complex),
                            test_signal[:-delay] if delay > 0 else test_signal
                        ])
                    else:
                        delayed_test = np.zeros_like(doppler_shifted_ref)
                else:
                    # Negative delay: shift test signal left
                    abs_delay = abs(delay)
                    if abs_delay < len(test_signal):
                        delayed_test = np.concatenate([
                            test_signal[abs_delay:],
                            np.zeros(abs_delay, dtype=complex)
                        ])
                    else:
                        delayed_test = np.zeros_like(doppler_shifted_ref)

                # Ensure same length
                min_length = min(len(doppler_shifted_ref), len(delayed_test))
                doppler_shifted_ref = doppler_shifted_ref[:min_length]
                delayed_test = delayed_test[:min_length]

                # Compute correlation
                correlation = np.sum(
                    doppler_shifted_ref.conj() * delayed_test
                ) / np.sqrt(np.sum(np.abs(doppler_shifted_ref)**2) *
                           np.sum(np.abs(delayed_test)**2) + 1e-12)

                ambiguity_surface[i, j] = correlation

        computation_time = time.time() - start_time

        return AmbiguityFunctionResult(
            ambiguity_surface=ambiguity_surface,
            delay_axis=delay_samples / self.sample_rate,  # Convert to time
            doppler_axis=doppler_freqs,
            computation_time=computation_time,
            parameters={
                'delay_range_samples': delay_range,
                'doppler_range_hz': doppler_range,
                'sample_rate': self.sample_rate
            }
        )

    def compute_theoretical_resolution(self) -> Dict[str, float]:
        """
        Compute theoretical resolution limits.

        Returns
        -------
        resolution_limits : Dict[str, float]
            Theoretical range and Doppler resolution limits
        """
        # For a chirp signal, resolution is related to bandwidth and duration
        signal_duration = self.N / self.sample_rate

        # Doppler resolution (reciprocal of signal duration)
        doppler_resolution = 1.0 / signal_duration

        # Range resolution (related to signal bandwidth)
        # Estimate bandwidth from signal spectrum
        signal_spectrum = fft(self.reference_signal)
        power_spectrum = np.abs(signal_spectrum)**2

        # Find -3dB bandwidth
        peak_power = np.max(power_spectrum)
        half_power_indices = np.where(power_spectrum >= peak_power / 2)[0]

        if len(half_power_indices) > 1:
            bandwidth_bins = half_power_indices[-1] - half_power_indices[0] + 1
            bandwidth_hz = bandwidth_bins * self.sample_rate / self.N
        else:
            bandwidth_hz = self.sample_rate  # Conservative estimate

        # Range resolution (assuming c = 3e8 m/s)
        range_resolution = 3e8 / (2 * bandwidth_hz)

        return {
            'doppler_resolution_hz': doppler_resolution,
            'range_resolution_m': range_resolution,
            'bandwidth_hz': bandwidth_hz,
            'signal_duration_s': signal_duration
        }


@dataclass
class AmbiguityFunctionResult:
    """Container for cross-ambiguity function results."""
    ambiguity_surface: np.ndarray
    delay_axis: np.ndarray
    doppler_axis: np.ndarray
    computation_time: float
    parameters: Dict[str, Any]

    def find_peak(self) -> Tuple[float, float]:
        """Find peak in ambiguity surface."""
        peak_idx = np.unravel_index(
            np.argmax(np.abs(self.ambiguity_surface)),
            self.ambiguity_surface.shape
        )

        peak_delay = self.delay_axis[peak_idx[0]]
        peak_doppler = self.doppler_axis[peak_idx[1]]

        return peak_delay, peak_doppler


class CoherentProcessingInterval:
    """
    Coherent Processing Interval (CPI) management and optimization.

    Manages the trade-offs between Doppler resolution, integration gain,
    and target decorrelation effects.

    Parameters
    ----------
    prf : float
        Pulse repetition frequency
    carrier_freq : float
        Radar carrier frequency
    max_target_velocity : float, default=100.0
        Maximum expected target velocity (m/s)

    Examples
    --------
    >>> cpi = CoherentProcessingInterval(prf=1000, carrier_freq=10e9)
    >>> optimal_config = cpi.optimize_length(
    ...     desired_doppler_resolution=5.0,
    ...     max_velocity=50.0
    ... )
    """

    def __init__(
        self,
        prf: float,
        carrier_freq: float,
        max_target_velocity: float = 100.0
    ):
        self.prf = prf
        self.carrier_freq = carrier_freq
        self.max_target_velocity = max_target_velocity

        # Wavelength and derived parameters
        self.wavelength = 3e8 / carrier_freq
        self.max_unambiguous_velocity = self.wavelength * prf / 4

        logger.info(f"CPI manager initialized: PRF={prf} Hz, fc={carrier_freq/1e9:.1f} GHz")

    def optimize_length(
        self,
        desired_doppler_resolution: float = None,
        max_velocity: float = None,
        decorrelation_time: float = None,
        integration_gain_db: float = None
    ) -> 'CPIConfiguration':
        """
        Optimize CPI length based on requirements.

        Parameters
        ----------
        desired_doppler_resolution : float, optional
            Desired Doppler resolution (Hz)
        max_velocity : float, optional
            Maximum target velocity (m/s)
        decorrelation_time : float, optional
            Target decorrelation time (seconds)
        integration_gain_db : float, optional
            Desired integration gain (dB)

        Returns
        -------
        config : CPIConfiguration
            Optimal CPI configuration
        """
        constraints = []

        # Doppler resolution constraint
        if desired_doppler_resolution is not None:
            min_N_doppler = int(np.ceil(self.prf / desired_doppler_resolution))
            constraints.append(('doppler_resolution', min_N_doppler))

        # Velocity ambiguity constraint
        if max_velocity is not None:
            if max_velocity > self.max_unambiguous_velocity:
                logger.warning(f"Max velocity {max_velocity} m/s exceeds unambiguous "
                             f"velocity {self.max_unambiguous_velocity:.1f} m/s")

        # Decorrelation time constraint
        if decorrelation_time is not None:
            max_N_decorr = int(decorrelation_time * self.prf)
            constraints.append(('decorrelation', max_N_decorr))

        # Integration gain constraint
        if integration_gain_db is not None:
            min_N_gain = int(10**(integration_gain_db / 10))
            constraints.append(('integration_gain', min_N_gain))

        # Find optimal N_pulses
        if constraints:
            # Take most restrictive constraint
            min_N = max([c[1] for c in constraints if c[0] != 'decorrelation'])
            max_N = min([c[1] for c in constraints if c[0] == 'decorrelation'],
                       default=512)  # Reasonable upper limit

            optimal_N = min(max(min_N, 16), max_N)  # At least 16 pulses
        else:
            optimal_N = 64  # Default value

        return self.create_configuration(optimal_N)

    def create_configuration(self, N_pulses: int) -> 'CPIConfiguration':
        """Create CPI configuration for given number of pulses."""
        cpi_duration = N_pulses / self.prf
        doppler_resolution = self.prf / N_pulses
        coherent_gain_db = 10 * np.log10(N_pulses)

        # Non-coherent gain (for comparison)
        non_coherent_gain_db = 5 * np.log10(N_pulses)  # Approximation

        return CPIConfiguration(
            N_pulses=N_pulses,
            cpi_duration=cpi_duration,
            doppler_resolution=doppler_resolution,
            coherent_gain_db=coherent_gain_db,
            non_coherent_gain_db=non_coherent_gain_db,
            max_unambiguous_velocity=self.max_unambiguous_velocity,
            prf=self.prf
        )


@dataclass
class CPIConfiguration:
    """Configuration for Coherent Processing Interval."""
    N_pulses: int
    cpi_duration: float
    doppler_resolution: float
    coherent_gain_db: float
    non_coherent_gain_db: float
    max_unambiguous_velocity: float
    prf: float


class RangeDopplerProcessor:
    """
    Main range-Doppler processing pipeline.

    Integrates pulse compression, Doppler processing, and optional IAA
    enhancement for comprehensive range-Doppler imaging.

    Parameters
    ----------
    fc : float
        Carrier frequency (Hz)
    bandwidth : float
        Signal bandwidth (Hz)
    pulse_width : float
        Pulse width (seconds)
    prf : float
        Pulse repetition frequency (Hz)
    fs : float
        Sampling frequency (Hz)
    use_iaa : bool, default=False
        Whether to use IAA enhancement

    Examples
    --------
    >>> processor = RangeDopplerProcessor(
    ...     fc=10e9, bandwidth=100e6, pulse_width=10e-6,
    ...     prf=1000, fs=200e6, use_iaa=True
    ... )
    >>> result = processor.process(radar_data, reference_chirp)
    """

    def __init__(
        self,
        fc: float = 10e9,
        bandwidth: float = 100e6,
        pulse_width: float = 10e-6,
        prf: float = 1000,
        fs: float = 200e6,
        use_iaa: bool = False
    ):
        self.fc = fc
        self.bandwidth = bandwidth
        self.pulse_width = pulse_width
        self.prf = prf
        self.fs = fs
        self.use_iaa = use_iaa

        # Derived parameters
        self.range_resolution = 3e8 / (2 * bandwidth)
        self.max_unambiguous_range = 3e8 / (2 * prf)

        # Initialize components (will be created when needed)
        self.pulse_compressor = None
        self.doppler_processor = None

        logger.info(f"Range-Doppler processor initialized: fc={fc/1e9:.1f} GHz, "
                   f"BW={bandwidth/1e6:.1f} MHz, PRF={prf} Hz, IAA={'enabled' if use_iaa else 'disabled'}")

    def process(
        self,
        radar_data: np.ndarray,
        reference_chirp: Optional[np.ndarray] = None
    ) -> RangeDopplerResult:
        """
        Process range-Doppler data.

        Parameters
        ----------
        radar_data : ndarray, shape (N_pulses, N_samples)
            Raw radar pulse data
        reference_chirp : ndarray, optional
            Reference chirp for pulse compression

        Returns
        -------
        result : RangeDopplerResult
            Processed range-Doppler results
        """
        import time
        start_time = time.time()

        if radar_data.ndim != 2:
            raise ValueError("radar_data must be 2D array (pulses x samples)")

        N_pulses, N_samples = radar_data.shape

        # Step 1: Range processing (pulse compression)
        if reference_chirp is not None:
            if self.pulse_compressor is None:
                self.pulse_compressor = PulseCompressor(
                    reference_chirp, window='hamming'
                )

            range_compressed = np.zeros(
                (N_pulses, N_samples + len(reference_chirp) - 1),
                dtype=complex
            )

            for pulse_idx in range(N_pulses):
                range_compressed[pulse_idx, :] = self.pulse_compressor.compress(
                    radar_data[pulse_idx, :]
                )
        else:
            # No pulse compression
            range_compressed = radar_data.astype(complex, copy=False)

        # Step 2: Doppler processing
        if self.doppler_processor is None:
            self.doppler_processor = DopplerProcessor(
                prf=self.prf, N_pulses=N_pulses, window='hanning'
            )

        # Transpose for Doppler processing (range x pulses)
        range_compressed_T = range_compressed.T
        doppler_processed = self.doppler_processor.process(range_compressed_T)

        # Transpose back (pulses x range) for final result
        range_doppler_map = doppler_processed.T

        # Step 3: IAA enhancement (optional)
        if self.use_iaa:
            range_doppler_map = self._apply_iaa_enhancement(range_doppler_map)

        # Create axes
        range_axis = self._create_range_axis(range_compressed.shape[1])
        doppler_axis = self.doppler_processor.compute_doppler_axis()

        computation_time = time.time() - start_time

        # Package results
        result = RangeDopplerResult(
            range_doppler_map=range_doppler_map,
            range_axis=range_axis,
            doppler_axis=doppler_axis,
            processing_parameters={
                'fc': self.fc,
                'bandwidth': self.bandwidth,
                'prf': self.prf,
                'use_iaa': self.use_iaa,
                'N_pulses': N_pulses,
                'N_range_bins': range_compressed.shape[1]
            },
            computation_time=computation_time
        )

        return result

    def _apply_iaa_enhancement(self, range_doppler_map: np.ndarray) -> np.ndarray:
        """Apply IAA enhancement to range-Doppler map."""
        # This is a simplified IAA application
        # In practice, would use the full IAA algorithms from the algorithms module
        from ..algorithms.iaa_sparse import SparseIAA

        enhanced_map = np.zeros_like(range_doppler_map)

        # Apply IAA processing to each range bin
        for range_bin in range(range_doppler_map.shape[1]):
            range_data = range_doppler_map[:, range_bin]

            # Create simple steering vectors for Doppler domain
            doppler_grid = self.doppler_processor.compute_doppler_axis()
            N_doppler = len(doppler_grid)

            # DFT-based steering vectors
            A_doppler = np.exp(1j * 2 * np.pi *
                              np.arange(self.doppler_processor.N_pulses)[:, np.newaxis] *
                              np.arange(N_doppler)[np.newaxis, :] /
                              self.doppler_processor.N_pulses)

            try:
                # Apply sparse IAA
                sparse_iaa = SparseIAA(A_doppler, sparsity_aware=True)
                result = sparse_iaa.fit(range_data[:, np.newaxis])

                if result.converged:
                    enhanced_map[:, range_bin] = result.power_spectrum[:len(range_data)]
                else:
                    enhanced_map[:, range_bin] = np.abs(range_data)

            except Exception as e:
                logger.warning(f"IAA enhancement failed for range bin {range_bin}: {e}")
                enhanced_map[:, range_bin] = np.abs(range_data)

        return enhanced_map

    def _create_range_axis(self, N_range_bins: int) -> np.ndarray:
        """Create range axis in meters."""
        # Range bin spacing
        range_bin_spacing = 3e8 / (2 * self.fs)

        # Range axis
        range_axis = np.arange(N_range_bins) * range_bin_spacing

        return range_axis