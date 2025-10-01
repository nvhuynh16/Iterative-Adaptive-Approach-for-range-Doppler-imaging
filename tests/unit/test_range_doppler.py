"""
Comprehensive unit tests for range-Doppler radar imaging functionality.

Tests cover:
- Range processing and pulse compression
- Doppler processing and FFT operations
- Cross-ambiguity function computation
- Range-Doppler cell mapping and resolution
- Coherent processing intervals
- Matched filtering accuracy

Based on radar signal processing theory and IAA range-Doppler imaging principles.
"""

import unittest
import numpy as np
import numpy.testing as npt
from scipy.signal import correlate, windows
from scipy.fft import fft, fft2, fftshift, fftfreq

# Import our range-Doppler implementation (will be implemented after tests)
try:
    from iaa_radar.imaging.range_doppler import (
        RangeDopplerProcessor,
        PulseCompressor,
        DopplerProcessor,
        CrossAmbiguityFunction,
        CoherentProcessingInterval
    )
except ImportError:
    # Mock classes for test development
    class RangeDopplerProcessor:
        pass
    class PulseCompressor:
        pass
    class DopplerProcessor:
        pass
    class CrossAmbiguityFunction:
        pass
    class CoherentProcessingInterval:
        pass


class TestRangeDopplerProcessor(unittest.TestCase):
    """Test cases for complete range-Doppler processing pipeline."""

    def setUp(self):
        """Set up radar parameters and synthetic data."""
        # Radar parameters
        self.fc = 10e9          # Carrier frequency (10 GHz)
        self.bandwidth = 100e6   # Chirp bandwidth (100 MHz)
        self.pulse_width = 10e-6 # Pulse width (10 µs)
        self.prf = 1000         # Pulse repetition frequency (1 kHz)
        self.fs = 200e6         # Sampling frequency (200 MHz)
        self.c = 3e8           # Speed of light

        # Derived parameters
        self.range_resolution = self.c / (2 * self.bandwidth)
        self.max_range = self.c / (2 * self.prf)
        self.doppler_resolution = self.prf / 64  # Assuming 64 pulses in CPI

        # Number of samples and pulses
        self.N_samples = int(self.fs * self.pulse_width)
        self.N_pulses = 64

        # Target parameters for testing
        self.targets = [
            {'range': 5000.0, 'velocity': 50.0, 'rcs': 10.0},   # 5 km, 50 m/s
            {'range': 12000.0, 'velocity': -30.0, 'rcs': 8.0},  # 12 km, -30 m/s
            {'range': 8500.0, 'velocity': 0.0, 'rcs': 12.0},    # 8.5 km, stationary
        ]

        # Generate test radar data
        self.generate_radar_data()

    def generate_radar_data(self):
        """Generate synthetic radar pulse train with targets."""
        # Time vectors
        t_fast = np.arange(self.N_samples) / self.fs  # Fast time (range)
        t_slow = np.arange(self.N_pulses) / self.prf  # Slow time (Doppler)

        # Generate chirp waveform
        self.chirp_rate = self.bandwidth / self.pulse_width
        self.reference_chirp = np.exp(1j * 2 * np.pi *
                                     (self.fc * t_fast +
                                      0.5 * self.chirp_rate * t_fast**2))

        # Initialize radar data matrix
        self.radar_data = np.zeros((self.N_pulses, self.N_samples), dtype=complex)

        # Add targets
        for target in self.targets:
            # Calculate delays and Doppler shifts
            range_delay = 2 * target['range'] / self.c
            doppler_freq = 2 * target['velocity'] / (self.c / self.fc)

            # Target response in fast time (range)
            range_sample = int(range_delay * self.fs)
            if 0 <= range_sample < self.N_samples - 100:  # Ensure target fits in window

                # RCS amplitude
                target_amplitude = np.sqrt(10**(target['rcs'] / 10))

                # Add target to each pulse with Doppler modulation
                for pulse_idx in range(self.N_pulses):
                    doppler_phase = 2 * np.pi * doppler_freq * t_slow[pulse_idx]

                    # Target echo (delayed and Doppler shifted chirp)
                    target_echo = target_amplitude * np.exp(1j * doppler_phase) * \
                                 self.reference_chirp

                    # Add to radar data with proper delay
                    end_idx = min(self.N_samples, range_sample + len(target_echo))
                    echo_len = end_idx - range_sample

                    self.radar_data[pulse_idx, range_sample:end_idx] += \
                        target_echo[:echo_len]

        # Add noise
        noise_power = 1e-3
        noise = np.sqrt(noise_power / 2) * (
            np.random.randn(self.N_pulses, self.N_samples) +
            1j * np.random.randn(self.N_pulses, self.N_samples)
        )
        self.radar_data += noise

    def test_complete_range_doppler_processing(self):
        """Test complete range-Doppler processing pipeline."""
        processor = RangeDopplerProcessor(
            fc=self.fc,
            bandwidth=self.bandwidth,
            pulse_width=self.pulse_width,
            prf=self.prf,
            fs=self.fs
        )

        # Process radar data
        result = processor.process(self.radar_data, reference_chirp=self.reference_chirp)

        # Verify output dimensions
        expected_shape = (self.N_pulses, self.N_samples)
        self.assertEqual(result.range_doppler_map.shape, expected_shape,
                        "Range-Doppler map has incorrect dimensions")

        # Verify range and Doppler axes
        self.assertEqual(len(result.range_axis), self.N_samples,
                        "Range axis has incorrect length")
        self.assertEqual(len(result.doppler_axis), self.N_pulses,
                        "Doppler axis has incorrect length")

        # Check target detection
        detected_targets = result.detect_targets(threshold_db=10.0)

        self.assertGreaterEqual(len(detected_targets), len(self.targets) - 1,
                               f"Detected {len(detected_targets)} targets, expected {len(self.targets)}")

        # Verify target parameters within tolerance
        for target in self.targets:
            # Find closest detected target
            min_range_error = float('inf')
            min_velocity_error = float('inf')

            for detected in detected_targets:
                range_error = abs(detected['range'] - target['range'])
                velocity_error = abs(detected['velocity'] - target['velocity'])

                if range_error < min_range_error:
                    min_range_error = range_error
                if velocity_error < min_velocity_error:
                    min_velocity_error = velocity_error

            # Check tolerances
            range_tolerance = 3 * self.range_resolution
            velocity_tolerance = 3 * self.doppler_resolution * self.c / (2 * self.fc)

            self.assertLess(min_range_error, range_tolerance,
                           f"Range error {min_range_error:.1f}m exceeds tolerance")
            self.assertLess(min_velocity_error, velocity_tolerance,
                           f"Velocity error {min_velocity_error:.1f}m/s exceeds tolerance")


class TestPulseCompressor(unittest.TestCase):
    """Test cases for pulse compression (range processing)."""

    def setUp(self):
        """Set up pulse compression test parameters."""
        self.fs = 100e6  # 100 MHz sampling
        self.pulse_width = 20e-6  # 20 µs pulse
        self.bandwidth = 50e6  # 50 MHz bandwidth
        self.N_samples = int(self.fs * self.pulse_width)

        # Generate chirp
        t = np.arange(self.N_samples) / self.fs
        self.chirp_rate = self.bandwidth / self.pulse_width
        self.chirp = np.exp(1j * 2 * np.pi * 0.5 * self.chirp_rate * t**2)

    def test_matched_filter_response(self):
        """Test matched filter implementation for pulse compression."""
        compressor = PulseCompressor(reference_waveform=self.chirp)

        # Test with delayed chirp (simulated target)
        delay_samples = 100
        delayed_chirp = np.zeros(len(self.chirp) + delay_samples, dtype=complex)
        delayed_chirp[delay_samples:delay_samples+len(self.chirp)] = self.chirp

        # Apply pulse compression
        compressed = compressor.compress(delayed_chirp)

        # Find peak location
        peak_idx = np.argmax(np.abs(compressed))

        # Peak should be at delay position
        self.assertAlmostEqual(peak_idx, delay_samples, delta=2,
                              msg=f"Peak at {peak_idx}, expected near {delay_samples}")

        # Test compression ratio
        uncompressed_width = len(self.chirp)
        compressed_width = self.measure_pulse_width(compressed, peak_idx)

        compression_ratio = uncompressed_width / compressed_width
        theoretical_ratio = self.bandwidth * self.pulse_width

        self.assertGreater(compression_ratio, theoretical_ratio * 0.8,
                          f"Compression ratio {compression_ratio:.1f} too low")

    def test_range_resolution_measurement(self):
        """Test range resolution measurement from compressed pulse."""
        compressor = PulseCompressor(reference_waveform=self.chirp)

        # Compress reference chirp with itself
        compressed = compressor.compress(self.chirp)

        # Measure -3dB width
        peak_idx = np.argmax(np.abs(compressed))
        peak_power = np.abs(compressed[peak_idx])**2
        half_power = peak_power / 2

        # Find -3dB points
        left_idx = peak_idx
        right_idx = peak_idx

        while left_idx > 0 and np.abs(compressed[left_idx])**2 > half_power:
            left_idx -= 1
        while right_idx < len(compressed)-1 and np.abs(compressed[right_idx])**2 > half_power:
            right_idx += 1

        # Convert to time and then range
        pulse_width_samples = right_idx - left_idx
        pulse_width_time = pulse_width_samples / self.fs
        measured_resolution = (3e8 * pulse_width_time) / 2

        theoretical_resolution = 3e8 / (2 * self.bandwidth)

        self.assertAlmostEqual(measured_resolution, theoretical_resolution,
                              delta=theoretical_resolution * 0.2,
                              msg="Range resolution measurement inaccurate")

    def test_sidelobe_suppression(self):
        """Test sidelobe suppression techniques."""
        # Test with and without windowing
        compressor_rect = PulseCompressor(reference_waveform=self.chirp,
                                         window='rectangular')
        compressor_hamming = PulseCompressor(reference_waveform=self.chirp,
                                            window='hamming')

        compressed_rect = compressor_rect.compress(self.chirp)
        compressed_hamming = compressor_hamming.compress(self.chirp)

        # Measure peak sidelobe levels
        psl_rect = self.measure_peak_sidelobe_level(compressed_rect)
        psl_hamming = self.measure_peak_sidelobe_level(compressed_hamming)

        # Hamming window should have lower sidelobes
        self.assertLess(psl_hamming, psl_rect,
                       "Hamming window should reduce peak sidelobe level")

        # Check theoretical values
        self.assertLess(psl_hamming, -40,  # Hamming typically ~-43 dB
                       "Hamming window PSL too high")

    def measure_pulse_width(self, signal, peak_idx):
        """Measure pulse width at -3dB points."""
        peak_power = np.abs(signal[peak_idx])**2
        half_power = peak_power / 2

        left_idx = peak_idx
        right_idx = peak_idx

        while left_idx > 0 and np.abs(signal[left_idx])**2 > half_power:
            left_idx -= 1
        while right_idx < len(signal)-1 and np.abs(signal[right_idx])**2 > half_power:
            right_idx += 1

        return right_idx - left_idx

    def measure_peak_sidelobe_level(self, signal):
        """Measure peak sidelobe level in dB."""
        power = np.abs(signal)**2
        peak_idx = np.argmax(power)
        peak_power = power[peak_idx]

        # Exclude main lobe (±10% of pulse width)
        exclusion_width = len(signal) // 10
        left_bound = max(0, peak_idx - exclusion_width)
        right_bound = min(len(signal), peak_idx + exclusion_width)

        # Find maximum sidelobe
        sidelobe_power = max(np.max(power[:left_bound]) if left_bound > 0 else 0,
                           np.max(power[right_bound:]) if right_bound < len(signal) else 0)

        return 10 * np.log10(sidelobe_power / peak_power)


class TestDopplerProcessor(unittest.TestCase):
    """Test cases for Doppler processing (slow-time FFT)."""

    def setUp(self):
        """Set up Doppler processing test parameters."""
        self.prf = 2000  # 2 kHz PRF
        self.N_pulses = 128  # Number of pulses in CPI
        self.fc = 10e9  # 10 GHz carrier

        # Doppler parameters
        self.doppler_resolution = self.prf / self.N_pulses
        self.max_doppler = self.prf / 2

    def test_doppler_fft_processing(self):
        """Test basic Doppler FFT processing."""
        processor = DopplerProcessor(prf=self.prf, N_pulses=self.N_pulses)

        # Generate test signal with known Doppler frequency
        doppler_freq = 200.0  # Hz
        velocity = doppler_freq * 3e8 / (2 * self.fc)  # Corresponding velocity

        pulse_indices = np.arange(self.N_pulses)
        test_signal = np.exp(1j * 2 * np.pi * doppler_freq * pulse_indices / self.prf)

        # Process Doppler
        doppler_spectrum = processor.process(test_signal)

        # Find peak in Doppler spectrum
        peak_idx = np.argmax(np.abs(doppler_spectrum))
        doppler_bins = fftfreq(self.N_pulses, 1/self.prf)
        estimated_doppler = doppler_bins[peak_idx]

        # Check accuracy
        self.assertAlmostEqual(estimated_doppler, doppler_freq,
                              delta=self.doppler_resolution,
                              msg="Doppler frequency estimation inaccurate")

    def test_doppler_ambiguity_handling(self):
        """Test handling of Doppler ambiguities."""
        processor = DopplerProcessor(prf=self.prf, N_pulses=self.N_pulses)

        # Test signal with Doppler frequency beyond Nyquist limit
        doppler_freq = 1.5 * self.prf  # Above Nyquist
        expected_aliased_freq = doppler_freq - 2 * self.prf  # Aliased frequency

        pulse_indices = np.arange(self.N_pulses)
        test_signal = np.exp(1j * 2 * np.pi * doppler_freq * pulse_indices / self.prf)

        # Process Doppler
        doppler_spectrum = processor.process(test_signal)

        # Find peak
        peak_idx = np.argmax(np.abs(doppler_spectrum))
        doppler_bins = fftfreq(self.N_pulses, 1/self.prf)
        estimated_doppler = doppler_bins[peak_idx]

        # Should see aliased frequency
        self.assertAlmostEqual(estimated_doppler, expected_aliased_freq,
                              delta=self.doppler_resolution,
                              msg="Doppler aliasing not handled correctly")

    def test_coherent_processing_interval_effects(self):
        """Test effects of different CPI lengths."""
        doppler_freq = 150.0  # Hz

        cpi_lengths = [32, 64, 128, 256]
        resolution_improvements = []

        for N_cpi in cpi_lengths:
            processor = DopplerProcessor(prf=self.prf, N_pulses=N_cpi)

            # Generate test signal
            pulse_indices = np.arange(N_cpi)
            test_signal = np.exp(1j * 2 * np.pi * doppler_freq * pulse_indices / self.prf)

            # Add weak neighboring frequency
            neighbor_freq = doppler_freq + 2*self.prf/N_cpi  # Just above resolution limit
            test_signal += 0.5 * np.exp(1j * 2 * np.pi * neighbor_freq * pulse_indices / self.prf)

            doppler_spectrum = processor.process(test_signal)

            # Measure spectral peaks
            peaks = self.find_spectral_peaks(doppler_spectrum, prominence=0.1)
            resolution_improvements.append(len(peaks))

        # Longer CPI should provide better resolution (more peaks detected)
        self.assertGreaterEqual(resolution_improvements[-1], resolution_improvements[0],
                               "Longer CPI should improve Doppler resolution")

    def find_spectral_peaks(self, spectrum, prominence=0.1):
        """Find peaks in spectrum with given prominence."""
        # Simple peak finding (replace with scipy.signal.find_peaks if available)
        power = np.abs(spectrum)**2
        peaks = []

        for i in range(1, len(power)-1):
            if (power[i] > power[i-1] and power[i] > power[i+1] and
                power[i] > prominence * np.max(power)):
                peaks.append(i)

        return peaks


class TestCrossAmbiguityFunction(unittest.TestCase):
    """Test cases for cross-ambiguity function computation."""

    def setUp(self):
        """Set up cross-ambiguity function test parameters."""
        self.fs = 50e6  # 50 MHz sampling
        self.pulse_width = 10e-6  # 10 µs
        self.bandwidth = 20e6  # 20 MHz
        self.N_samples = int(self.fs * self.pulse_width)

        # Generate reference chirp
        t = np.arange(self.N_samples) / self.fs
        chirp_rate = self.bandwidth / self.pulse_width
        self.reference_chirp = np.exp(1j * 2 * np.pi * 0.5 * chirp_rate * t**2)

    def test_zero_delay_zero_doppler(self):
        """Test cross-ambiguity function at zero delay and Doppler."""
        caf = CrossAmbiguityFunction(reference_signal=self.reference_chirp)

        # Compute CAF with identical signals
        result = caf.compute(self.reference_chirp, delay_range=(-100, 100),
                           doppler_range=(-1000, 1000))

        # Peak should be at (0, 0)
        peak_delay_idx, peak_doppler_idx = np.unravel_index(
            np.argmax(np.abs(result.ambiguity_surface)),
            result.ambiguity_surface.shape
        )

        zero_delay_idx = len(result.delay_axis) // 2
        zero_doppler_idx = len(result.doppler_axis) // 2

        self.assertAlmostEqual(peak_delay_idx, zero_delay_idx, delta=2,
                              msg="CAF peak not at zero delay")
        self.assertAlmostEqual(peak_doppler_idx, zero_doppler_idx, delta=2,
                              msg="CAF peak not at zero Doppler")

    def test_known_delay_doppler_shift(self):
        """Test CAF with known delay and Doppler shift."""
        # Apply known delay and Doppler shift
        delay_samples = 50
        doppler_freq = 500.0  # Hz

        # Create shifted signal
        shifted_signal = np.zeros(len(self.reference_chirp) + delay_samples, dtype=complex)

        # Apply Doppler shift
        t = np.arange(len(self.reference_chirp)) / self.fs
        doppler_shifted = self.reference_chirp * np.exp(1j * 2 * np.pi * doppler_freq * t)

        # Apply delay
        shifted_signal[delay_samples:delay_samples+len(self.reference_chirp)] = doppler_shifted

        # Compute CAF
        caf = CrossAmbiguityFunction(reference_signal=self.reference_chirp)
        result = caf.compute(shifted_signal,
                           delay_range=(-100, 200),
                           doppler_range=(-1000, 1000))

        # Find peak
        peak_delay_idx, peak_doppler_idx = np.unravel_index(
            np.argmax(np.abs(result.ambiguity_surface)),
            result.ambiguity_surface.shape
        )

        estimated_delay = result.delay_axis[peak_delay_idx]
        estimated_doppler = result.doppler_axis[peak_doppler_idx]

        # Convert delay from samples to time
        expected_delay_time = delay_samples / self.fs

        self.assertAlmostEqual(estimated_delay, expected_delay_time,
                              delta=2/self.fs,  # 2 sample tolerance
                              msg="Delay estimation inaccurate")
        self.assertAlmostEqual(estimated_doppler, doppler_freq,
                              delta=100,  # 100 Hz tolerance
                              msg="Doppler estimation inaccurate")

    def test_ambiguity_function_properties(self):
        """Test theoretical properties of ambiguity function."""
        caf = CrossAmbiguityFunction(reference_signal=self.reference_chirp)

        result = caf.compute(self.reference_chirp,
                           delay_range=(-200, 200),
                           doppler_range=(-2000, 2000))

        # Test energy conservation (Parseval's theorem)
        total_energy = np.sum(np.abs(result.ambiguity_surface)**2)
        signal_energy = np.sum(np.abs(self.reference_chirp)**2)**2

        # Should be proportional (exact scaling depends on implementation)
        self.assertAlmostEqual(total_energy / signal_energy, 1.0, delta=0.1,
                              msg="Energy conservation violated")

        # Test symmetry properties for chirp signal
        # Chirp CAF should have characteristic thumbtack shape
        peak_delay_idx, peak_doppler_idx = np.unravel_index(
            np.argmax(np.abs(result.ambiguity_surface)),
            result.ambiguity_surface.shape
        )

        # Check that peak is well-defined (high peak-to-sidelobe ratio)
        peak_power = np.abs(result.ambiguity_surface[peak_delay_idx, peak_doppler_idx])**2
        mean_power = np.mean(np.abs(result.ambiguity_surface)**2)

        peak_to_average_ratio = peak_power / mean_power
        self.assertGreater(peak_to_average_ratio, 100,
                          "Ambiguity function should have sharp peak for chirp")


class TestCoherentProcessingInterval(unittest.TestCase):
    """Test cases for coherent processing interval management."""

    def setUp(self):
        """Set up CPI test parameters."""
        self.prf = 1000  # 1 kHz
        self.target_velocity = 30.0  # 30 m/s
        self.fc = 10e9  # 10 GHz

    def test_cpi_length_optimization(self):
        """Test optimal CPI length selection."""
        cpi_manager = CoherentProcessingInterval(prf=self.prf, carrier_freq=self.fc)

        # Test different target scenarios
        scenarios = [
            {'max_velocity': 50.0, 'desired_resolution': 5.0},
            {'max_velocity': 100.0, 'desired_resolution': 2.0},
            {'max_velocity': 200.0, 'desired_resolution': 10.0}
        ]

        for scenario in scenarios:
            optimal_cpi = cpi_manager.optimize_length(
                max_velocity=scenario['max_velocity'],
                desired_doppler_resolution=scenario['desired_resolution']
            )

            # Check that CPI provides required resolution
            achieved_resolution = self.prf / optimal_cpi.N_pulses
            self.assertLessEqual(achieved_resolution, scenario['desired_resolution'] * 1.1,
                               f"CPI doesn't provide required resolution: "
                               f"{achieved_resolution:.2f} > {scenario['desired_resolution']}")

            # Check maximum unambiguous velocity
            max_doppler = self.prf / 2
            max_velocity = max_doppler * 3e8 / (2 * self.fc)
            self.assertGreaterEqual(max_velocity, scenario['max_velocity'],
                                  f"CPI doesn't handle max velocity: "
                                  f"{max_velocity:.1f} < {scenario['max_velocity']}")

    def test_decorrelation_time_effects(self):
        """Test effects of target decorrelation on CPI selection."""
        cpi_manager = CoherentProcessingInterval(prf=self.prf, carrier_freq=self.fc)

        # Different decorrelation scenarios
        decorr_times = [0.01, 0.05, 0.1, 0.2]  # seconds

        for decorr_time in decorr_times:
            max_cpi_time = decorr_time / 3  # CPI should be < 1/3 decorr time

            optimal_cpi = cpi_manager.optimize_length(
                decorrelation_time=decorr_time,
                desired_doppler_resolution=10.0
            )

            cpi_duration = optimal_cpi.N_pulses / self.prf

            self.assertLessEqual(cpi_duration, max_cpi_time * 1.1,
                               f"CPI too long for decorrelation time: "
                               f"{cpi_duration:.3f}s > {max_cpi_time:.3f}s")

    def test_integration_gain_calculation(self):
        """Test coherent integration gain calculations."""
        cpi_manager = CoherentProcessingInterval(prf=self.prf, carrier_freq=self.fc)

        N_pulses_list = [16, 32, 64, 128]

        for N_pulses in N_pulses_list:
            # Calculate theoretical coherent gain
            theoretical_gain_db = 10 * np.log10(N_pulses)

            # Get CPI configuration
            cpi_config = cpi_manager.create_configuration(N_pulses=N_pulses)
            calculated_gain_db = cpi_config.coherent_gain_db

            self.assertAlmostEqual(calculated_gain_db, theoretical_gain_db,
                                  delta=0.1,
                                  msg=f"Coherent gain calculation incorrect for {N_pulses} pulses")

            # Test non-coherent integration fallback
            if hasattr(cpi_config, 'non_coherent_gain_db'):
                # Non-coherent gain should be less than coherent
                self.assertLess(cpi_config.non_coherent_gain_db,
                               cpi_config.coherent_gain_db,
                               "Non-coherent gain should be less than coherent")


if __name__ == '__main__':
    # Run tests with detailed output
    unittest.main(verbosity=2)