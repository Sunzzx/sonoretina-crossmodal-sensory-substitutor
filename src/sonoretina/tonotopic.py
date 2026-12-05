"""
Tonotopic Audio Synthesizer & Binaural Spatialization Engine.
Translates 2D retinal visual elevations to cochlear tonotopic frequencies
and horizontal azimuths to Interaural Time (ITD) and Level (ILD) differences.
Encodes spatial depth into acoustic proximity roughness and amplitude modulation.
"""

from dataclasses import dataclass
import io
import math
from pathlib import Path
from typing import Optional, Tuple, Union
import wave
import numpy as np


@dataclass
class TonotopicConfig:
    """Configuration for tonotopic acoustic rendering."""
    sample_rate: int = 44100
    duration_sec: float = 0.5        # Duration of one horizontal visual scan
    f_min: float = 200.0             # Hz (lowest pitch, bottom of visual field)
    f_max: float = 5000.0            # Hz (highest pitch, top of visual field)
    n_frequencies: int = 64          # Number of discrete tonotopic elevation bands
    head_radius: float = 0.0875      # Meters (standard human head radius r)
    speed_of_sound: float = 343.0    # m/s in dry air at 20°C
    f_shadow: float = 1500.0         # Hz (head-shadow ILD transition frequency)
    azimuth_span_rad: float = math.pi * 0.7  # Total azimuth stereo field span (~126°)
    depth_prominence_weight: float = 0.6     # Gain boost for close obstacles


@dataclass
class AudioSignal:
    """Synthesized binaural stereo soundscape."""
    waveform: np.ndarray       # Stereo audio array [2, N_samples], values in [-1.0, 1.0]
    sample_rate: int
    duration: float
    frequencies: np.ndarray    # Array of tonotopic frequencies [n_frequencies]

    def to_wav(self, file_path: Union[str, Path]) -> Path:
        """Exports the stereo waveform to a standard 16-bit PCM WAV file."""
        p = Path(file_path)
        p.parent.mkdir(parents=True, exist_ok=True)

        # Normalize and clip to prevent digital clipping
        max_val = np.max(np.abs(self.waveform))
        if max_val > 1.0:
            norm_wave = self.waveform / max_val
        else:
            norm_wave = self.waveform

        # Interleave channels: Left, Right, Left, Right...
        # Shape: [N_samples, 2]
        interleaved = np.ascontiguousarray(norm_wave.T)
        int16_samples = np.clip(interleaved * 32767.0, -32768.0, 32767.0).astype(np.int16)

        with wave.open(str(p), 'wb') as wav_file:
            wav_file.setnchannels(2)        # Stereo
            wav_file.setsampwidth(2)        # 16-bit = 2 bytes
            wav_file.setframerate(self.sample_rate)
            wav_file.writeframes(int16_samples.tobytes())

        return p


class TonotopicSynthesizer:
    """
    Mathematical Tonotopic Synthesizer.
    Transforms vertical visual space to logarithmic cochlear frequencies
    and horizontal space to binaural psychoacoustic cues (ITD & ILD).
    """

    def __init__(self, config: Optional[TonotopicConfig] = None):
        self.config = config or TonotopicConfig()
        self.frequencies = self._compute_greenwood_frequencies()

    def _compute_greenwood_frequencies(self) -> np.ndarray:
        """
        Computes Greenwood's cochlear tonotopic mapping function:
        f(x) = A * (10^(a * x) - k)
        Where x is normalized basilar membrane position from 0 (apex) to 1 (base).
        """
        n = self.config.n_frequencies
        x = np.linspace(0.0, 1.0, n)
        ratio = self.config.f_max / self.config.f_min
        freqs = self.config.f_min * (ratio ** x)
        return freqs.astype(np.float32)

    def compute_binaural_cues(self, azimuth_rad: float, frequency: float) -> Tuple[float, float, float]:
        """
        Computes Woodworth spherical head Interaural Time Difference (ITD)
        and head-shadow Interaural Level Difference (ILD).
        """
        r = self.config.head_radius
        c = self.config.speed_of_sound
        theta = float(np.clip(azimuth_rad, -math.pi / 2, math.pi / 2))

        # 1. Woodworth ITD equation:
        # Positive theta means sound is to the RIGHT (arrives earlier at Right ear).
        itd_sec = (r / c) * (theta + math.sin(theta))

        # 2. ILD High-Frequency Head Shadow:
        f_ratio = frequency / self.config.f_shadow
        attenuation = 1.0 / math.sqrt(1.0 + (f_ratio ** 2) * (math.sin(theta) ** 2))

        if theta >= 0.0:
            # Sound on right side: Right ear is ipsilateral, Left ear is shadowed
            gain_right = 1.0
            gain_left = attenuation
        else:
            # Sound on left side: Left ear is ipsilateral, Right ear is shadowed
            gain_left = 1.0
            gain_right = attenuation

        # Panning energy conservation factor
        norm = math.sqrt(gain_left ** 2 + gain_right ** 2) + 1e-9
        gain_left = (gain_left / norm) * math.sqrt(2.0)
        gain_right = (gain_right / norm) * math.sqrt(2.0)

        return itd_sec, gain_left, gain_right

    def synthesize(
        self,
        retinal_matrix: np.ndarray,
        depth_map: Optional[np.ndarray] = None,
    ) -> AudioSignal:
        """
        Synthesizes a stereo soundscape from a retinal image [H, W] and optional depth [H, W].
        """
        sr = self.config.sample_rate
        duration = self.config.duration_sec
        total_samples = int(sr * duration)

        h, w = retinal_matrix.shape
        n_freqs = len(self.frequencies)

        if h != n_freqs:
            row_indices = np.linspace(h - 1, 0, n_freqs).astype(int)
            stimulus = retinal_matrix[row_indices, :]
            if depth_map is not None:
                depth_resampled = depth_map[row_indices, :]
            else:
                depth_resampled = None
        else:
            stimulus = retinal_matrix[::-1, :]
            if depth_map is not None:
                depth_resampled = depth_map[::-1, :]
            else:
                depth_resampled = None

        left_channel = np.zeros(total_samples, dtype=np.float32)
        right_channel = np.zeros(total_samples, dtype=np.float32)

        samples_per_col = total_samples / w
        time_axis = np.arange(total_samples) / sr

        for col in range(w):
            norm_x = (col / max(w - 1, 1)) * 2.0 - 1.0  # [-1.0, 1.0]
            azimuth = norm_x * (self.config.azimuth_span_rad / 2.0)

            t_center_sample = (col + 0.5) * samples_per_col
            t_center_sec = t_center_sample / sr
            sigma_col = samples_per_col * 0.8
            col_dist = (np.arange(total_samples) - t_center_sample) / (sigma_col + 1e-6)
            window = np.exp(-0.5 * (col_dist ** 2))
            active_mask = window > 0.005
            if not np.any(active_mask):
                continue

            sub_t = time_axis[active_mask]
            sub_win = window[active_mask]
            # Relative time centered at column center for phase symmetry
            t_rel = sub_t - t_center_sec

            col_stimulus = stimulus[:, col]
            if not np.any(col_stimulus > 0.01):
                continue

            if depth_resampled is not None:
                col_depth = np.clip(depth_resampled[:, col], 0.0, 1.0)
                proximity = 1.0 - col_depth
                depth_gain = 1.0 + self.config.depth_prominence_weight * proximity
                amplitude_vector = col_stimulus * depth_gain
            else:
                amplitude_vector = col_stimulus

            active_freq_idx = np.where(amplitude_vector > 0.02)[0]
            for f_idx in active_freq_idx:
                freq = float(self.frequencies[f_idx])
                amp = float(amplitude_vector[f_idx])

                itd, g_l, g_r = self.compute_binaural_cues(azimuth, freq)

                # Phase modulation accounting for ITD with centered relative time
                t_left = t_rel - (itd / 2.0)
                t_right = t_rel + (itd / 2.0)

                carrier_left = np.sin(2.0 * math.pi * freq * t_left) * (amp * g_l)
                carrier_right = np.sin(2.0 * math.pi * freq * t_right) * (amp * g_r)

                if depth_resampled is not None and proximity[f_idx] > 0.6:
                    roughness = 0.5 * (1.0 + np.sin(2.0 * math.pi * 40.0 * t_rel))
                    carrier_left *= (0.7 + 0.3 * roughness)
                    carrier_right *= (0.7 + 0.3 * roughness)

                left_channel[active_mask] += (carrier_left * sub_win)
                right_channel[active_mask] += (carrier_right * sub_win)

        peak = max(float(np.max(np.abs(left_channel))), float(np.max(np.abs(right_channel))), 1e-6)
        left_channel = (left_channel / peak) * 0.9
        right_channel = (right_channel / peak) * 0.9

        waveform = np.stack([left_channel, right_channel], axis=0)
        return AudioSignal(
            waveform=waveform,
            sample_rate=sr,
            duration=duration,
            frequencies=self.frequencies,
        )
