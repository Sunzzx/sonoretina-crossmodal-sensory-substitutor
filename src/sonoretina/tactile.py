"""
Vibrotactile Somatosensory Mechanoreceptor Transducer.
Maps visual scenes and depth proximity to 2D haptic actuator arrays (e.g. tongue display unit,
tactile vest, or fingertip array), encoding slow-adapting (SA-I / Merkel) pressure
and rapidly-adapting (RA-I / Meissner & Pacinian) transient vibration waveforms.
"""

from dataclasses import dataclass
import math
from typing import Optional, Tuple
import numpy as np
from scipy.ndimage import zoom
from .retina import RetinalFrame


@dataclass
class TactileConfig:
    """Configuration for tactile somatosensory array transduction."""
    grid_rows: int = 16
    grid_cols: int = 16
    fovea_emphasis: float = 1.6          # Center foveal radial gain boost
    fovea_radius: float = 0.45           # Normalized radius of high-resolution foveal zone
    merkel_base_hz: float = 2.0          # SA-I sustained pressure firing rate (Hz)
    merkel_max_hz: float = 45.0         # SA-I saturation firing rate (Hz)
    meissner_base_hz: float = 15.0       # RA-I transient motion firing rate (Hz)
    meissner_max_hz: float = 120.0       # RA-I maximum flutter rate (Hz)
    pacinian_freq_hz: float = 250.0      # PC high-frequency micro-vibration carrier (Hz)
    window_duration_ms: float = 100.0    # Tactile frame integration temporal window
    refractory_period_ms: float = 2.5    # Absolute biological neural refractory dead-time
    depth_obstacle_gain: float = 1.8     # Proximity gain multiplier for near obstacles


@dataclass
class TactilePattern:
    """Haptic and mechanoreceptor activation pattern across the 2D actuator matrix."""
    pressure_map: np.ndarray          # SA-I sustained pressure grid [grid_rows, grid_cols]
    velocity_map: np.ndarray          # RA-I dynamic transient grid [grid_rows, grid_cols]
    duty_cycles: np.ndarray           # Actuator PWM duty cycles [grid_rows, grid_cols] in [0, 1]
    spike_counts: np.ndarray          # Discharged neural action potentials [grid_rows, grid_cols]
    vibration_frequencies: np.ndarray # Instantaneous carrier frequency [grid_rows, grid_cols] in Hz


class TactileTransducer:
    """
    Translates visual-spatial salience and spatial depth fields into
    biologically accurate mechanoreceptor spike patterns and actuator PWM signals.
    """

    def __init__(self, config: Optional[TactileConfig] = None):
        self.config = config or TactileConfig()
        self.fovea_mask = self._build_foveal_radial_mask()

    def _build_foveal_radial_mask(self) -> np.ndarray:
        """
        Constructs a foveated magnification mask imitating high cortical somatosensory
        magnification in central receptive fields.
        """
        rows, cols = self.config.grid_rows, self.config.grid_cols
        y = np.linspace(-1.0, 1.0, rows)[:, None]
        x = np.linspace(-1.0, 1.0, cols)[None, :]
        dist = np.sqrt(x ** 2 + y ** 2)
        sigma = self.config.fovea_radius
        mask = 1.0 + (self.config.fovea_emphasis - 1.0) * np.exp(-0.5 * (dist / sigma) ** 2)
        return mask.astype(np.float32)

    def _resample(self, matrix: np.ndarray) -> np.ndarray:
        """Resamples arbitrary 2D matrix to [grid_rows, grid_cols]."""
        h, w = matrix.shape
        target_h, target_w = self.config.grid_rows, self.config.grid_cols
        if h == target_h and w == target_w:
            return matrix.copy()
        zoom_factors = (target_h / h, target_w / w)
        return zoom(matrix, zoom_factors, order=1).astype(np.float32)

    def transduce(
        self,
        retinal_frame: RetinalFrame,
        depth_map: Optional[np.ndarray] = None,
    ) -> TactilePattern:
        """
        Converts RetinalFrame and depth map to a TactilePattern.
        """
        # 1. Downsample visual composite and motion to tactile grid resolution
        vis_grid = self._resample(retinal_frame.composite_retina)
        motion_grid = self._resample(retinal_frame.motion_pathway)

        # 2. Resample depth map if present
        if depth_map is not None:
            raw_depth = self._resample(depth_map)
            # Proximity factor: 1.0 is nearest obstacle, 0.0 is horizon
            proximity = np.clip(1.0 - raw_depth, 0.0, 1.0)
            # Near obstacles create intense tactile warning cues
            haptic_stimulus = vis_grid * (1.0 + self.config.depth_obstacle_gain * (proximity ** 1.5))
        else:
            haptic_stimulus = vis_grid
            proximity = np.zeros_like(vis_grid)

        # 3. Apply central foveal cortical magnification
        haptic_foveated = haptic_stimulus * self.fovea_mask
        pressure_map = np.clip(haptic_foveated, 0.0, 1.0)
        velocity_map = np.clip(motion_grid * self.fovea_mask, 0.0, 1.0)

        # 4. Compute biological mechanoreceptor firing rates
        # SA-I (Merkel) static indentation rate:
        # lambda_SA = base + (max - base) * (pressure)^1.2
        merkel_rate = self.config.merkel_base_hz + (
            self.config.merkel_max_hz - self.config.merkel_base_hz
        ) * (pressure_map ** 1.2)

        # RA-I (Meissner) transient velocity rate:
        meissner_rate = self.config.meissner_base_hz + (
            self.config.meissner_max_hz - self.config.meissner_base_hz
        ) * (velocity_map ** 1.0)

        # 5. Combined actuator carrier frequency:
        # Smooth transition from low frequency (static edges) to high frequency (approaching motion)
        vibration_freqs = (
            (1.0 - velocity_map) * merkel_rate + velocity_map * meissner_rate
        )
        # Obstacles within urgent proximity trigger 250 Hz Pacinian alert bursts
        urgent_mask = proximity > 0.75
        vibration_freqs[urgent_mask] = self.config.pacinian_freq_hz

        # 6. Actuator PWM duty cycles for driving micro-haptic linear resonant actuators (LRAs)
        duty_cycles = np.clip(
            0.1 * (pressure_map > 0.05).astype(float) + 0.8 * pressure_map + 0.3 * velocity_map,
            0.0,
            1.0,
        )

        # 7. Action potential discharge count within temporal window (accounting for refractory dead-time)
        # Max possible spikes = T_window / (1 / rate + tau_ref)
        t_win_sec = self.config.window_duration_ms / 1000.0
        tau_ref_sec = self.config.refractory_period_ms / 1000.0

        effective_period = (1.0 / np.maximum(merkel_rate, 1.0)) + tau_ref_sec
        spike_counts = np.floor((t_win_sec / effective_period) * (pressure_map > 0.05)).astype(np.int32)

        return TactilePattern(
            pressure_map=pressure_map.astype(np.float32),
            velocity_map=velocity_map.astype(np.float32),
            duty_cycles=duty_cycles.astype(np.float32),
            spike_counts=spike_counts,
            vibration_frequencies=vibration_freqs.astype(np.float32),
        )
