"""
SonoRetina End-to-End Crossmodal Pipeline.
Coordinates high-throughput biological retinal preprocessing with synchronous
tonotopic binaural audio rendering and 2D vibrotactile somatosensory transduction.
"""

from dataclasses import dataclass, field
import time
from typing import Any, Dict, Optional, Tuple
import numpy as np

from .retina import RetinalEncoder, RetinalConfig, RetinalFrame
from .tonotopic import TonotopicSynthesizer, TonotopicConfig, AudioSignal
from .tactile import TactileTransducer, TactileConfig, TactilePattern


@dataclass
class PipelineConfig:
    """Unified configuration for the full crossmodal sensory substitution engine."""
    retinal: RetinalConfig = field(default_factory=RetinalConfig)
    tonotopic: TonotopicConfig = field(default_factory=TonotopicConfig)
    tactile: TactileConfig = field(default_factory=TactileConfig)


@dataclass
class SensoryOutput:
    """Synchronous dual-modal output for the sensory substitution headset."""
    retinal_frame: RetinalFrame
    audio: AudioSignal
    tactile: TactilePattern
    metrics: Dict[str, Any]


class SonoRetinaPipeline:
    """
    Production Crossmodal Sensory Substitution Engine.
    Maps visual frames and depth sensor feeds into simultaneous acoustic
    tonotopy and tactile mechanoreceptor arrays with sub-30ms execution latencies.
    """

    def __init__(self, config: Optional[PipelineConfig] = None):
        self.config = config or PipelineConfig()
        self.retina = RetinalEncoder(self.config.retinal)
        self.tonotopic = TonotopicSynthesizer(self.config.tonotopic)
        self.tactile = TactileTransducer(self.config.tactile)
        self.frame_count = 0

    def reset(self):
        """Resets internal temporal tracking states."""
        self.retina.reset()
        self.frame_count = 0

    def process_frame(
        self,
        image: np.ndarray,
        depth_map: Optional[np.ndarray] = None,
    ) -> SensoryOutput:
        """
        Transforms an optical image [H, W] (or RGB [H, W, 3]) and optional depth map [H, W]
        into tonotopic audio signals and 2D vibrotactile activation patterns.
        """
        t_start = time.perf_counter()

        if image is None or image.size == 0:
            raise ValueError("Input image must be a non-empty numpy array.")

        if depth_map is not None:
            if depth_map.shape[:2] != image.shape[:2]:
                raise ValueError(
                    f"Depth map dimensions {depth_map.shape[:2]} must match image dimensions {image.shape[:2]}."
                )

        # 1. Biological Retinal Ganglion Filtering
        retinal_frame = self.retina.encode(image)

        # 2. Tonotopic Cochlear Binaural Audio Synthesis
        audio_signal = self.tonotopic.synthesize(
            retinal_matrix=retinal_frame.composite_retina,
            depth_map=depth_map,
        )

        # 3. Somatosensory Mechanoreceptor Transduction
        tactile_pattern = self.tactile.transduce(
            retinal_frame=retinal_frame,
            depth_map=depth_map,
        )

        elapsed_sec = time.perf_counter() - t_start
        latency_ms = elapsed_sec * 1000.0
        self.frame_count += 1

        # Calculate performance and energy metrics
        rms_left = float(np.sqrt(np.mean(audio_signal.waveform[0] ** 2)))
        rms_right = float(np.sqrt(np.mean(audio_signal.waveform[1] ** 2)))
        audio_rms_db = 20.0 * np.log10(max(rms_left + rms_right, 1e-6))
        tactile_active_ratio = float(np.mean(tactile_pattern.duty_cycles > 0.05))

        metrics = {
            "frame_id": self.frame_count,
            "latency_ms": round(latency_ms, 2),
            "estimated_fps": round(1.0 / max(elapsed_sec, 1e-5), 1),
            "audio_rms_db": round(audio_rms_db, 2),
            "tactile_active_ratio": round(tactile_active_ratio, 3),
            "audio_samples": audio_signal.waveform.shape[1],
            "tactile_grid": (self.config.tactile.grid_rows, self.config.tactile.grid_cols),
        }

        return SensoryOutput(
            retinal_frame=retinal_frame,
            audio=audio_signal,
            tactile=tactile_pattern,
            metrics=metrics,
        )
