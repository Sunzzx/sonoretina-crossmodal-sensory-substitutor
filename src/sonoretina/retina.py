"""
Retinal Receptive Field and Biological Ganglion Cell Encoder.
Implements photoreceptor logarithmic/Naka-Rushton contrast compression,
Difference-of-Gaussians (DoG) spatial center-surround receptive fields,
rectified ON/OFF ganglion pathways, and magnocellular motion detection.
"""

from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np
from scipy.ndimage import gaussian_filter


@dataclass
class RetinalConfig:
    """Configuration for Retinal Processing."""
    sigma_center: float = 1.2
    sigma_surround: float = 3.6
    photoreceptor_semi_sat: float = 0.25
    photoreceptor_n: float = 1.0
    contrast_gain: float = 2.5
    motion_decay: float = 0.7
    spatial_resolution: Tuple[int, int] = (64, 64)  # (H, W)


@dataclass
class RetinalFrame:
    """Output representation of retinal ganglion processing."""
    on_pathway: np.ndarray        # Rectified ON-center ganglion responses [H, W]
    off_pathway: np.ndarray       # Rectified OFF-center ganglion responses [H, W]
    motion_pathway: np.ndarray    # Magnocellular motion activation [H, W]
    composite_retina: np.ndarray  # Salience-weighted composite activation [H, W]


class RetinalEncoder:
    """
    Biological Retinal Preprocessing Engine.
    Simulates outer-retinal horizontal-cell lateral inhibition via DoG
    and bipolar/ganglion cell ON/OFF receptive field separation.
    """

    def __init__(self, config: Optional[RetinalConfig] = None):
        self.config = config or RetinalConfig()
        self.prev_frame: Optional[np.ndarray] = None
        self.motion_state: Optional[np.ndarray] = None

    def reset(self):
        """Resets internal temporal motion states."""
        self.prev_frame = None
        self.motion_state = None

    def photoreceptor_transduction(self, luminance: np.ndarray) -> np.ndarray:
        """
        Applies Naka-Rushton non-linear contrast compression:
        R = I^n / (I^n + sigma^n)
        Simulates photoreceptor adaptation across 6 orders of magnitude.
        """
        I = np.clip(luminance, 0.0, 1.0)
        n = self.config.photoreceptor_n
        sigma_n = self.config.photoreceptor_semi_sat ** n
        return (I ** n) / (I ** n + sigma_n + 1e-9)

    def difference_of_gaussians(self, signal: np.ndarray) -> np.ndarray:
        """
        Computes Difference-of-Gaussians (DoG) center-surround receptive field:
        DoG(x, y) = G(x, y, sigma_c) - G(x, y, sigma_s)
        Both filters have unit area, ensuring exact zero DC response to flat fields.
        """
        center = gaussian_filter(signal, sigma=self.config.sigma_center, mode='nearest')
        surround = gaussian_filter(signal, sigma=self.config.sigma_surround, mode='nearest')
        dog = center - surround
        return dog * self.config.contrast_gain

    def compute_motion(self, current: np.ndarray) -> np.ndarray:
        """
        Computes magnocellular transient temporal flux:
        Delta_M(t) = |I(t) - I(t-1)| with exponential leaky integration.
        """
        if self.prev_frame is None:
            motion = np.zeros_like(current)
            self.motion_state = motion
        else:
            delta = np.abs(current - self.prev_frame)
            if self.motion_state is None:
                self.motion_state = delta
            else:
                decay = self.config.motion_decay
                self.motion_state = decay * self.motion_state + (1.0 - decay) * delta
            motion = self.motion_state

        self.prev_frame = current.copy()
        return np.clip(motion, 0.0, 1.0)

    def encode(self, frame: np.ndarray) -> RetinalFrame:
        """
        Encodes a 2D grayscale visual frame [H, W] into a RetinalFrame.
        """
        if frame.ndim == 3:
            # Convert RGB to luminance using standard ITU-R BT.601 weights
            frame = 0.299 * frame[:, :, 0] + 0.587 * frame[:, :, 1] + 0.114 * frame[:, :, 2]

        # Normalize input to [0, 1]
        f_min, f_max = float(frame.min()), float(frame.max())
        if f_max > f_min:
            norm_frame = (frame - f_min) / (f_max - f_min)
        else:
            norm_frame = np.zeros_like(frame, dtype=np.float32)

        # 1. Photoreceptor non-linear adaptation
        adapted = self.photoreceptor_transduction(norm_frame)

        # 2. Receptive field center-surround convolution
        dog = self.difference_of_gaussians(adapted)

        # 3. ON and OFF pathway rectification
        # ON-center: activated when stimulus is brighter than surround
        on_pathway = np.clip(dog, 0.0, 1.0)
        # OFF-center: activated when stimulus is darker than surround
        off_pathway = np.clip(-dog, 0.0, 1.0)

        # 4. Magnocellular motion detection
        motion_pathway = self.compute_motion(adapted)

        # 5. Composite retinal salience map
        # Combines ON, OFF, and transient motion signals
        composite = np.clip(on_pathway + 0.5 * off_pathway + 0.5 * motion_pathway, 0.0, 1.0)

        return RetinalFrame(
            on_pathway=on_pathway.astype(np.float32),
            off_pathway=off_pathway.astype(np.float32),
            motion_pathway=motion_pathway.astype(np.float32),
            composite_retina=composite.astype(np.float32),
        )
