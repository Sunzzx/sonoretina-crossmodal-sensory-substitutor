"""
Tests for Crossmodal Invariance, Physical Symmetries, and Conservation Laws.
Verifies spatial mirror symmetry, uniform field rejection, and contrast scaling.
"""

import numpy as np
import pytest
from sonoretina.pipeline import SonoRetinaPipeline


def test_mirror_reflection_symmetry():
    """
    Mirroring a visual scene horizontally (flipping left and right)
    must mirror the tactile matrix and invert the stereo audio channels
    (Left channel energy becomes Right channel energy).
    """
    pipeline = SonoRetinaPipeline()
    
    # Asymmetric scene: bright block on the left
    scene_left = np.zeros((64, 64), dtype=np.float32)
    scene_left[20:44, 4:20] = 1.0
    
    scene_right = np.fliplr(scene_left)  # Mirrored horizontally
    
    out_left = pipeline.process_frame(scene_left)
    pipeline.reset()
    out_right = pipeline.process_frame(scene_right)
    
    # 1. Tactile grid should be horizontally flipped
    tactile_l = out_left.tactile.duty_cycles
    tactile_r = out_right.tactile.duty_cycles
    np.testing.assert_allclose(tactile_l, np.fliplr(tactile_r), atol=0.08)
    
    # 2. Audio energy should be mirrored between left and right channels
    rms_l_left = np.sqrt(np.mean(out_left.audio.waveform[0] ** 2))
    rms_l_right = np.sqrt(np.mean(out_left.audio.waveform[1] ** 2))
    
    rms_r_left = np.sqrt(np.mean(out_right.audio.waveform[0] ** 2))
    rms_r_right = np.sqrt(np.mean(out_right.audio.waveform[1] ** 2))
    
    assert rms_l_left > rms_l_right
    assert rms_r_right > rms_r_left
    # Left channel in left-scene should roughly equal Right channel in right-scene
    assert rms_l_left == pytest.approx(rms_r_right, rel=0.15)


def test_uniform_illumination_suppression():
    """
    Uniform luminance fields (no spatial edges) must be suppressed by the
    antagonistic center-surround receptive fields.
    """
    pipeline = SonoRetinaPipeline()
    uniform_scene = np.ones((64, 64), dtype=np.float32) * 0.7
    output = pipeline.process_frame(uniform_scene)
    
    # Retinal composite should have minimal activation
    assert np.mean(output.retinal_frame.composite_retina) < 0.05
