"""
Tests for Retinal Receptive Field Encoder.
Verifies Difference-of-Gaussians zero-sum DC rejection, Naka-Rushton contrast
adaptation monotonicity, ON/OFF pathway rectification, and motion tracking.
"""

import numpy as np
import pytest
from sonoretina.retina import RetinalEncoder, RetinalConfig, RetinalFrame


def test_retinal_config_defaults():
    config = RetinalConfig()
    assert config.sigma_center > 0
    assert config.sigma_surround > config.sigma_center
    assert config.contrast_gain > 0


def test_photoreceptor_transduction_monotonicity():
    encoder = RetinalEncoder()
    lum = np.linspace(0.0, 1.0, 100)
    resp = encoder.photoreceptor_transduction(lum)
    # Response must be monotonically non-decreasing
    diffs = np.diff(resp)
    assert np.all(diffs >= -1e-7)
    assert resp[0] == pytest.approx(0.0, abs=1e-5)
    assert resp[-1] <= 1.0


def test_dog_zero_dc_invariance():
    """A flat, uniform luminance field should yield approximately zero DoG response."""
    encoder = RetinalEncoder()
    flat_field = np.ones((64, 64), dtype=np.float32) * 0.5
    dog = encoder.difference_of_gaussians(flat_field)
    # Response should be near zero everywhere
    assert np.all(np.abs(dog) < 1e-4)


def test_on_off_pathway_rectification():
    """A bright spot on dark background triggers ON pathway; dark spot triggers OFF pathway."""
    encoder = RetinalEncoder()
    
    # Bright spot in center
    bright_spot = np.zeros((64, 64), dtype=np.float32)
    bright_spot[28:36, 28:36] = 1.0
    frame_bright = encoder.encode(bright_spot)
    
    assert frame_bright.on_pathway.shape == (64, 64)
    assert frame_bright.off_pathway.shape == (64, 64)
    # ON pathway should have strong activation in center
    assert np.mean(frame_bright.on_pathway[28:36, 28:36]) > 0.1
    
    # Dark spot on bright background
    encoder.reset()
    dark_spot = np.ones((64, 64), dtype=np.float32)
    dark_spot[28:36, 28:36] = 0.0
    frame_dark = encoder.encode(dark_spot)
    
    # OFF pathway should have strong activation in center
    assert np.mean(frame_dark.off_pathway[28:36, 28:36]) > 0.1


def test_motion_detection_dynamics():
    encoder = RetinalEncoder()
    frame1 = np.zeros((64, 64), dtype=np.float32)
    frame2 = np.zeros((64, 64), dtype=np.float32)
    frame2[:, 32:] = 1.0  # Sudden edge emergence

    out1 = encoder.encode(frame1)
    assert np.all(out1.motion_pathway == 0.0)

    out2 = encoder.encode(frame2)
    # Motion must be detected in the right half
    assert np.mean(out2.motion_pathway[:, 32:]) > 0.1
