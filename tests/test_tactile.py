"""
Tests for Vibrotactile Somatosensory Mechanoreceptor Transducer.
Verifies 2D actuator matrix mapping, foveal magnification, biological
firing rates (Merkel SA-I, Meissner RA-I, Pacinian PC), and refractory periods.
"""

import numpy as np
import pytest
from sonoretina.retina import RetinalEncoder
from sonoretina.tactile import TactileTransducer, TactileConfig, TactilePattern


def test_tactile_foveal_mask():
    transducer = TactileTransducer(TactileConfig(grid_rows=16, grid_cols=16))
    mask = transducer.fovea_mask
    assert mask.shape == (16, 16)
    # Center (8, 8) must be higher than corners (0, 0)
    assert mask[8, 8] > mask[0, 0]
    assert mask[8, 8] == pytest.approx(1.6, rel=0.1)


def test_mechanoreceptor_rate_bounds():
    encoder = RetinalEncoder()
    transducer = TactileTransducer()
    
    # Full brightness stimulus
    full_stim = np.ones((64, 64), dtype=np.float32)
    full_stim[20:44, 20:44] = 0.0  # create contrast edges
    retinal_frame = encoder.encode(full_stim)
    
    pattern = transducer.transduce(retinal_frame)
    assert pattern.pressure_map.shape == (16, 16)
    assert pattern.duty_cycles.shape == (16, 16)
    assert pattern.vibration_frequencies.shape == (16, 16)
    assert np.all(pattern.duty_cycles >= 0.0)
    assert np.all(pattern.duty_cycles <= 1.0)


def test_pacinian_urgent_proximity_alert():
    encoder = RetinalEncoder()
    transducer = TactileTransducer()
    
    img = np.ones((64, 64), dtype=np.float32)
    # Obstacle with depth = 0.05 (extremely close, proximity = 0.95)
    depth = np.ones((64, 64), dtype=np.float32) * 0.05
    retinal_frame = encoder.encode(img)
    
    pattern = transducer.transduce(retinal_frame, depth_map=depth)
    # Must trigger 250 Hz Pacinian alert in areas with tactile activation
    assert np.any(pattern.vibration_frequencies == 250.0)


def test_refractory_period_compliance():
    encoder = RetinalEncoder()
    transducer = TactileTransducer(TactileConfig(window_duration_ms=100.0, refractory_period_ms=2.5))
    
    img = np.ones((64, 64), dtype=np.float32)
    img[20:40, 20:40] = 0.0
    retinal_frame = encoder.encode(img)
    
    pattern = transducer.transduce(retinal_frame)
    # In a 100ms window with 2.5ms refractory period, maximum possible spikes is 100 / 2.5 = 40
    assert np.all(pattern.spike_counts <= 40)
    assert np.all(pattern.spike_counts >= 0)
