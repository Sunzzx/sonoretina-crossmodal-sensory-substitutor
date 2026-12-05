"""
Tests for Tonotopic Audio Synthesizer and Binaural Spatialization.
Verifies Greenwood frequency distribution, Woodworth ITD limits,
ILD head-shadow attenuation, stereo channel separation, and WAV generation.
"""

import math
from pathlib import Path
import numpy as np
import pytest
from sonoretina.tonotopic import TonotopicSynthesizer, TonotopicConfig, AudioSignal


def test_greenwood_frequencies_monotonic():
    config = TonotopicConfig(f_min=100.0, f_max=6000.0, n_frequencies=32)
    synth = TonotopicSynthesizer(config)
    freqs = synth.frequencies
    assert len(freqs) == 32
    assert freqs[0] == pytest.approx(100.0, rel=1e-3)
    assert freqs[-1] == pytest.approx(6000.0, rel=1e-3)
    assert np.all(np.diff(freqs) > 0)  # Strictly monotonic


def test_woodworth_itd_bounds():
    synth = TonotopicSynthesizer()
    # At center (theta=0), ITD must be 0
    itd_0, _, _ = synth.compute_binaural_cues(0.0, 1000.0)
    assert itd_0 == pytest.approx(0.0, abs=1e-6)

    # At +90 degrees (pi/2), ITD is maximum human ITD (~0.66 ms)
    itd_max, _, _ = synth.compute_binaural_cues(math.pi / 2, 1000.0)
    assert 0.0005 < itd_max < 0.0008

    # At -90 degrees, ITD is negative
    itd_min, _, _ = synth.compute_binaural_cues(-math.pi / 2, 1000.0)
    assert itd_min == pytest.approx(-itd_max, rel=1e-3)


def test_ild_head_shadow_attenuation():
    synth = TonotopicSynthesizer()
    # Sound at right (+azimuth): Left ear is shadowed (attenuated)
    _, g_left, g_right = synth.compute_binaural_cues(math.pi / 4, 3000.0)
    assert g_right > g_left

    # High frequency has greater attenuation than low frequency
    _, g_left_hi, g_right_hi = synth.compute_binaural_cues(math.pi / 4, 4500.0)
    _, g_left_lo, g_right_lo = synth.compute_binaural_cues(math.pi / 4, 300.0)
    assert (g_left_hi / g_right_hi) < (g_left_lo / g_right_lo)


def test_synthesizer_stereo_panning_separation():
    synth = TonotopicSynthesizer(TonotopicConfig(duration_sec=0.2, n_frequencies=16))
    
    # Visual stimulus only on far left
    img_left = np.zeros((16, 16), dtype=np.float32)
    img_left[:, :4] = 1.0
    signal_left = synth.synthesize(img_left)
    
    rms_l = np.sqrt(np.mean(signal_left.waveform[0] ** 2))
    rms_r = np.sqrt(np.mean(signal_left.waveform[1] ** 2))
    assert rms_l > rms_r

    # Output waveform bounds
    assert np.all(np.abs(signal_left.waveform) <= 1.0)
    assert not np.isnan(signal_left.waveform).any()
    assert not np.isinf(signal_left.waveform).any()


def test_wav_export(tmp_path: Path):
    synth = TonotopicSynthesizer(TonotopicConfig(duration_sec=0.1, n_frequencies=8))
    img = np.ones((8, 8), dtype=np.float32) * 0.5
    sig = synth.synthesize(img)
    wav_out = tmp_path / "test_audio.wav"
    saved = sig.to_wav(wav_out)
    assert saved.exists()
    assert saved.stat().st_size > 1000
