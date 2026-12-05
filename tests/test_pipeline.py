"""
Tests for End-to-End SonoRetina Pipeline.
Verifies full optical-to-audio-tactile execution, multi-channel handling,
performance benchmarks, and error handling.
"""

import numpy as np
import pytest
from sonoretina.pipeline import SonoRetinaPipeline, PipelineConfig, SensoryOutput


def test_pipeline_grayscale_execution():
    pipeline = SonoRetinaPipeline()
    frame = np.random.RandomState(42).uniform(0.0, 1.0, (64, 64)).astype(np.float32)
    output = pipeline.process_frame(frame)
    
    assert isinstance(output, SensoryOutput)
    assert output.audio.waveform.shape[0] == 2  # Stereo
    assert output.tactile.duty_cycles.shape == (16, 16)
    assert output.metrics["frame_id"] == 1
    assert output.metrics["latency_ms"] > 0


def test_pipeline_rgb_execution():
    pipeline = SonoRetinaPipeline()
    rgb_frame = np.zeros((64, 64, 3), dtype=np.float32)
    rgb_frame[:, :, 0] = 0.8  # Red channel
    rgb_frame[:, :, 1] = 0.2  # Green channel
    output = pipeline.process_frame(rgb_frame)
    
    assert output.retinal_frame.composite_retina.shape == (64, 64)
    assert output.audio.waveform.shape[0] == 2


def test_pipeline_with_depth_map():
    pipeline = SonoRetinaPipeline()
    frame = np.ones((64, 64), dtype=np.float32) * 0.5
    depth = np.linspace(0.1, 0.9, 64 * 64).reshape((64, 64)).astype(np.float32)
    output = pipeline.process_frame(frame, depth_map=depth)
    
    assert output.tactile.pressure_map.shape == (16, 16)
    assert output.audio.waveform.shape[0] == 2


def test_pipeline_invalid_inputs():
    pipeline = SonoRetinaPipeline()
    with pytest.raises(ValueError, match="non-empty"):
        pipeline.process_frame(np.array([]))
        
    with pytest.raises(ValueError, match="must match"):
        img = np.ones((64, 64), dtype=np.float32)
        depth = np.ones((32, 32), dtype=np.float32)
        pipeline.process_frame(img, depth_map=depth)
