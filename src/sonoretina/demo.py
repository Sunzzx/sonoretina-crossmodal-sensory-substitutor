"""
Interactive Terminal Visualizer and Crossmodal Sensory Demo.
Generates synthetic sensory navigation scenes (corridors, obstacles, staircases),
executes the SonoRetina crossmodal substitution pipeline, renders terminal
ANSI displays of retinal receptive fields and 2D haptic tactile grids,
and writes synthesized binaural WAV soundscapes.
"""

import argparse
import math
import os
from pathlib import Path
import sys
import time
from typing import Tuple
import numpy as np

from .pipeline import SonoRetinaPipeline, PipelineConfig


# Unicode density ramp for high-contrast terminal visualization
BLOCK_RAMP = [" ", "░", "▒", "▓", "█"]


def make_corridor_scene(h: int = 64, w: int = 64) -> Tuple[np.ndarray, np.ndarray]:
    """Generates a navigation corridor with walls on sides and open path in center."""
    image = np.zeros((h, w), dtype=np.float32)
    depth = np.ones((h, w), dtype=np.float32) * 0.8  # Far background

    for r in range(h):
        for c in range(w):
            # Wall edges on left (c < 18) and right (c > 46)
            if c < 18 or c > 46:
                # Diagonal wall lines
                wall_line = abs((c - 32) / 32.0)
                image[r, c] = 0.7 + 0.3 * math.sin(r * 0.4)
                depth[r, c] = 0.2 + 0.4 * (1.0 - wall_line)
            else:
                # Open pathway
                image[r, c] = 0.1
                depth[r, c] = 0.9
    return image, depth


def make_obstacle_scene(h: int = 64, w: int = 64) -> Tuple[np.ndarray, np.ndarray]:
    """Generates an immediate centered obstacle (spherical hazard)."""
    image = np.ones((h, w), dtype=np.float32) * 0.15
    depth = np.ones((h, w), dtype=np.float32) * 0.95

    center_r, center_c = h // 2, w // 2
    radius = 16

    for r in range(h):
        for c in range(w):
            dist = math.sqrt((r - center_r) ** 2 + (c - center_c) ** 2)
            if dist <= radius:
                # High contrast foreground
                image[r, c] = 0.95
                # Very close proximity (depth = 0.15)
                depth[r, c] = 0.15 + 0.1 * (dist / radius)
    return image, depth


def make_stairs_scene(h: int = 64, w: int = 64) -> Tuple[np.ndarray, np.ndarray]:
    """Generates ascending staircase steps with horizontal contrast bands."""
    image = np.zeros((h, w), dtype=np.float32)
    depth = np.zeros((h, w), dtype=np.float32)

    n_steps = 6
    step_height = h // n_steps
    for i in range(n_steps):
        r_start = i * step_height
        r_end = (i + 1) * step_height
        # Steps get closer as they descend to the bottom of the field of view
        step_depth = 0.2 + 0.12 * (n_steps - 1 - i)
        step_lum = 0.2 + 0.13 * i
        image[r_start:r_end, :] = step_lum
        depth[r_start:r_end, :] = step_depth
        # Step edge highlight
        image[r_start, :] = 1.0

    return image, depth


def render_ascii_matrix(matrix: np.ndarray, title: str, max_w: int = 32, max_h: int = 16):
    """Renders a 2D float matrix to terminal using ANSI block characters."""
    h, w = matrix.shape
    row_step = max(1, h // max_h)
    col_step = max(1, w // max_w)

    sub = matrix[::row_step, ::col_step]
    print(f"\033[1;36m=== {title} [{matrix.shape[0]}x{matrix.shape[1]}] ===\033[0m")
    for r in range(sub.shape[0]):
        row_chars = []
        for c in range(sub.shape[1]):
            val = float(np.clip(sub[r, c], 0.0, 1.0))
            idx = min(int(val * len(BLOCK_RAMP)), len(BLOCK_RAMP) - 1)
            char = BLOCK_RAMP[idx]
            # Color code by intensity: high = bright green/yellow, low = dark blue
            if val > 0.7:
                colored = f"\033[1;32m{char}\033[0m"
            elif val > 0.35:
                colored = f"\033[33m{char}\033[0m"
            elif val > 0.1:
                colored = f"\033[34m{char}\033[0m"
            else:
                colored = " "
            row_chars.append(colored)
        print("".join(row_chars))
    print()


def render_tactile_grid(grid: np.ndarray, title: str):
    """Renders the 16x16 somatosensory tactile actuator grid."""
    print(f"\033[1;35m=== {title} (16x16 Tactile Actuator Array) ===\033[0m")
    for r in range(grid.shape[0]):
        row_str = []
        for c in range(grid.shape[1]):
            duty = float(grid[r, c])
            if duty > 0.7:
                symbol = "\033[1;31m■\033[0m"  # Urgent high-vibration
            elif duty > 0.35:
                symbol = "\033[1;33m▲\033[0m"  # Medium sensation
            elif duty > 0.08:
                symbol = "\033[36m·\033[0m"  # Baseline pressure
            else:
                symbol = " "
            row_str.append(symbol)
        print(" ".join(row_str))
    print()


def main():
    parser = argparse.ArgumentParser(description="SonoRetina Crossmodal Sensory Substitution Engine Demo")
    parser.add_argument(
        "--scene",
        choices=["corridor", "obstacle", "stairs", "all"],
        default="all",
        help="Synthetic navigation scene to evaluate",
    )
    parser.add_argument(
        "--output-wav",
        type=str,
        default="/tmp/sonoretina_demo.wav",
        help="Path to export demo WAV audio",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run high-iteration FPS throughput benchmark",
    )
    args = parser.parse_args()

    print("\033[1;32m======================================================================\033[0m")
    print("\033[1;32m  👁️ -> 🎧 + 🖐️  SONORETINA: CROSSMODAL NEURO-SENSORY SUBSTITUTION  \033[0m")
    print("\033[1;32m======================================================================\033[0m")

    pipeline = SonoRetinaPipeline()

    scenes = []
    if args.scene in ["corridor", "all"]:
        scenes.append(("Corridor (Safe Path Navigation)", make_corridor_scene()))
    if args.scene in ["obstacle", "all"]:
        scenes.append(("Approaching Hazard Obstacle", make_obstacle_scene()))
    if args.scene in ["stairs", "all"]:
        scenes.append(("Ascending Staircase Elevation", make_stairs_scene()))

    last_output = None
    for name, (img, depth) in scenes:
        print(f"\n\033[1;37m>>> Processing Navigation Scenario: {name}\033[0m")
        output = pipeline.process_frame(img, depth)
        last_output = output

        print(f"Latency: {output.metrics['latency_ms']} ms | Est FPS: {output.metrics['estimated_fps']} | Audio RMS: {output.metrics['audio_rms_db']} dB")
        print(f"Tactile Active Ratio: {output.metrics['tactile_active_ratio'] * 100:.1f}%")

        # Visualizations
        render_ascii_matrix(output.retinal_frame.composite_retina, f"Retinal Ganglion Composite: {name}")
        render_tactile_grid(output.tactile.duty_cycles, f"Somatosensory Duty Cycles: {name}")

    if last_output is not None and args.output_wav:
        wav_path = last_output.audio.to_wav(args.output_wav)
        print(f"\033[1;32m✓ Synthesized stereo binaural WAV saved to: {wav_path}\033[0m")
        print(f"  Sample rate: {last_output.audio.sample_rate} Hz, Duration: {last_output.audio.duration} s")

    if args.benchmark:
        print("\n\033[1;33m>>> Running 50-Frame Real-Time Throughput Benchmark...\033[0m")
        img, depth = make_corridor_scene()
        t0 = time.perf_counter()
        n_bench = 50
        for _ in range(n_bench):
            pipeline.process_frame(img, depth)
        total_time = time.perf_counter() - t0
        fps = n_bench / total_time
        avg_ms = (total_time / n_bench) * 1000.0
        print(f"\033[1;32m✓ Benchmark Complete: {fps:.1f} FPS (Mean frame time: {avg_ms:.2f} ms)\033[0m")


if __name__ == "__main__":
    main()
