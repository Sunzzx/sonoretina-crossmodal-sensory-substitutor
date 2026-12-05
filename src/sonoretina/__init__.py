"""
SonoRetina: Crossmodal Neuro-Sensory Substitution Engine.
Translates visual scenes and depth fields into tonotopic binaural soundscapes
and vibrotactile somatosensory mechanoreceptor encodings for the visually impaired.
"""

from .retina import RetinalEncoder, RetinalConfig, RetinalFrame
from .tonotopic import TonotopicSynthesizer, TonotopicConfig, AudioSignal
from .tactile import TactileTransducer, TactileConfig, TactilePattern
from .pipeline import SonoRetinaPipeline, PipelineConfig, SensoryOutput

__version__ = "0.1.0"
__all__ = [
    "RetinalEncoder",
    "RetinalConfig",
    "RetinalFrame",
    "TonotopicSynthesizer",
    "TonotopicConfig",
    "AudioSignal",
    "TactileTransducer",
    "TactileConfig",
    "TactilePattern",
    "SonoRetinaPipeline",
    "PipelineConfig",
    "SensoryOutput",
]
