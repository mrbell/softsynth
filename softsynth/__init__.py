"""softsynth — a from-scratch software synthesizer for learning DSP.

Convenience re-exports so you can do, e.g.::

    from softsynth import SineOscillator, render, play
"""

from .core import SAMPLE_RATE, UnitGenerator
from .oscillators import SineOscillator
from .oscillators import SquareOscillator, SawtoothOscillator, TriangleOscillator
from .oscillators import AdditiveOscillator, NoiseOscillator
from .envelope import EnvelopeGenerator
from .nodes import VCA
from .audio import render, play, save_wav, stream

__all__ = [
    "SAMPLE_RATE",
    "UnitGenerator",
    "SineOscillator",
    "NoiseOscillator",
    "SquareOscillator",
    "SawtoothOscillator",
    "TriangleOscillator",
    "AdditiveOscillator",
    "EnvelopeGenerator",
    "VCA",
    "render",
    "play",
    "save_wav",
    "stream",
]
