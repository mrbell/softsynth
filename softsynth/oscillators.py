"""Oscillators — the sound sources.

Start with a sine: it's the one waveform with no harmonics above its
fundamental, so it never aliases. Saw/square/triangle come later, along with
the band-limiting tricks needed to keep them clean at high frequencies.
"""

from typing import Callable
import numpy as np
from .core import SAMPLE_RATE, UnitGenerator


Harmonic = Callable[[int], float]

def square(n):   return (4 / np.pi) / n if n % 2 else 0
def sawtooth(n): return (2 / np.pi) / n
def triangle(n): return (8 / np.pi ** 2) * (-1) ** ((n - 1) // 2) / n ** 2 if n % 2 else 0

HARMONICS = {
    'square': square,
    'sawtooth': sawtooth,
    'triangle': triangle
}


class SineOscillator(UnitGenerator):
    """A pure sine tone.

    The key detail is ``_phase``: we carry the phase (in radians) from one
    block to the next so successive blocks join seamlessly. Forget this and
    you get a click at every block boundary.
    """

    def __init__(self, freq: float = 440.0, amp: float = 0.3,
                 sample_rate: int = SAMPLE_RATE):
        self.freq = freq
        self.amp = amp
        self.sample_rate = sample_rate
        self._phase = 0.0  # radians, carried across blocks

    def process(self, frames: int) -> np.ndarray:
        # Phase advances by this much per sample.
        incr = 2.0 * np.pi * self.freq / self.sample_rate
        n = np.arange(frames)
        block = self.amp * np.sin(self._phase + incr * n)
        # Advance the stored phase and wrap it to keep the number small.
        self._phase = (self._phase + incr * frames) % (2.0 * np.pi)
        return block.astype(np.float32)


class NoiseOscillator(UnitGenerator):
    
    def __init__(self, freq: float = 440.0, amp: float = 0.3,
                 sample_rate: int = SAMPLE_RATE):
        """Note: freq is unused but included for consistency of interface."""
        self.amp = amp
        self.sample_rate = sample_rate

    def process(self, frames: int) -> np.ndarray:
        block = self.amp * np.random.normal(size=frames) 
        return block.astype(np.float32)


class SquareOscillator(UnitGenerator):
    
    def __init__(self, freq: float = 440.0, amp: float = 0.3,
                 sample_rate: int = SAMPLE_RATE):
        self.freq = freq
        self.period = 1 / freq
        self.amp = amp
        self.sample_rate = sample_rate
        self.incr = 1 / sample_rate
        self._phase = 0.0  # carried across blocks
        
    def process(self, frames: int) -> np.ndarray:

        sample_times = self._phase + np.arange(frames) * self.incr
        sample_times = sample_times % self.period

        block = np.where(sample_times < self.period / 2, self.amp, -self.amp)

        self._phase = (self._phase + self.incr * frames) % self.period

        return block.astype(np.float32)


class AdditiveOscillator(UnitGenerator):

    def __init__(self, freq: float = 440.0, amp: float = 0.3,
                 sample_rate: int = SAMPLE_RATE, 
                 shape: str = 'square'):

        self.freq = freq
        self.amp = amp
        self.sample_rate = sample_rate

        self.harmonic: Harmonic = HARMONICS[shape]

        self._build_oscillators()
    
    def _build_oscillators(self):

        oscillators = []
        n = 1
        freq = self.freq
        while freq < (self.sample_rate / 2):
            coeff = self.harmonic(n)
            if coeff != 0:
                oscillators.append(
                    SineOscillator(freq, self.amp * coeff)
                )
            n += 1
            freq = self.freq * n
        self.oscillators = oscillators

    def process(self, frames: int) -> np.ndarray:

        block = self.oscillators[0].process(frames)
        for oscillator in self.oscillators[1:]:
            block += oscillator.process(frames)
        
        return block 


class SawtoothOscillator(UnitGenerator):
    
    def __init__(self, freq: float = 440.0, amp: float = 0.3,
                 sample_rate: int = SAMPLE_RATE):
        self.freq = freq
        self.period = 1 / freq
        self.amp = amp
        self.sample_rate = sample_rate
        self.incr = 1 / sample_rate
        self._phase = 0.0  # carried across blocks
        
    def process(self, frames: int) -> np.ndarray:

        sample_times = self._phase + np.arange(frames) * self.incr
        sample_times = sample_times % self.period

        block = self.amp - (sample_times / self.period) * self.amp * 2

        self._phase = (self._phase + self.incr * frames) % self.period

        return block.astype(np.float32)



class TriangleOscillator(UnitGenerator):
    
    def __init__(self, freq: float = 440.0, amp: float = 0.3,
                 sample_rate: int = SAMPLE_RATE):
        self.freq = freq
        self.period = 1 / freq
        self.amp = amp
        self.sample_rate = sample_rate
        self.incr = 1 / sample_rate
        self._phase = 0.0  # carried across blocks
        
    def process(self, frames: int) -> np.ndarray:

        sample_times = self._phase + np.arange(frames) * self.incr
        sample_times = sample_times % self.period
        
        half_period_times = sample_times % (self.period / 2)

        falling_block = self.amp - (2 * half_period_times / self.period) * self.amp * 2
        rising_block = -falling_block

        block = np.where(sample_times < self.period / 2, rising_block, falling_block)

        self._phase = (self._phase + self.incr * frames) % self.period

        return block.astype(np.float32)
