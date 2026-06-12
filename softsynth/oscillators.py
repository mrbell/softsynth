"""Oscillators — the sound sources.

A sine never aliases (it has no harmonics above its fundamental). The richer
shapes do, so they come in two band-limited flavours:

* ``AdditiveOscillator`` — sums sine harmonics up to Nyquist. Exact, but the
  harmonic bank is fixed at construction, so it's best for steady pitches.
* ``SquareOscillator`` / ``SawtoothOscillator`` / ``TriangleOscillator`` —
  cheap naive shapes corrected at their discontinuities with PolyBLEP (value
  jumps) or PolyBLAMP (slope corners). These track continuous pitch changes,
  so they're the ones to reach for once modulation enters the picture.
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


def _poly_blep(t: np.ndarray, dt: float) -> np.ndarray:
    """2-sample PolyBLEP residual for normalized phase ``t`` in [0, 1).

    Returns the correction to *add* to a naive waveform to band-limit a step
    discontinuity. It's a cheap quadratic approximation to (band-limited step
    − instantaneous step), nonzero only in the ~one-sample windows just after
    a discontinuity (``t < dt``) and just before the wrap (``t > 1 - dt``).
    Everywhere else it's zero, so the naive waveform passes through untouched.
    ``dt = freq / sample_rate`` is the phase advanced per sample, which also
    sets the width of the correction window.
    """
    out = np.zeros_like(t)
    # Just after a discontinuity: 0 <= t < dt.
    after = t < dt
    x = t[after] / dt
    out[after] = 2.0 * x - x * x - 1.0          # = -(x - 1)^2
    # Just before the wrap: 1 - dt < t < 1.
    before = t > 1.0 - dt
    x = (t[before] - 1.0) / dt
    out[before] = x * x + 2.0 * x + 1.0         # = (x + 1)^2
    return out


def _band_limited_square(t: np.ndarray, dt: float) -> np.ndarray:
    """A unit (+/-1) square in normalized phase, band-limited with PolyBLEP.

    A square has two discontinuities per cycle: a rising edge at t = 0 and a
    falling edge at t = 0.5. We correct each, evaluating the falling edge at a
    half-cycle-shifted phase so it lines up with the residual's origin.
    """
    sq = np.where(t < 0.5, 1.0, -1.0)
    sq += _poly_blep(t, dt)                      # rising edge at t = 0
    sq -= _poly_blep((t + 0.5) % 1.0, dt)        # falling edge at t = 0.5
    return sq


class _PhaseOscillator(UnitGenerator):
    """Shared base for band-limited oscillators driven by a phase accumulator.

    Phase is kept normalized to [0, 1) (fraction of a cycle), which is the
    natural unit for PolyBLEP. Subclasses implement :meth:`process` using
    :meth:`_advance` to get this block's phase array and per-sample increment.
    """

    def __init__(self, freq: float = 440.0, amp: float = 0.3,
                 sample_rate: int = SAMPLE_RATE):
        self.freq = freq
        self.amp = amp
        self.sample_rate = sample_rate
        self._phase = 0.0  # normalized [0, 1), carried across blocks

    def _advance(self, frames: int):
        """Return (phase array for this block, per-sample phase increment) and
        advance the stored phase so the next block joins seamlessly."""
        dt = self.freq / self.sample_rate
        t = (self._phase + np.arange(frames) * dt) % 1.0
        self._phase = (self._phase + frames * dt) % 1.0
        return t, dt


class SquareOscillator(_PhaseOscillator):
    """Band-limited square via PolyBLEP."""

    def process(self, frames: int) -> np.ndarray:
        t, dt = self._advance(frames)
        block = self.amp * _band_limited_square(t, dt)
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


class SawtoothOscillator(_PhaseOscillator):
    """Band-limited sawtooth via PolyBLEP.

    The naive ramp ``2t - 1`` (rising -1 -> +1) has a single downward jump per
    cycle at the wrap; we subtract the PolyBLEP residual to band-limit it.
    """

    def process(self, frames: int) -> np.ndarray:
        t, dt = self._advance(frames)
        block = (2.0 * t - 1.0) - _poly_blep(t, dt)
        return (self.amp * block).astype(np.float32)


def _poly_blamp(t: np.ndarray, dt: float) -> np.ndarray:
    """2-sample PolyBLAMP residual for normalized phase ``t`` in [0, 1).

    BLAMP is the integral of BLEP: where PolyBLEP band-limits a *value* jump,
    PolyBLAMP band-limits a *slope* change (a corner). It's the correction a
    triangle needs, since a triangle is continuous in value but kinks at its
    peaks. Like the BLEP residual it's nonzero only within one sample of the
    corner. Multiply by the corner's slope change (per sample) before adding.
    """
    out = np.zeros_like(t)
    after = t < dt
    u = t[after] / dt
    out[after] = -u**3 / 3.0 + u**2 - u + 1.0 / 3.0
    before = t > 1.0 - dt
    u = (t[before] - 1.0) / dt
    out[before] = (u + 1.0)**3 / 3.0
    return out


class TriangleOscillator(_PhaseOscillator):
    """Band-limited triangle via PolyBLAMP.

    We build a naive triangle (already symmetric, so amplitude is exactly
    ``amp`` and DC is exactly 0) and round its two corners with PolyBLAMP. The
    naive triangle ``4*|t - 0.5| - 1`` peaks at +1 at the wrap (t = 0) and dips
    to -1 at t = 0.5, with slope +/-4 per cycle. Each corner therefore flips
    the slope by 8 per cycle, i.e. ``8*dt`` per sample — that's the scale on
    each BLAMP correction.
    """

    def process(self, frames: int) -> np.ndarray:
        t, dt = self._advance(frames)
        naive = 4.0 * np.abs(t - 0.5) - 1.0
        corr = 8.0 * dt * (_poly_blamp((t + 0.5) % 1.0, dt) - _poly_blamp(t, dt))
        return (self.amp * (naive + corr)).astype(np.float32)
