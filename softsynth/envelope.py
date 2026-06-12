"""ADSR envelope — a gate-driven control-signal generator.

An envelope is a UnitGenerator that emits a [0, 1] contour block by block. You
drive it with note_on()/note_off() (discrete *events*) and read its output with
process(frames) (a continuous *signal*) — the two layers we keep separate. Feed
its output to a VCA's gain to shape amplitude, or to any other parameter later.

State machine::

    idle --note_on--> attack --> decay --> sustain --note_off--> release --> idle

Attack, decay, and release are *durations in seconds*; sustain is a *level* in
[0, 1]. Each ramped segment (A/D/R) can be ``"linear"`` or ``"exponential"``
(the default — the RC-style "fast then slow" curve of an analog envelope). Both
curves are parameterized by progress through the segment and normalized to hit
their target exactly at the end of the duration, so timing is identical between
them; only the shape differs.
"""

import math
from typing import Literal

import numpy as np

from .core import UnitGenerator, SAMPLE_RATE

Curve = Literal["linear", "exponential"]

# How many time-constants an exponential segment spans end to end. Larger =>
# more of the motion happens up front (snappier). 5 is a natural RC-like value.
_EXP_TIME_CONSTANTS = 5.0


class EnvelopeGenerator(UnitGenerator):

    def __init__(self, attack: float, decay: float, sustain: float,
                 release: float, *,
                 attack_curve: Curve = "exponential",
                 decay_curve: Curve = "exponential",
                 release_curve: Curve = "exponential",
                 sample_rate: int = SAMPLE_RATE):
        self.attack = attack      # seconds, 0 -> 1
        self.decay = decay        # seconds, 1 -> sustain
        self.sustain = sustain    # level in [0, 1]
        self.release = release     # seconds, current level -> 0
        self.attack_curve = attack_curve
        self.decay_curve = decay_curve
        self.release_curve = release_curve
        self.sample_rate = sample_rate

        self.gain = 0.0           # current output level, carried across blocks
        self.state = "idle"

        # Active-segment bookkeeping (set by _begin, advanced by _fill).
        self._seg_start = 0.0
        self._seg_target = 0.0
        self._seg_len = 0         # total samples in the segment
        self._seg_pos = 0         # samples elapsed within the segment
        self._seg_curve: Curve = "linear"
        self._seg_next = "idle"   # state to enter once the segment completes

    def _begin(self, target: float, seconds: float, curve: Curve, nxt: str):
        """Start a ramp segment from the current gain toward `target`."""
        self._seg_start = self.gain
        self._seg_target = target
        self._seg_len = max(0, round(seconds * self.sample_rate))
        self._seg_pos = 0
        self._seg_curve = curve
        self._seg_next = nxt

    # --- events (control layer) ---

    def note_on(self):
        # Re-enter attack from the current gain, so a fast re-trigger (even
        # mid-release) ramps up smoothly instead of jumping.
        self._begin(1.0, self.attack, self.attack_curve, "decay")
        self.state = "attack"

    def note_off(self):
        if self.state == "idle":
            return
        if self.gain <= 0.0:
            self.state = "idle"
            return
        self._begin(0.0, self.release, self.release_curve, "idle")
        self.state = "release"

    # --- signal layer ---

    def process(self, frames: int) -> np.ndarray:
        out = np.empty(frames, dtype=np.float32)
        i = 0
        while i < frames:
            if self.state == "idle":
                out[i:] = 0.0
                break
            elif self.state == "sustain":
                out[i:] = self.sustain
                self.gain = self.sustain
                break
            else:  # attack / decay / release — all ramped segments
                i, done = self._fill(out, i, frames)
                if done:
                    self._advance()
        return out

    def _advance(self):
        """Segment finished: snap to its target and enter the next state,
        opening the decay segment when attack hands off to it."""
        self.gain = self._seg_target
        self.state = self._seg_next
        if self.state == "decay":
            self._begin(self.sustain, self.decay, self.decay_curve, "sustain")

    def _fill(self, out: np.ndarray, i: int, frames: int):
        """Write this block's slice of the active segment into out[i:]. Returns
        (new cursor, segment_done)."""
        if self._seg_len == 0:                       # instantaneous segment
            return i, True
        n = min(self._seg_len - self._seg_pos, frames - i)
        pos = self._seg_pos + np.arange(1, n + 1)    # 1..n within the segment
        frac = _curve_frac(pos / self._seg_len, self._seg_curve)
        out[i:i + n] = self._seg_start + (self._seg_target - self._seg_start) * frac
        self.gain = float(out[i + n - 1])
        self._seg_pos += n
        return i + n, self._seg_pos >= self._seg_len


def _curve_frac(x: np.ndarray, curve: Curve) -> np.ndarray:
    """Map progress ``x`` in (0, 1] to an eased fraction in (0, 1], hitting 1
    exactly at x == 1 so the segment lands on its target with no discontinuity."""
    if curve == "linear":
        return x
    # RC-style exponential approach, normalized to reach exactly 1 at x = 1.
    tc = _EXP_TIME_CONSTANTS
    return (1.0 - np.exp(-tc * x)) / (1.0 - math.exp(-tc))
