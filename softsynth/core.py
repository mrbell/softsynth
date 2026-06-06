"""Core building blocks shared by everything in the synth.

The central abstraction is the *unit generator* (`UnitGenerator`): an object
that produces a block of audio samples on demand. This mirrors how an analog
modular synth is wired — oscillators, filters, envelopes are each a module
with their own state, and "patching" is feeding one module's output into the
next.

Two ideas worth internalizing early:

1. **Everything works in blocks.** A unit generator hands back `frames`
   samples at a time. The per-sample math happens inside NumPy (fast C loops),
   so pure Python stays fast. Blocks are also exactly how a real-time audio
   callback asks for samples — so the same code runs offline and live.

2. **Modules own their state across blocks.** An oscillator remembers its
   phase; a filter remembers its last few samples. That carried-over state is
   the reason each module is an object rather than a plain function.
"""

import numpy as np

# Samples per second. 48 kHz is the standard for most audio hardware.
# Treat this as the project-wide default; pass an explicit rate to a module
# if you ever want to override it.
SAMPLE_RATE = 48000
A4 = 440.0  # Hz
# An octave doubles the frequency
# There are 12 notes per octave, spaced equally in log frequency
SEMITONE_INTERVAL = 2. ** (1. / 12.)


class UnitGenerator:
    """Base class for anything that produces (or processes) audio.

    Subclasses implement :meth:`process`, which returns exactly ``frames``
    samples as a float32 NumPy array in roughly the range [-1.0, 1.0].
    """

    def process(self, frames: int) -> np.ndarray:
        """Produce the next ``frames`` samples. Override this."""
        raise NotImplementedError

    def __call__(self, frames: int) -> np.ndarray:
        return self.process(frames)
