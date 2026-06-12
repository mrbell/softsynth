"""Signal-graph nodes that process or combine other unit generators.

Where oscillators are *sources* and envelopes are *control* generators, these
are *processors*: they own upstream nodes, pull a block from each, and combine
them. They're still plain UnitGenerators (``process(frames) -> array``), so the
audio graph stays a uniform pull-based tree — a node asks its inputs for the
next block, they ask theirs, and so on.
"""

from typing import Union
import numpy as np

from .core import UnitGenerator


class VCA(UnitGenerator):
    """Voltage-controlled amplifier: ``output = source * gain``.

    This is the node that applies an envelope (or LFO, or a constant) to a
    source's amplitude — the analog VCA's audio-in × control-voltage. Because
    ``gain`` is just another signal, the same node handles a time-varying
    envelope and a fixed level with no special-casing.

    Parameters
    ----------
    source : UnitGenerator
        The audio signal to scale.
    gain : UnitGenerator | float
        A control signal (e.g. an EnvelopeGenerator) for a time-varying gain,
        or a plain number for a fixed level.
    """

    def __init__(self, source: UnitGenerator, gain: Union[UnitGenerator, float]):
        self.source = source
        self.gain = gain

    def process(self, frames: int) -> np.ndarray:
        block = self.source.process(frames)
        if isinstance(self.gain, UnitGenerator):
            block = block * self.gain.process(frames)
        else:
            block = block * self.gain
        return block.astype(np.float32)
