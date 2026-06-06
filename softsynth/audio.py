"""Audio I/O — the bridge between your sample arrays and the hardware.

These are the only places we lean on libraries (sounddevice -> PortAudio for
playback, soundfile for WAV). Everything that *makes* the sound is your own
code; this module just gets the numbers to and from the speakers/disk.

Two ways to hear a unit generator:

* :func:`render` + :func:`play` — pull the whole thing into one array, then
  play it. Simplest; no timing pressure. Best for learning and for plotting.
* :func:`stream` — let the sound card pull blocks in real time. This is what
  makes it feel like an instrument.
"""

import numpy as np
import soundfile as sf

from .core import SAMPLE_RATE, UnitGenerator


def _sounddevice():
    """Import sounddevice lazily so the package still imports (and the whole
    offline DSP workflow still works) on machines without PortAudio."""
    try:
        import sounddevice as sd
        return sd
    except OSError as e:
        raise OSError(
            "PortAudio not available, so live playback is disabled. "
            "Offline render()/save_wav() still work. To enable playback on "
            "Linux: sudo apt install libportaudio2"
        ) from e


def render(ugen: UnitGenerator, duration: float,
           sample_rate: int = SAMPLE_RATE, block_size: int = 1024) -> np.ndarray:
    """Pull blocks from a unit generator into one array (offline).

    Note we deliberately render in blocks rather than one giant call, so the
    generator behaves identically here and inside the real-time callback.
    """
    total = int(duration * sample_rate)
    out = np.empty(total, dtype=np.float32)
    pos = 0
    while pos < total:
        n = min(block_size, total - pos)
        out[pos:pos + n] = ugen.process(n)
        pos += n
    return out


def play(samples, sample_rate: int = SAMPLE_RATE, blocking: bool = True) -> None:
    """Play a finished array of samples through the default output device."""
    sd = _sounddevice()
    sd.play(np.asarray(samples, dtype=np.float32), sample_rate)
    if blocking:
        sd.wait()


def save_wav(path: str, samples, sample_rate: int = SAMPLE_RATE) -> None:
    """Write samples to a WAV file (handy for inspecting or sharing)."""
    sf.write(path, np.asarray(samples, dtype=np.float32), sample_rate)


def stream(ugen: UnitGenerator, sample_rate: int = SAMPLE_RATE,
           block_size: int = 512) -> None:
    """Run a unit generator in real time until you press Enter.

    The sound card calls ``callback`` whenever it needs ``frames`` more
    samples; we just hand it the next block. Keep the work in here vectorized
    (NumPy) — this function runs on a tight audio deadline.
    """
    sd = _sounddevice()

    def callback(outdata, frames, time, status):
        if status:
            print(status)
        outdata[:, 0] = ugen.process(frames)

    with sd.OutputStream(channels=1, samplerate=sample_rate,
                         blocksize=block_size, callback=callback):
        input("Streaming... press Enter to stop.\n")
