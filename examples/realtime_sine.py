"""Real-time version of hello_sound: the same oscillator, but the sound card
pulls blocks from it on demand instead of us rendering ahead of time.

Run with:    uv run examples/realtime_sine.py

Press Enter to stop.
"""

from softsynth import SineOscillator, stream

stream(SineOscillator(freq=440.0, amp=0.3))
