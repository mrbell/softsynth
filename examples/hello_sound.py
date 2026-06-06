"""Smallest end-to-end test: render two seconds of A4 (440 Hz) and play it.

Run with:    uv run examples/hello_sound.py

If you hear a steady tone, your whole toolchain works and everything else is
just DSP from here.
"""

from softsynth import SineOscillator, render, play

osc = SineOscillator(freq=440.0, amp=0.3)
tone = render(osc, duration=2.0)

print(f"Rendered {len(tone)} samples. Playing...")
play(tone)
print("Done.")
