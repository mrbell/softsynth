# softsynth

A from-scratch software synthesizer, built to learn audio DSP the hands-on way
— no synthesis libraries. NumPy does the array math; everything that *makes*
sound (oscillators, envelopes, filters, ...) is written here by hand. The
design mirrors an analog modular synth so the intuition transfers to hardware.

## Setup

Uses [uv](https://docs.astral.sh/uv/). The environment is already created; to
recreate it elsewhere:

```bash
uv sync
```

If audio playback fails with a PortAudio/device error on Linux, you may need
the system library:

```bash
sudo apt install libportaudio2
```

## Try it

```bash
uv run examples/hello_sound.py     # render 2s of A4 and play it
uv run examples/realtime_sine.py   # same tone, streamed in real time
```

Explore interactively in a notebook:

```bash
uv run jupyter lab
```

## Layout

```
softsynth/
  core.py          UnitGenerator base class + SAMPLE_RATE. Read this first.
  oscillators.py   Sound sources (SineOscillator for now).
  audio.py         I/O: render(), play(), save_wav(), stream().
examples/          Runnable scripts.
notebooks/         Jupyter notebooks for experiments.
```

## The mental model

A **unit generator** is any object with a `process(frames) -> np.ndarray`
method that hands back the next block of samples. Modules own their state
(an oscillator's phase, a filter's memory) across blocks. Working in blocks is
what keeps Python fast and is also how a live audio callback asks for samples
— so the same code runs offline and in real time.

## Roadmap

- [x] Sine oscillator, offline render + real-time stream
- [x] Saw / square / triangle (and band-limiting to fight aliasing)
- [ ] ADSR amplitude envelope
- [ ] Filters (one-pole low-pass, then a resonant ladder filter)
- [ ] LFOs / modulation
- [ ] Polyphony + voice management
- [ ] MIDI input
- [ ] Effects (delay, reverb, distortion)
