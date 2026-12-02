"""The Bouncing Ring Composer's built-in drum kit, version 2: one family of electronic drums, made to sit together.

All eight are synthesised from scratch (no samples), in the manner of the classic analogue drum machines: sine bodies
with pitch drops, filtered noise, a metallic six-oscillator source for the hats. They share one small room (the same
impulse response for every drum, more or less of it), one gentle saturation stage and one set of level targets, so they
sound like one kit in one space. Rendered 4x oversampled and decimated (no aliasing in the hats), 44.1 kHz mono 16-bit.
"""
import numpy as np
from scipy import signal
from scipy.io import wavfile
import os, sys

SR, OS = 44100, 4
FS = SR * OS
rng = np.random.default_rng(2026_12_02)
OUT = sys.argv[1] if len(sys.argv) > 1 else 'kit2'
os.makedirs(OUT, exist_ok=True)

t_axis = lambda dur: np.arange(int(round(dur * FS))) / FS
def sos(kind, f, order=2): return signal.butter(order, f, kind, fs=FS, output='sos')
def hp(x, f, o=2): return signal.sosfilt(sos('highpass', f, o), x)
def lp(x, f, o=2): return signal.sosfilt(sos('lowpass', f, o), x)
def bp(x, f0, q, o=2):
    bw = f0 / q; return signal.sosfilt(sos('bandpass', [max(20, f0 - bw / 2), min(FS / 2 * 0.98, f0 + bw / 2)], o), x)
def sat(x, drive): return np.tanh(drive * x) / np.tanh(drive)
def norm(x): return x / (np.max(np.abs(x)) + 1e-12)
def osc(freq_t): return np.sin(2 * np.pi * np.cumsum(freq_t) / FS)

# the one room every drum shares: a short, slightly dark space with a few early reflections
def make_room(rt60=0.32, pre=0.006, bright=6500):
    n = int((rt60 * 1.3 + pre) * FS); tt = np.arange(n) / FS
    ir = rng.standard_normal(n) * np.exp(-6.91 * tt / rt60)
    ir = lp(ir, bright); ir[: int(pre * FS)] = 0
    for d, g in [(0.0029, 0.5), (0.0053, 0.36), (0.0089, 0.28), (0.0131, 0.2)]:
        ir[int(d * FS)] += g * 30
    return ir / np.sqrt(np.sum(ir ** 2))
ROOM = make_room()
def room(x, mix):
    wet = signal.fftconvolve(x, ROOM)[: len(x) + len(ROOM) // 2]
    dry = np.concatenate([x, np.zeros(len(wet) - len(x))])
    return dry + mix * norm(wet) * np.max(np.abs(x))

def finish(x, peak, name, tail_db=-60):
    x = sat(norm(x) * 0.9, 1.2)                                  # the shared gentle saturation
    y = signal.resample_poly(x, 1, OS)
    y = signal.sosfilt(signal.butter(1, 20, 'highpass', fs=SR, output='sos'), y)
    thr = np.max(np.abs(y)) * 10 ** (tail_db / 20); last = np.nonzero(np.abs(y) > thr)[0][-1] + 1; y = y[:last]
    f = min(len(y), int(0.02 * SR)); y[-f:] *= np.linspace(1, 0, f) ** 2
    y = y / np.max(np.abs(y)) * peak
    wavfile.write(os.path.join(OUT, name + '.wav'), SR, (y * 32767).astype(np.int16))
    return y

ATT = lambda t, a: 1 - np.exp(-t / a)

def kick():          # tight and round: a sine that drops from a click to 48 Hz, a short body, a little beater
    t = t_axis(0.7)
    f = 48 + 105 * np.exp(-t / 0.024) + 320 * np.exp(-t / 0.0028)
    body = osc(f) * ATT(t, 0.0005) * (0.8 * np.exp(-t / 0.14) + 0.2 * np.exp(-t / 0.04))
    click = bp(rng.standard_normal(len(t)), 3200, 1.0) * np.exp(-t / 0.0012)
    x = sat(body + 0.12 * norm(click), 2.4)
    return finish(room(lp(x, 8000, 1), 0.04), 0.95, 'kick')

def snare():         # the crisp snare: a short two-tone body and a bright (not fizzy) burst of noise
    t = t_axis(0.8); bend = 1 + 0.12 * np.exp(-t / 0.006)
    body = osc(210 * bend) * np.exp(-t / 0.04) + 0.55 * osc(380 * bend) * np.exp(-t / 0.025)
    n = rng.standard_normal(len(t))
    wires = lp(hp(n, 1800), 10000) * ATT(t, 0.0008) * (0.75 * np.exp(-t / 0.05) + 0.25 * np.exp(-t / 0.12)) + 0.45 * bp(n, 4200, 1.2) * np.exp(-t / 0.05)
    x = sat(0.6 * norm(body * ATT(t, 0.0004)) + 0.85 * norm(wires), 1.3)
    return finish(room(x, 0.12), 0.72, 'snare')

def clap():          # four hands a few milliseconds apart, then the sound in the room; centred around 1.2 kHz
    t = t_axis(0.7); n = rng.standard_normal(len(t)); env = np.zeros_like(t)
    for d, g in [(0, 0.9), (0.0085, 1.0), (0.018, 0.85), (0.029, 1.0)]:
        tt = t - d; env += g * np.where(tt >= 0, ATT(np.maximum(tt, 0), 0.0003) * np.exp(-np.maximum(tt, 0) / 0.0028), 0)
    tail = np.where(t >= 0.029, np.exp(-np.maximum(t - 0.029, 0) / 0.045), 0) * 0.4   # a short, tight tail
    x = bp(n, 1200, 1.1) * (env + tail) + 0.35 * bp(n, 2600, 1.5) * (env + 0.6 * tail)
    return finish(room(x, 0.08), 0.54, 'clap')

METAL = [205.3, 304.4, 369.6, 522.7, 540.0, 800.0]   # the six square-wave oscillators of the classic analogue hats
def metal(t):
    return sum(signal.square(2 * np.pi * f * 1.04 * t + rng.uniform(0, 2 * np.pi)) for f in METAL)
def hat(dur, decay, name, peak, mix):
    t = t_axis(dur); m = metal(t)
    x = hp(bp(m, 9500, 1.3), 6500, 4) * ATT(t, 0.0003) * np.exp(-t / decay)
    x += 0.25 * hp(rng.standard_normal(len(t)), 8000) * np.exp(-t / (decay * 0.7))   # a breath of noise
    return finish(room(x, mix), peak, name)
def hats(): hat(0.3, 0.035, 'hatC', 0.38, 0.05); hat(1.0, 0.3, 'hatO', 0.3, 0.1)

def shaker():        # a quick swell and fall of bright, grainy noise
    t = t_axis(0.25); n = rng.standard_normal(len(t))
    env = (np.minimum(1, t / 0.008) ** 2) * np.exp(-np.maximum(t - 0.008, 0) / 0.04)
    grain = 1 + 0.6 * np.sign(np.sin(2 * np.pi * 220 * t + 3 * np.sin(2 * np.pi * 37 * t)))   # the beads hitting the shell
    x = lp(hp(n, 4500), 12000) * env * grain
    return finish(room(x, 0.08), 0.28, 'shaker')

def rim():           # a short wooden tick: two resonances (455 Hz and 1.67 kHz) and a click
    t = t_axis(0.25)
    x = 0.8 * osc(np.full_like(t, 1667)) * np.exp(-t / 0.011) + 0.6 * osc(np.full_like(t, 455)) * np.exp(-t / 0.016)
    x += 0.4 * hp(rng.standard_normal(len(t)), 2500) * np.exp(-t / 0.0012)
    x = hp(sat(x * ATT(t, 0.0002), 1.8), 300)
    return finish(room(x, 0.12), 0.45, 'rim')

def conga():         # a tuned skin: a sine that settles from 300 to 262 Hz, a touch of overtone, a soft slap
    t = t_axis(0.6); f = 262 + 40 * np.exp(-t / 0.01)
    x = osc(f) * np.exp(-t / 0.17) + 0.18 * osc(2.4 * f) * np.exp(-t / 0.05)
    x += 0.25 * bp(rng.standard_normal(len(t)), 1800, 1.2) * np.exp(-t / 0.004)
    return finish(room(sat(x * ATT(t, 0.0008), 1.4), 0.1), 0.45, 'conga')

if __name__ == '__main__':
    for fn in (kick, snare, clap, hats, shaker, rim, conga): fn()
    for f in sorted(x for x in os.listdir(OUT) if x.endswith('.wav')):
        sr, d = wavfile.read(os.path.join(OUT, f)); d = d.astype(float) / 32767
        fr, P = signal.welch(d[: min(len(d), int(0.3 * sr))], sr, nperseg=1024); cen = (fr * P).sum() / P.sum()
        print(f'{f:11s} {len(d) / sr:5.2f} s  peak {np.max(np.abs(d)):.2f}  centroid {cen:6.0f} Hz  {os.path.getsize(os.path.join(OUT, f)) // 1024} KB')
