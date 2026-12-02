"""kitdsp: the toolkit the Bouncing Ring Composer's drum kits are made with.

Everything is synthesised at 4x the output rate (176.4 kHz) and decimated to 44.1 kHz, so nothing aliases. The pieces:
oscillators with pitch envelopes, modal banks (membranes, wood, bars), a mallet/hand/stick contact model, stochastic
particle shakers (after Perry Cook's PhISEM), inharmonic partial clouds for cymbals, the six-oscillator analogue hat
source, rooms made from band-wise decaying noise with early reflections, and the colouring stages (tape, an old 12-bit
sampler, a 6-bit hat ROM). Loudness is measured with the BS.1770 K-weighting over a 100 ms window.
"""
import numpy as np
from scipy import signal
from scipy.io import wavfile
import os

SR, OS = 44100, 4
FS = SR * OS
TAU = 2 * np.pi


def t_axis(dur):
    return np.arange(int(round(dur * FS))) / FS


def fit(x, n):                                    # pad or cut to n samples
    return x[:n] if len(x) >= n else np.concatenate([x, np.zeros(n - len(x))])


# ---- filters (at FS unless fs is given)
def _sos(kind, f, order, fs):
    return signal.butter(order, f, kind, fs=fs, output='sos')


def hp(x, f, o=2, fs=FS): return signal.sosfilt(_sos('highpass', f, o, fs), x)
def lp(x, f, o=2, fs=FS): return signal.sosfilt(_sos('lowpass', min(f, fs * 0.49), o, fs), x)
def band(x, lo, hi, o=2, fs=FS): return hp(lp(x, hi, o, fs), lo, o, fs)


def _biquad(kind, f0, q, g_db, fs):
    A, w = 10 ** (g_db / 40), TAU * f0 / fs
    c, s = np.cos(w), np.sin(w)
    al = s / (2 * q)
    if kind == 'peak':
        b = [1 + al * A, -2 * c, 1 - al * A]; a = [1 + al / A, -2 * c, 1 - al / A]
    elif kind == 'bp':                            # constant 0 dB peak gain
        b = [al, 0, -al]; a = [1 + al, -2 * c, 1 - al]
    elif kind == 'hshelf':
        sq = 2 * np.sqrt(A) * al
        b = [A * ((A + 1) + (A - 1) * c + sq), -2 * A * ((A - 1) + (A + 1) * c), A * ((A + 1) + (A - 1) * c - sq)]
        a = [(A + 1) - (A - 1) * c + sq, 2 * ((A - 1) - (A + 1) * c), (A + 1) - (A - 1) * c - sq]
    elif kind == 'lshelf':
        sq = 2 * np.sqrt(A) * al
        b = [A * ((A + 1) - (A - 1) * c + sq), 2 * A * ((A - 1) - (A + 1) * c), A * ((A + 1) - (A - 1) * c - sq)]
        a = [(A + 1) + (A - 1) * c + sq, -2 * ((A - 1) + (A + 1) * c), (A + 1) + (A - 1) * c - sq]
    elif kind == 'hp':
        b = [(1 + c) / 2, -(1 + c), (1 + c) / 2]; a = [1 + al, -2 * c, 1 - al]
    else:
        raise ValueError(kind)
    b, a = np.array(b) / a[0], np.array(a) / a[0]
    return b, a


def peq(x, f0, q, g_db, fs=FS): b, a = _biquad('peak', f0, q, g_db, fs); return signal.lfilter(b, a, x)
def bpq(x, f0, q, fs=FS): b, a = _biquad('bp', f0, q, 0, fs); return signal.lfilter(b, a, x)
def hshelf(x, f0, g_db, q=0.707, fs=FS): b, a = _biquad('hshelf', f0, q, g_db, fs); return signal.lfilter(b, a, x)
def lshelf(x, f0, g_db, q=0.707, fs=FS): b, a = _biquad('lshelf', f0, q, g_db, fs); return signal.lfilter(b, a, x)


# ---- shaping
def norm(x): return x / (np.max(np.abs(x)) + 1e-12)
def sat(x, drive): return np.tanh(drive * x) / np.tanh(drive)


def asat(x, drive, bias=0.1):                     # asymmetric: a touch of even harmonics, like tape or a transistor stage
    y = np.tanh(drive * (x + bias)) - np.tanh(drive * bias)
    return y / (np.max(np.abs(y)) + 1e-12) * np.max(np.abs(x))


def att(t, a):                                    # a raised-cosine onset over a seconds
    if a <= 0: return np.ones_like(t)
    return np.where(t < a, 0.5 - 0.5 * np.cos(np.pi * np.clip(t / a, 0, 1)), 1.0)


def hold_rel(t, hold, rel):                       # 1 for `hold` seconds, then a raised-cosine fall to 0 over `rel`
    u = np.clip((t - hold) / rel, 0, 1)
    return 0.5 + 0.5 * np.cos(np.pi * u)


def ex(t, tau): return np.exp(-t / tau)


# ---- sources
def osc(f, ph0=0.0):                              # f: frequency per sample (Hz); the phase starts at ph0 exactly
    return np.sin(TAU * (np.cumsum(f) - f[0]) / FS + ph0)


def tri(f):                                       # a triangle with the same phase convention (peak 1)
    ph = ((np.cumsum(f) - f[0]) / FS + 0.25) % 1.0
    return 4 * np.abs(ph - 0.5) - 1


def modal(t, f0, ratios, amps, taus, bend=None):
    """A bank of decaying partials (a membrane, a bar, a block); bend multiplies every frequency over time (tension).
    Each partial starts at the top of its swing (the surface's velocity after a blow), so the bank has no DC and no
    low-frequency bump of its own; contact() then rounds off the start as the mallet or hand would."""
    out = np.zeros_like(t)
    b = np.ones_like(t) if bend is None else bend
    for r, a, tau in zip(ratios, amps, taus):
        out += a * osc(f0 * r * b, np.pi / 2) * np.exp(-t / tau)
    return out


def contact(x, tc):
    """What a mallet, hand or stick does to a struck resonator: the force is a half-sine pulse tc seconds long, so
    the longer (softer) the contact, the less of the high partials is excited."""
    n = max(2, int(round(tc * FS)))
    h = np.sin(np.pi * np.arange(n + 1) / n)
    return signal.fftconvolve(x, h / h.sum())[: len(x)]


def metal808(t, rng, detune=1.0):
    """The classic analogue hat/cymbal source: six square waves at unrelated frequencies."""
    fs_ = [205.3, 304.4, 369.6, 522.7, 540.0, 800.0]
    return sum(signal.square(TAU * f * detune * t + rng.uniform(0, TAU)) for f in fs_) / 6


def partial_cloud(t, rng, n, fmin, fmax, tau_lo, tau_hi, tilt=0.0, spread=0.6):
    """Many inharmonic partials, log-spread between fmin and fmax; the high ones die faster (a struck metal plate)."""
    out = np.zeros_like(t)
    lf = np.log(fmax / fmin)
    for _ in range(n):
        u = rng.random()
        f = fmin * np.exp(u * lf)
        tau = tau_lo * (tau_hi / tau_lo) ** (1 - u) * (1 - spread / 2 + spread * rng.random())
        a = (f / fmin) ** (-tilt) * (0.4 + rng.random())
        out += a * np.sin(TAU * f * t + rng.uniform(0, TAU)) * np.exp(-t / tau)
    return out / np.sqrt(n)


def phisem(t, rng, energy, rate, grain_tau, res, strength_var=0.8):
    """A shaker, after Cook's PhISEM: beads collide at random, more often the more energy the shake has; each collision
    is a burst of noise that dies away in grain_tau, and the shell's resonances (res: [(f, q, gain)]) colour it all."""
    p = np.clip(rate * energy / FS, 0, 1)
    hits = rng.random(len(t)) < p
    amp = hits * energy * (1 - strength_var / 2 + strength_var * rng.random(len(t)))
    a = np.exp(-1 / (grain_tau * FS))
    level = signal.lfilter([1.0], [1.0, -a], amp)
    x = rng.standard_normal(len(t)) * level
    return sum(g * bpq(x, f, q) for f, q, g in res)


def drops(t, rng, n, fmin, fmax, env, tau=(0.002, 0.007), chirp=0.25):
    """Rain: n small drops at random times (more where env is high), each a short, slightly rising ping."""
    out = np.zeros_like(t)
    w = env / env.sum()
    starts = np.sort(rng.choice(len(t), size=n, p=w))
    for s in starts:
        f = fmin * (fmax / fmin) ** rng.random()
        d = tau[0] + (tau[1] - tau[0]) * rng.random()
        L = min(len(t) - s, int(6 * d * FS))
        tt = np.arange(L) / FS
        ff = f * (1 + chirp * (1 - np.exp(-tt / (2 * d))))
        out[s: s + L] += (0.3 + rng.random()) * np.sin(TAU * np.cumsum(ff) / FS) * np.exp(-tt / d) * att(tt, 0.0002)
    return out


# ---- rooms
def make_ir(rng, rt_lo, rt_hi, pre=0.01, er=((0.003, 0.5), (0.007, 0.35)), bright=9000, build=0.012, dur=None,
            f_lo=250.0, f_hi=6000.0, low_cut=180.0):
    """A room: noise that decays band by band (rt_lo seconds to -60 dB at the bottom, rt_hi at the top), a gradual
    build-up of density, a few early reflections, and pre-delay. Normalised to unit energy."""
    dur = dur or (max(rt_lo, rt_hi) * 1.15 + pre + 0.05)
    n = int(dur * FS)
    t = np.arange(n) / FS
    white = rng.standard_normal(n)
    edges = [20, 160, 320, 640, 1280, 2560, 5120, 10240, 20000]
    late = np.zeros(n)
    for lo, hi in zip(edges[:-1], edges[1:]):
        fc = np.sqrt(lo * hi)
        u = np.clip(np.log(fc / f_lo) / np.log(f_hi / f_lo), 0, 1)
        rt = rt_lo * (rt_hi / rt_lo) ** u
        late += band(white, lo, hi, 2) * np.exp(-6.91 * t / rt)
    late = lp(late, bright, 2) * (1 - np.exp(-t / max(build, 1e-4)))
    ir = np.zeros(n + int(pre * FS))
    ir[int(pre * FS):] = late / np.sqrt(np.mean(late[: int(0.05 * FS)] ** 2) + 1e-12) * 0.02
    for d, g in er:
        k = int(d * FS)
        if k < len(ir):
            ir[k] += g * rng.choice([-1, 1])
    ir = lp(ir, bright * 1.4, 1)
    if low_cut: ir = hp(ir, low_cut, 2)             # a drum room without the boom: the lows stay dry
    return ir / np.sqrt(np.sum(ir ** 2))


def tail_check(x, name=''):
    """Warn if a dry sound is still sounding at the end of its array (it would be cut off)."""
    m = max(1, len(x) // 20)
    lvl = 20 * np.log10(np.max(np.abs(x[-m:])) / (np.max(np.abs(x)) + 1e-12) + 1e-12)
    if lvl > -50: print(f'  !! {name}: still at {lvl:.0f} dB at the end of its array')
    return lvl


def end_fade(x, s=0.01):                          # a last safety fade over the final s seconds
    n = min(len(x), int(s * FS))
    y = x.copy(); y[-n:] *= 0.5 + 0.5 * np.cos(np.pi * np.arange(n) / n)
    return y


def room(x, ir, mix, tail=None, name=''):
    """Dry plus the room: mix is the wet level relative to the dry peak. tail: extra seconds kept for the reverb."""
    tail_check(x, name)
    x = end_fade(x)
    wet = signal.fftconvolve(x, ir)
    n = len(x) + (len(ir) if tail is None else int(tail * FS))
    wet = fit(wet, n)
    return fit(x, n) + mix * norm(wet) * np.max(np.abs(x))


# ---- colour
def bitcrush(x, bits):
    q = 2 ** (bits - 1)
    return np.round(np.clip(x, -1, 1) * q) / q


def hold_at(x, rate):                             # sample-and-hold at `rate` Hz (a sampler's own clock), in the FS domain
    n = np.arange(len(x))
    k = np.floor(n * rate / FS)
    src = np.minimum(len(x) - 1, np.round(k * FS / rate).astype(int))
    return x[src]


def sampler(x, rate=FS / 7, bits=12, pre_lp=16000, post_lp=11000, level=0.89):
    """An old 12-bit sampler: a loose input filter, its own sample clock (held, so its images come through), 12 bits
    from full scale (the quiet tails get grainy), and a steep output filter. The clock is 25.2 kHz, a whole fraction
    of the synthesis rate, so the hold is exact (an uneven hold would add a whistle of its own)."""
    pk = np.max(np.abs(x)) + 1e-12
    y = lp(x / pk * level, pre_lp, 2)
    y = bitcrush(hold_at(y, rate), bits)
    y = lp(y, post_lp, 4)
    return y * pk / level


def tape(x, drive=1.4, bias=0.06, hf=15000, bump_f=85, bump_db=1.2):
    y = peq(x, bump_f, 0.9, bump_db)
    y = asat(y, drive, bias)
    return lp(y, hf, 2)


# ---- out
def finish(x, tail_db=-60.0, fade=0.02):
    """Down to 44.1 kHz, the lows below 20 Hz out, the tail trimmed where it falls below tail_db, a short fade."""
    y = signal.resample_poly(x, 1, OS)
    y = signal.sosfilt(signal.butter(1, 20, 'highpass', fs=SR, output='sos'), y)
    thr = np.max(np.abs(y)) * 10 ** (tail_db / 20)
    last = np.nonzero(np.abs(y) > thr)[0][-1] + 1
    y = y[:last].copy()
    f = min(len(y), int(fade * SR))
    y[-f:] *= np.linspace(1, 0, f) ** 2
    return y


def write_wav(path, y, sr=SR):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    wavfile.write(path, sr, np.round(np.clip(y, -1, 1) * 32767).astype(np.int16))


def read_wav(path):
    sr, d = wavfile.read(path)
    d = d.astype(float) / (32768.0 if d.dtype == np.int16 else 1.0)
    if d.ndim > 1: d = d.mean(axis=1)
    return sr, d


# ---- measuring
def kweight(y, sr=SR):
    b1, a1 = _biquad('hshelf', 1681.974450955533, 0.7071752369554196, 3.999843853973347, sr)
    b2, a2 = _biquad('hp', 38.13547087602444, 0.5003270373238773, 0, sr)
    return signal.lfilter(b2, a2, signal.lfilter(b1, a1, y))


def loudness(y, sr=SR, win=0.1):
    """The loudest 100 ms of the hit, K-weighted (LUFS-like): how loud a single drum hit sounds."""
    k = kweight(np.concatenate([y, np.zeros(int(win * sr))]), sr) ** 2
    n = int(win * sr)
    c = np.concatenate([[0], np.cumsum(k)])
    m = (c[n:] - c[:-n]) / n
    return -0.691 + 10 * np.log10(np.max(m) + 1e-20)


def limit_peak(y, cap, look=0.0008, rel=0.03, sr=SR):
    """A transparent-ish peak limiter for the odd transient: gain is computed ahead (look) and recovers over rel."""
    from scipy.ndimage import minimum_filter1d
    need = np.minimum(1.0, cap / np.maximum(np.abs(y), 1e-12))
    n = max(1, int(look * sr))
    g = minimum_filter1d(need, size=2 * n + 1)          # the gain is already down n samples before each peak
    r, out, cur = np.exp(-1 / (rel * sr)), np.empty_like(g), 1.0
    for i, gi in enumerate(g):                           # down at once, back up over rel
        cur = gi if gi < cur else r * cur + (1 - r) * gi
        out[i] = cur
    k = np.hanning(2 * n + 1); k /= k.sum()
    out = np.minimum(out, np.convolve(out, k, 'same') + 0.002)   # round the corners a little
    return np.clip(y * out, -cap, cap)


def describe(y, sr=SR):
    fr, P = signal.welch(y[: min(len(y), int(0.3 * sr))], sr, nperseg=1024)
    cen = (fr * P).sum() / P.sum()
    pk = np.max(np.abs(y)); ipk = int(np.argmax(np.abs(y)))
    env = np.abs(signal.hilbert(y))
    t6 = np.nonzero(env > pk * 0.5)[0][0] / sr
    rms = np.sqrt(np.mean(y[: int(0.1 * sr)] ** 2)) + 1e-12
    return dict(dur=len(y) / sr, peak=pk, cen=cen, onset_ms=t6 * 1000, pk_ms=ipk / sr * 1000, lufs=loudness(y, sr),
                crest=20 * np.log10(pk / rms))
