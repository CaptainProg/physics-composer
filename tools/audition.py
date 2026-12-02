"""Hear the kits as the app plays them. The engine's handling of each hit (a touch of pitch variation, the pans, the
reverb send, the closed hat cutting the open one), its drum bus (a 3:1 compressor into a soft saturation), its reverb
(about 1.2 s, nothing below 250 Hz going in) and the master limiter. Per kit: the eight drums one by one, four bars of
a familiar groove for the genre, and four bars of the kind of polyrhythm the rings make.

Usage: python3 audition.py kits_dir out_dir
"""
import sys, os, math, subprocess
import numpy as np
from scipy import signal
from kitdsp import read_wav, make_ir, SR, OS, FS, write_wav

DRUMS = ['kick', 'snare', 'clap', 'hatC', 'hatO', 'shaker', 'rim', 'conga']
PAN = [0, 0, 0, 0.2, 0.15, -0.3, -0.2, 0.3]
SEND = [0, 0.5, 0.6, 0.12, 0.22, 0.2, 0.45, 0.3]
PLAN = dict(kick=8, snare=6, clap=7, hatC=5, hatO=5, shaker=3, rim=5, conga=4)
BPM = dict(generic=124, trance=142, techno=130, house=122, down=90, ambient=72)
CHOKE = dict(ambient=False)
SWING = dict(house=0.15, down=0.2)

# a familiar groove per genre, on 16ths of one bar
GROOVE = {
    'trance':  dict(kick=[0, 4, 8, 12], clap=[4, 12], snare=[4, 12], hatC=[0, 1, 3, 4, 5, 7, 8, 9, 11, 12, 13, 15],
                    hatO=[2, 6, 10, 14], shaker=list(range(16)), rim=[3, 10, 13], conga=[6, 14]),
    'techno':  dict(kick=[0, 4, 8, 12], clap=[4, 12], snare=[4, 12], hatC=[0, 1, 3, 4, 5, 7, 8, 9, 11, 12, 13, 15],
                    hatO=[2, 6, 10, 14], shaker=[1, 3, 5, 7, 9, 11, 13, 15], rim=[3, 6, 11], conga=[10]),
    'house':   dict(kick=[0, 4, 8, 12], clap=[4, 12], snare=[4, 12], hatC=[0, 1, 3, 4, 5, 7, 8, 9, 11, 12, 13, 15],
                    hatO=[2, 6, 10, 14], shaker=list(range(16)), rim=[3, 7, 13], conga=[6, 10, 14]),
    'down':    dict(kick=[0, 7, 10], clap=[4, 12], snare=[4, 12], hatC=[0, 2, 4, 6, 8, 10, 12], hatO=[14],
                    shaker=list(range(16)), rim=[11], conga=[6, 15]),
    'ambient': dict(kick=[0, 10], clap=[8], snare=[8], hatC=[2, 6, 10, 14], hatO=[0], shaker=[4, 12], rim=[6], conga=[12]),
}
GROOVE['generic'] = GROOVE['techno']
RINGS = dict(generic=[2, 3, 4, 5, 6, 8], trance=[3, 4, 6, 8, 12, 16], techno=[2, 3, 4, 5, 8, 12], house=[2, 3, 4, 6, 8, 12],
             down=[2, 3, 4, 5, 6], ambient=[1, 2, 3, 5])


def ring_beat(counts, bars=1):
    """The app's ringBeat (index.html): each drum takes a ring whose landings suit it; the snare follows the clap."""
    S = 16 * bars
    steps = lambda n: sorted({round(k * S / n) % S for k in range(n)})
    off = lambda n: sum(1 for x in steps(n) if x % 4) / len(steps(n))
    per = [dict(i=i, n=n, b=n / bars) for i, n in enumerate(counts)]
    used = set()

    def take(lo, hi, score):
        inb = sorted([x for x in per if lo <= x['b'] <= hi], key=lambda x: -score(x))
        r = next((x for x in inb if x['i'] not in used), inb[0] if inb else None)
        if r is None:
            dist = lambda x: math.log(lo / x['b']) if x['b'] < lo else math.log(x['b'] / hi) if x['b'] > hi else 0
            r = sorted(per, key=lambda x: dist(x) + (x['i'] in used) * 0.15)[0]
        used.add(r['i'])
        m = math.ceil(r['b'] / hi) if r['b'] > hi else 1
        d = min(4, math.ceil(lo / r['b'])) if r['b'] < lo else 1
        return dict(n=r['n'], m=m, d=d)
    ring = dict(hatC=take(3, 16, lambda x: x['n']),
                clap=take(1, 4, lambda x: off(x['n']) - 0.3 * abs(math.log(x['b'] / 2))),
                hatO=take(2, 8, lambda x: off(x['n']) - 0.2 * abs(math.log(x['b'] / 4))),
                shaker=take(2, 16, lambda x: x['n']),
                rim=take(1, 5, lambda x: -abs(x['b'] - 2.5) + (1 if x['n'] % 2 else 0)),
                conga=take(1, 16, lambda x: -x['n']))
    ring['snare'] = ring['clap']
    pat = {'kick': [0, 4, 8, 12]}
    for d, r in ring.items():
        pos = [(k + j / r['d']) * bars / r['n'] for k in range(0, r['n'], r['m']) for j in range(r['d'])]
        pat[d] = sorted({round(p * 16) % S for p in pos})
    return pat


def load_kit(root, name):
    return [read_wav(os.path.join(root, d + '.wav') if name == 'generic' else os.path.join(root, name, d + '.wav'))[1] for d in DRUMS]


def make_reverb(seed=7):
    rng = np.random.default_rng(seed)
    irs = []
    for _ in range(2):
        ir = make_ir(rng, 1.25, 1.0, pre=0.018, er=(), bright=5500, build=0.02, low_cut=250)
        irs.append(signal.resample_poly(ir, 1, OS))
    return irs


def render(kit, pattern, bpm, bars, choke=True, swing=0.0, level=0.3, seed=1, lead=0.0):
    rng = np.random.default_rng(seed)
    step = 60 / bpm / 4
    n = int((lead + bars * 16 * step + 4.0) * SR)
    L, R, S = np.zeros(n), np.zeros(n), np.zeros(n)
    hits = []
    for b in range(bars):
        count = {}
        for d, steps in pattern.items():
            for s in steps: count[s] = count.get(s, 0) + 1
        for d, steps in pattern.items():
            i = DRUMS.index(d)
            for s in steps:
                t = lead + (b * 16 + s) * step + (swing * step / 2 if s % 2 else 0)
                v = min(9, PLAN[d] + (1 if count[s] > 2 else 0)) / 9
                hits.append((t, i, v))
    hits.sort()
    hat_times = [t for t, i, _ in hits if i == 3]
    for t, i, v in hits:
        buf = kit[i]
        rate = 1 + (0.003 if i == 0 else 0.016) * rng.uniform(-1, 1)
        m = int(len(buf) / rate)
        y = np.interp(np.arange(m) * rate, np.arange(len(buf)), buf)
        if i == 4 and choke:
            nxt = [h for h in hat_times if h > t]
            if nxt:
                c = int((nxt[0] - t) * SR)
                if c < m: y[c:] *= np.exp(-np.arange(m - c) / (0.006 * SR))
        a = int(round(t * SR)); m = min(m, n - a)
        g = v * level
        L[a:a + m] += y[:m] * g * (1 - PAN[i]); R[a:a + m] += y[:m] * g * (1 + PAN[i]); S[a:a + m] += y[:m] * g * SEND[i]
    # the drum bus: 3:1 above 0.3, fast attack, slow release, make-up, soft saturation (as BBBeat.render)
    atk, rel, thr = math.exp(-1 / (0.006 * SR)), math.exp(-1 / (0.16 * SR)), 0.3
    lv = np.maximum(np.abs(L), np.abs(R)); env = 0.0; g = np.empty(n)
    for j in range(n):
        x = lv[j]; env = atk * env + (1 - atk) * x if x > env else rel * env + (1 - rel) * x
        g[j] = (thr + (env - thr) / 3) / env * 1.2 if env > thr else 1.2
    L = np.tanh(L * g * 1.1) / 1.1; R = np.tanh(R * g * 1.1) / 1.1
    gr_db = 20 * np.log10(np.minimum(1.2, g) / 1.2)
    # the reverb (space 0.3: send 0.21)
    irL, irR = REV
    wl = signal.fftconvolve(S * 0.21, irL)[:n] * 0.5; wr = signal.fftconvolve(S * 0.21, irR)[:n] * 0.5
    yl, yr = L + wl, R + wr
    # the master limiter (0.7, 1.5 ms look-ahead, 0.25 s release) and soft clip
    pk = np.maximum(np.abs(yl), np.abs(yr)); need = np.minimum(1, 0.7 / np.maximum(pk, 1e-9))
    from scipy.ndimage import minimum_filter1d
    need = minimum_filter1d(need, int(0.0015 * SR) * 2 + 1)
    r = math.exp(-1 / (0.25 * SR)); cur = 1.0; G = np.empty(n)
    for j in range(n):
        cur = need[j] if need[j] < cur else r * cur + (1 - r) * need[j]; G[j] = cur
    yl, yr = np.tanh(yl * G), np.tanh(yr * G)
    return np.stack([yl, yr], 1), dict(gr_max=float(gr_db.min()), gr_mean=float(gr_db[gr_db < -0.1].mean() if (gr_db < -0.1).any() else 0),
                                       lim=float(20 * np.log10(G.min())))


def oneshots(kit, gap):
    parts = []
    for i, buf in enumerate(kit):
        y = buf * (PLAN[DRUMS[i]] / 9) * 0.3 * 1.2
        seg = np.zeros(int(gap * SR)); m = min(len(seg), len(buf)); seg[:m] = y[:m]
        if len(buf) > len(seg): seg[-int(0.05 * SR):] *= np.linspace(1, 0, int(0.05 * SR))
        parts.append(np.stack([seg * (1 - PAN[i]), seg * (1 + PAN[i])], 1))
    return np.concatenate(parts)


if __name__ == '__main__':
    root, out = sys.argv[1], sys.argv[2]
    names = sys.argv[3:] or ['generic', 'trance', 'techno', 'house', 'down', 'ambient']
    os.makedirs(out, exist_ok=True)
    REV = make_reverb()
    for nm in names:
        kit = load_kit(root, nm)
        bpm, ch, sw = BPM[nm], CHOKE.get(nm, True), SWING.get(nm, 0.0)
        a = oneshots(kit, 1.2 if nm == 'ambient' else 0.7)
        g1, s1 = render(kit, GROOVE[nm], bpm, 4, ch, sw, seed=3)
        g2, s2 = render(kit, ring_beat(RINGS[nm]), bpm, 4, ch, 0.0, seed=4)
        bar = int(4 * 16 * 60 / bpm / 4 * SR)
        g1 = g1[: bar + int(1.0 * SR)]; g1[-int(1.0 * SR):] *= np.linspace(1, 0, int(1.0 * SR))[:, None]
        g2 = g2[: bar + int(2.0 * SR)]; g2[-int(2.0 * SR):] *= np.linspace(1, 0, int(2.0 * SR))[:, None]
        sil = np.zeros((int(0.6 * SR), 2))
        full = np.concatenate([a, sil, g1, sil, g2]) * 1.4
        path = os.path.join(out, f'{nm}.wav')
        from scipy.io import wavfile
        wavfile.write(path, SR, (np.clip(full, -1, 1) * 32767).astype(np.int16))
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', path, '-b:a', '192k', os.path.join(out, f'{nm}.mp3')], check=True)
        rms = lambda y: 20 * np.log10(np.sqrt(np.mean(y ** 2)) + 1e-12)
        print(f'{nm:8s} groove rms {rms(g1):6.1f} dB  bus GR max {s1["gr_max"]:5.1f} mean {s1["gr_mean"]:5.1f}  limiter {s1["lim"]:5.1f} | '
              f'rings rms {rms(g2):6.1f} dB  GR max {s2["gr_max"]:5.1f}  limiter {s2["lim"]:5.1f}  pattern {ring_beat(RINGS[nm])}')
