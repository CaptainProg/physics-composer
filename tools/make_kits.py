"""The Bouncing Ring Composer's genre drum kits: one kit per broad genre, plus the generic kit for no genre.

Every sound is synthesised here from scratch (see kitdsp.py), so the kits are free to share. Each kit has its own room
and its own colouring, and each drum is levelled against the same drum in the generic kit (K-weighted loudness over the
loudest 100 ms), so switching genre changes the sound of the kit, not the balance of the mix.

  trance   bright and tight: a short psy kick with a click, a big bright clap and snare in a large room, crisp short
           hats, an FM zap for the rim, a tribal tom for the conga
  techno   the 909 family: a driven kick with a little rumble after it, gritty 6-bit hats, a 909 snare, clap, rim and
           tom, all in a small dark concrete room
  house    warm and round: a soft-edged kick, a classic clap over a lighter snare, smooth hats, a beaded shaker, a wood
           rim and a conga, through tape, in a warm room
  down     dusty and roomy: an acoustic-style kick and a cracking snare in a big dark room, a finger snap, cymbal-like
           hats, a seed shaker, a side-stick and a hand drum whose pitch rises, all through an old 12-bit sampler
  ambient  soft and far away: a sub heartbeat, a brushed snare, a distant clap, airy ticks, a shimmering mallet cymbal,
           a rain shaker, a wood block and a frame drum, in a long dark space

Usage: python3 make_kit2.py kit2 && python3 make_kits.py [kit_dir] [genre ...]
  writes the app's kit folder: the generic kit at its top (made by make_kit2.py, read from ./kit2), each genre's kit
  in a folder of its own (kit/trance/ and so on), each with a kit.js copy for pages opened from disk.
"""
import sys, os, json, base64
import numpy as np
from scipy import signal
from kitdsp import *

DRUMS = ['kick', 'snare', 'clap', 'hatC', 'hatO', 'shaker', 'rim', 'conga']
PLAN = dict(kick=8, snare=6, clap=7, hatC=5, hatO=5, shaker=3, rim=5, conga=4)   # the beat's level for each drum (of 9)
GENRES = ['trance', 'techno', 'house', 'down', 'ambient']
# each drum's level against the same drum in the generic kit (dB): the genres' own balance
OFFSET = {
    'trance':  dict(kick=0.0, snare=0.0, clap=+0.5, hatC=+1.0, hatO=+1.0, shaker=0.0, rim=0.0, conga=0.0),
    'techno':  dict(kick=0.0, snare=-0.5, clap=0.0, hatC=0.0, hatO=-0.5, shaker=-0.5, rim=0.0, conga=-0.5),
    'house':   dict(kick=0.0, snare=-2.0, clap=+0.5, hatC=+0.5, hatO=+1.0, shaker=+0.5, rim=0.0, conga=+0.5),
    'down':    dict(kick=-1.0, snare=+0.5, clap=-1.5, hatC=-1.0, hatO=-1.5, shaker=0.0, rim=0.0, conga=+0.5),
    'ambient': dict(kick=-4.5, snare=-4.0, clap=-4.0, hatC=-3.0, hatO=-4.0, shaker=-3.0, rim=-3.0, conga=-2.0),
}
TAIL_DB = dict(ambient=-64.0)
CHOKE = dict(ambient=False)            # the ambient "open hat" is a cymbal: the closed hat (a tick) doesn't cut it off


def burst_env(t, taps, tau, att_s=0.00015):
    env = np.zeros_like(t)
    for d, g in taps:
        tt = np.maximum(t - d, 0)
        env += g * (t >= d) * att(tt, att_s) * ex(tt, tau)
    return env


def after(t, d, tau):                  # a decay that starts at d
    return (t >= d) * ex(np.maximum(t - d, 0), tau)


# ------------------------------------------------------------------------------------------------------------- trance
def kit_trance(rng):
    ir = make_ir(rng, 1.25, 0.85, pre=0.014, bright=10500, build=0.02,
                 er=((0.0041, 0.45), (0.0083, 0.32), (0.0127, 0.25), (0.0189, 0.18), (0.0233, 0.12)))
    N = lambda t: rng.standard_normal(len(t))
    k = {}
    # kick: a psy kick. The sine falls from a snap (~370 Hz) through the knock (100-200 Hz in the first 10 ms) to 46 Hz;
    # it holds, then falls away by a quarter of a second, leaving the gaps for a rolling bass. A tick on top.
    t = t_axis(0.34)
    f = 46 + 62 * ex(t, 0.030) + 260 * ex(t, 0.0042)
    A = att(t, 0.0004) * hold_rel(t, 0.085, 0.17) * (0.86 + 0.14 * ex(t, 0.012))
    body = sat(osc(f) * A, 2.2)
    click = 0.65 * norm(band(N(t), 2200, 11000) * ex(t, 0.0009)) + 0.35 * np.sin(TAU * 2700 * t) * ex(t, 0.0016)
    x = lp(body + 0.24 * norm(click * att(t, 0.0001)), 11000)
    k['kick'] = room(x, ir, 0.012, tail=0.05, name='trance kick')
    # snare: a bright 909-style snare, two short falling tones under a wide band of noise with a snap, in the big room
    t = t_axis(0.8)
    bend = 1 + 0.25 * ex(t, 0.006)
    body = sat(norm(osc(200 * bend) * ex(t, 0.045) + 0.6 * osc(350 * bend) * ex(t, 0.03)) * att(t, 0.0003), 1.4)
    n = N(t)
    nz = band(n, 1600, 13000) * (0.7 * ex(t, 0.065) + 0.3 * ex(t, 0.16)) + 0.35 * norm(bpq(n, 6500, 1.0)) * ex(t, 0.03)
    x = sat(0.35 * body + 0.95 * norm(nz * att(t, 0.0003)), 1.5) * hold_rel(t, 0.45, 0.35)
    k['snare'] = room(x, ir, 0.30, tail=0.9, name='trance snare')
    # clap: two clappers, four claps between them in 24 ms, a short tail, a little of the bright room
    t = t_axis(0.8)
    env = burst_env(t, [(0, 0.75), (0.0072, 0.9), (0.0151, 0.8), (0.0236, 1.0)], 0.0026)
    tail = 0.45 * after(t, 0.0236, 0.055) * hold_rel(t, 0.18, 0.15)
    x = (bpq(N(t), 1250, 1.3) + 0.7 * bpq(N(t), 1900, 1.6)) * (env + tail)
    x = norm(x) + 0.18 * norm(hp(N(t), 5000) * env)
    k['clap'] = room(x, ir, 0.14, tail=0.5, name='trance clap')
    # hats: the six-oscillator source tuned a little up, high-passed hard, with a breath of noise; crisp and short
    t = t_axis(0.12)
    src = hp(bpq(metal808(t, rng, 1.02), 9000, 1.0), 6500, 4)
    x = (0.55 * norm(src) + 0.45 * norm(band(N(t), 6500, 14000))) * att(t, 0.00015) * ex(t, 0.018) * hold_rel(t, 0.03, 0.06)
    k['hatC'] = room(x, ir, 0.05, tail=0.25, name='trance hatC')
    t = t_axis(0.45)
    src = hp(bpq(metal808(t, rng, 1.02), 8500, 1.0), 6000, 4)
    x = (0.6 * norm(src) + 0.4 * norm(band(N(t), 6000, 14000))) * att(t, 0.0002) * ex(t, 0.11) * hold_rel(t, 0.18, 0.24)
    k['hatO'] = room(x, ir, 0.09, tail=0.5, name='trance hatO')
    # shaker: tight and bright, dense grains
    t = t_axis(0.16)
    E = att(t, 0.004) * after(t, 0.004, 0.03) + (t < 0.004) * att(t, 0.004)
    x = phisem(t, rng, E, 9000, 0.0006, [(6500, 2.0, 1.0), (11000, 1.5, 0.7)])
    k['shaker'] = room(hp(x, 5000) * hold_rel(t, 0.09, 0.07), ir, 0.04, tail=0.2, name='trance shaker')
    # rim: an FM zap, the psy percussion blip: a carrier diving from 2.6 kHz to 700 Hz, its modulator dying away
    t = t_axis(0.2)
    fc = 700 + 1900 * ex(t, 0.005)
    mod = np.sin(TAU * np.cumsum(1.5 * fc) / FS)
    x = np.sin(TAU * (np.cumsum(fc) - fc[0]) / FS + 2.5 * ex(t, 0.012) * mod) * att(t, 0.0001) * ex(t, 0.03)
    x = x + 0.25 * norm(hp(N(t), 3000)) * ex(t, 0.0005)
    k['rim'] = room(hp(sat(x, 1.3), 250), ir, 0.12, tail=0.6, name='trance rim')
    # conga: a tribal tom, a membrane whose pitch drops hard after the hit
    t = t_axis(1.0)
    x = modal(t, 155, [1, 1.594, 2.136, 2.296], [1, 0.35, 0.18, 0.12], [0.2, 0.09, 0.06, 0.05], 1 + 0.35 * ex(t, 0.025))
    x = contact(x, 0.0008)
    x = x + 0.3 * np.max(np.abs(x)) * norm(bpq(N(t), 1500, 1.2)) * ex(t, 0.003)
    k['conga'] = room(sat(norm(x), 1.6) * hold_rel(t, 0.5, 0.5), ir, 0.16, tail=0.8, name='trance conga')
    for d in k: k[d] = sat(norm(k[d]) * 0.9, 1.15)
    return k


# ------------------------------------------------------------------------------------------------------------- techno
def kit_techno(rng):
    ir = make_ir(rng, 0.75, 0.45, pre=0.008, bright=4500, build=0.008,
                 er=((0.0023, 0.6), (0.0049, 0.5), (0.0071, 0.42), (0.0106, 0.35), (0.0139, 0.3), (0.0181, 0.22)))
    N = lambda t: rng.standard_normal(len(t))
    k = {}
    # kick: a 909. A triangle shaped towards a sine, its pitch from 400 Hz down to 50, a long-ish decay, driven hard;
    # the attack's pulse and noise on top; then a low rumble (the kick's own reverb, distorted and kept below 150 Hz)
    t = t_axis(0.46)
    f = 50 + 150 * ex(t, 0.022) + 200 * ex(t, 0.004)
    A = att(t, 0.0003) * np.where(t < 0.025, 1.0, ex(np.maximum(t - 0.025, 0), 0.16)) * hold_rel(t, 0.22, 0.2)
    body = sat(np.sin(np.pi / 2 * tri(f)) * A, 2.6)
    pulse = lp((t < 0.0006).astype(float), 6000)
    click = 0.5 * norm(pulse) + 0.5 * norm(hp(N(t), 1200) * ex(t, 0.0025))
    irr = make_ir(rng, 0.9, 0.5, pre=0.0, er=(), bright=400, build=0.01)
    rum = signal.fftconvolve(lp(body, 200), irr)[: len(t)]
    rum = lp(hp(sat(norm(rum), 2.5), 35), 150)
    rum = rum * (t > 0.03) * att(np.maximum(t - 0.03, 0), 0.09) * hold_rel(t, 0.18, 0.22)
    x = lp(body + 0.18 * norm(click) + 10 ** (-16 / 20) * norm(rum), 7000)
    k['kick'] = room(x, ir, 0.02, tail=0.05, name='techno kick')
    # snare: a 909 snare, two triangle tones with a quick pitch drop, snappy noise, driven
    t = t_axis(0.8)
    bend = 1 + 0.4 * ex(t, 0.004)
    body = norm(tri(185 * bend) * ex(t, 0.05) + 0.6 * tri(330 * bend) * ex(t, 0.03)) * att(t, 0.0003)
    nz = band(N(t), 1000, 8000) * (0.8 * ex(t, 0.075) + 0.2 * ex(t, 0.15)) * att(t, 0.0003)
    k['snare'] = room(sat(0.6 * body + 0.85 * norm(nz), 2.2) * hold_rel(t, 0.45, 0.35), ir, 0.20, tail=0.6, name='techno snare')
    # clap: a 909 clap, three claps and a rattle
    t = t_axis(0.6)
    env = burst_env(t, [(0, 0.85), (0.011, 0.95), (0.022, 1.0)], 0.0032)
    tail = 0.45 * after(t, 0.022, 0.05) * hold_rel(t, 0.16, 0.14)
    x = norm(bpq(N(t), 1100, 1.0) * (env + tail)) + 0.25 * norm(hp(N(t), 2500) * (env + 0.4 * tail))
    k['clap'] = room(sat(norm(x), 1.6), ir, 0.10, tail=0.4, name='techno clap')

    # hats: as on the 909, a recorded hat held in a 6-bit ROM (coarse steps, gritty as it decays), shaped by the
    # machine's own envelope afterwards
    def rom(dur):
        t = t_axis(dur)
        m = 0.6 * metal808(t, rng, 1.0) + 0.4 * norm(N(t))
        raw = norm(hp(bpq(m, 9000, 0.9), 5500)) * ex(t, 0.25)
        return t, bitcrush(hold_at(raw * 0.95, FS / 6), 6)
    t, r = rom(0.16)
    x = r * att(t, 0.0002) * ex(t, 0.032) * hold_rel(t, 0.06, 0.09)
    k['hatC'] = room(sat(norm(lp(hp(x, 6000), 15000)), 1.3), ir, 0.04, tail=0.2, name='techno hatC')
    t, r = rom(0.7)
    x = r * att(t, 0.0002) * ex(t, 0.2) * hold_rel(t, 0.3, 0.35)
    k['hatO'] = room(sat(norm(lp(hp(x, 5500), 15000)), 1.3), ir, 0.06, tail=0.3, name='techno hatO')
    # shaker: dry and short
    t = t_axis(0.1)
    E = np.minimum(1, t / 0.0025) ** 2 * ex(np.maximum(t - 0.0025, 0), 0.022)
    x = phisem(t, rng, E, 12000, 0.0004, [(7000, 1.5, 1.0), (10500, 2.0, 0.6)])
    k['shaker'] = room(lp(hp(x, 5500), 12000) * hold_rel(t, 0.06, 0.04), ir, 0.02, tail=0.1, name='techno shaker')
    # rim: the 909 rim shot, two resonances and a click, clipped
    t = t_axis(0.12)
    x = contact(modal(t, 1, [1700, 470], [1.0, 0.7], [0.006, 0.011]), 0.0001)
    x = x + 0.5 * norm(hp(N(t), 2000)) * ex(t, 0.0004)
    k['rim'] = room(hp(sat(x * att(t, 0.00008), 3.0), 250), ir, 0.18, tail=0.5, name='techno rim')
    # conga: a 909 mid tom
    t = t_axis(0.9)
    f = 128 + 60 * ex(t, 0.04)
    x = (0.85 * osc(f) + 0.15 * tri(f)) * att(t, 0.0005) * ex(t, 0.18)
    x = x + 0.25 * norm(lp(N(t), 2500)) * ex(t, 0.012)
    k['conga'] = room(sat(norm(x), 1.8) * hold_rel(t, 0.45, 0.45), ir, 0.15, tail=0.6, name='techno conga')
    for d in k: k[d] = sat(norm(k[d]) * 0.9, 1.4)
    return k


# -------------------------------------------------------------------------------------------------------------- house
def kit_house(rng):
    ir = make_ir(rng, 0.65, 0.38, pre=0.010, bright=6500, build=0.012,
                 er=((0.0035, 0.45), (0.0068, 0.35), (0.0102, 0.28), (0.0151, 0.2)))
    N = lambda t: rng.standard_normal(len(t))
    k = {}
    # kick: round and warm: a softer edge, a slower pitch fall to 53 Hz, a felt thud for a click, through tape
    t = t_axis(0.5)
    f = 53 + 70 * ex(t, 0.045) + 110 * ex(t, 0.008)
    A = att(t, 0.0012) * np.where(t < 0.03, 1.0, ex(np.maximum(t - 0.03, 0), 0.17)) * hold_rel(t, 0.3, 0.17)
    x = osc(f) * A + 0.10 * norm(lp(N(t), 3000) * ex(t, 0.002))
    k['kick'] = room(lp(tape(norm(x), 1.6, 0.08, 9000, 60, 0.0), 6000), ir, 0.03, tail=0.05, name='house kick')
    # snare: light and warm, to sit under the clap
    t = t_axis(0.8)
    bend = 1 + 0.15 * ex(t, 0.008)
    body = osc(210 * bend) * ex(t, 0.05) + 0.5 * osc(360 * bend) * ex(t, 0.03)
    nz = band(N(t), 1500, 10000) * (0.7 * ex(t, 0.06) + 0.3 * ex(t, 0.14))
    x = (0.5 * norm(body) + 0.8 * norm(nz)) * att(t, 0.0008) * hold_rel(t, 0.4, 0.35)
    k['snare'] = room(tape(x, 1.5, 0.06, 13000), ir, 0.22, tail=0.6, name='house snare')
    # clap: the classic house clap, four claps and a warm tail
    t = t_axis(0.9)
    env = burst_env(t, [(0, 0.8), (0.0095, 0.95), (0.0195, 0.85), (0.031, 1.0)], 0.0032)
    tail = 0.45 * after(t, 0.031, 0.06) * hold_rel(t, 0.18, 0.16)
    x = norm(bpq(N(t), 1050, 1.0) * (env + tail)) + 0.35 * norm(bpq(N(t), 2200, 1.4) * (env + 0.7 * tail))
    k['clap'] = room(tape(norm(x), 1.4, 0.05, 12000), ir, 0.12, tail=0.45, name='house clap')
    # hats: mostly noise, darker and smoother; the open one is the off-beat "tss"
    t = t_axis(0.14)
    m = hp(bpq(metal808(t, rng, 0.98), 8500, 1.0), 6000)
    x = (0.7 * norm(band(N(t), 6000, 11000)) + 0.3 * norm(m)) * att(t, 0.0004) * ex(t, 0.035) * hold_rel(t, 0.06, 0.07)
    k['hatC'] = room(tape(x, 1.2, 0.03, 14000), ir, 0.05, tail=0.2, name='house hatC')
    t = t_axis(0.42)
    m = hp(bpq(metal808(t, rng, 0.98), 8500, 1.0), 6500)
    x = (0.75 * norm(band(N(t), 6500, 12000)) + 0.25 * norm(m)) * att(t, 0.0015) * ex(t, 0.25) * hold_rel(t, 0.08, 0.24)
    k['hatO'] = room(tape(x, 1.2, 0.03, 14000), ir, 0.08, tail=0.4, name='house hatO')
    # shaker: a beaded shaker, a little swell into the "ch"
    t = t_axis(0.16)
    E = att(t, 0.009) * (t < 0.009) + after(t, 0.009, 0.025)
    x = hp(phisem(t, rng, E, 7000, 0.0008, [(3400, 1.6, 0.8), (7000, 1.8, 1.0)]), 2500)
    x = x + 0.3 * np.max(np.abs(x)) * norm(band(N(t), 8000, 14000)) * E
    k['shaker'] = room(tape(x * hold_rel(t, 0.06, 0.06), 1.2, 0.03, 13000), ir, 0.06, tail=0.3, name='house shaker')
    # rim: wood: a stick on a hard block, two partials and a little of the low rim
    t = t_axis(0.2)
    x = contact(modal(t, 1, [1100, 2650, 455], [1.0, 0.5, 0.35], [0.028, 0.012, 0.02]), 0.0004)
    x = x + 0.2 * np.max(np.abs(x)) * norm(lp(N(t), 6000)) * ex(t, 0.0005)
    k['rim'] = room(tape(norm(x), 1.4, 0.05, 12000), ir, 0.15, tail=0.5, name='house rim')
    # conga: an open tone around 330 Hz, the skin's partials, a soft hand, a touch of slap
    t = t_axis(0.9)
    x = modal(t, 330, [1, 1.52, 1.98, 2.44, 3.04], [1, 0.3, 0.22, 0.12, 0.07], [0.16, 0.07, 0.05, 0.035, 0.025],
              1 + 0.06 * ex(t, 0.015))
    x = contact(x, 0.0015)
    x = x + 0.18 * np.max(np.abs(x)) * norm(bpq(N(t), 1800, 1.2)) * ex(t, 0.0025)
    k['conga'] = room(tape(norm(x), 1.3, 0.05, 12000) * hold_rel(t, 0.45, 0.45), ir, 0.12, tail=0.6, name='house conga')
    for d in k: k[d] = sat(norm(k[d]) * 0.9, 1.1)
    return k


# --------------------------------------------------------------------------------------------------------- downtempo
def kit_down(rng):
    ir = make_ir(rng, 1.15, 0.6, pre=0.018, bright=3800, build=0.02,
                 er=((0.0052, 0.5), (0.0097, 0.38), (0.0143, 0.3), (0.0216, 0.22), (0.0288, 0.16)))
    N = lambda t: rng.standard_normal(len(t))
    lofi = lambda x: tape(sampler(x, FS / 7, 12, 16000, 11000), 1.5, 0.07, 12000, 90, 1.5)
    k = {}
    # kick: an acoustic-style kick, as if sampled from a record: skin, felt beater, a shell that booms, the room
    t = t_axis(0.55)
    f = 56 + 30 * ex(t, 0.05) + 70 * ex(t, 0.008)
    body = osc(f) * att(t, 0.001) * ex(t, 0.13) * hold_rel(t, 0.25, 0.2) + 0.18 * osc(1.59 * f) * ex(t, 0.05) * att(t, 0.001)
    beater = norm(lp(N(t), 2500) * ex(t, 0.0025))
    x = sat(norm(body) + 0.12 * beater + 0.15 * norm(bpq(beater, 95, 5)), 1.8)       # (fat: squashed a little on the way in)
    k['kick'] = lofi(room(x, ir, 0.10, tail=0.4, name='down kick'))
    # snare: a real snare's head (its partials, a stick), the crack, the wires, a lot of the big dark room
    t = t_axis(1.0)
    mem = contact(modal(t, 182, [1, 1.594, 2.136, 2.296, 2.653, 2.918], [1, 0.6, 0.45, 0.4, 0.3, 0.25],
                        [0.09, 0.06, 0.045, 0.04, 0.03, 0.028], 1 + 0.08 * ex(t, 0.01)), 0.0005)
    crack = hp(N(t), 1500) * ex(t, 0.004)
    wires = band(N(t), 2000, 7000) * (0.7 * ex(t, 0.08) + 0.3 * ex(t, 0.18)) * att(t, 0.001)
    x = sat(0.8 * norm(mem) + 0.7 * norm(crack) + 0.6 * norm(wires), 1.4) * hold_rel(t, 0.5, 0.45)
    k['snare'] = lp(lofi(room(x, ir, 0.35, tail=1.0, name='down snare')), 8500)
    # clap: a finger snap: the crack of the finger on the palm and the little cavity's pop
    t = t_axis(0.25)
    n = N(t)
    tr = (hp(n, 1500) + 0.8 * norm(bpq(n, 6000, 1.2))) * att(t, 0.0001) * ex(t, 0.0018)
    pop = contact(modal(t, 1, [2300, 1350, 3600], [1, 0.6, 0.35], [0.005, 0.007, 0.003]), 0.0002)
    k['clap'] = lofi(room(1.1 * norm(tr) + 0.8 * norm(pop), ir, 0.12, tail=0.5, name='down clap'))
    # hats: dusty: an acoustic hat's noise and dense partials, the stick's tick, darkened by the sampler
    t = t_axis(0.16)
    cloud = partial_cloud(t, rng, 80, 4000, 12000, 0.02, 0.05, tilt=0.2)
    x = (0.5 * norm(cloud) + 0.5 * norm(band(N(t), 5000, 10000))) * att(t, 0.0003) * ex(t, 0.03) * hold_rel(t, 0.08, 0.07)
    x = x + 0.06 * norm(bpq(N(t), 1500, 2.0) * ex(t, 0.002))
    k['hatC'] = lp(lofi(room(x, ir, 0.08, tail=0.3, name='down hatC')), 9000)
    t = t_axis(0.9)
    cloud = partial_cloud(t, rng, 160, 3500, 11000, 0.25, 0.6, tilt=0.2)
    x = (0.6 * norm(cloud) + 0.4 * norm(band(N(t), 4000, 10000) * ex(t, 0.25))) * att(t, 0.0005) * hold_rel(t, 0.45, 0.45)
    k['hatO'] = lp(lofi(room(x, ir, 0.10, tail=0.4, name='down hatO')), 8500)
    # shaker: seeds in a dry pod: fewer, longer grains, lower
    t = t_axis(0.28)
    E = att(t, 0.012) * (t < 0.012) + after(t, 0.012, 0.06)
    x = hp(phisem(t, rng, E, 3500, 0.0012, [(2600, 1.8, 1.0), (5000, 2.0, 0.7)]), 1500) * hold_rel(t, 0.18, 0.1)
    k['shaker'] = lofi(room(x, ir, 0.08, tail=0.3, name='down shaker'))
    # rim: a side-stick, hollow and woody, with plenty of room (it's the dub snare)
    t = t_axis(0.3)
    x = contact(modal(t, 1, [520, 1650, 2900, 190], [1, 0.6, 0.25, 0.15], [0.03, 0.015, 0.008, 0.04]), 0.0003)
    x = x + 0.4 * np.max(np.abs(x)) * norm(hp(N(t), 3000)) * ex(t, 0.0006)
    k['rim'] = lofi(room(x, ir, 0.25, tail=0.9, name='down rim'))
    # conga: a hand drum's bass stroke, the heel pressing in so the pitch rises (as on a tabla's bayan)
    t = t_axis(1.4)
    glide = (1 + 0.25 * (1 - ex(t, 0.09))) * (1 + 0.1 * ex(t, 0.008))
    x = contact(modal(t, 92, [1, 1.6, 2.1, 2.6], [1, 0.25, 0.15, 0.08], [0.28, 0.12, 0.08, 0.05], glide), 0.002)
    x = x + 0.25 * np.max(np.abs(x)) * norm(bpq(N(t), 1300, 1.5)) * ex(t, 0.004)
    k['conga'] = lofi(room(x * hold_rel(t, 0.8, 0.6), ir, 0.15, tail=0.6, name='down conga'))
    return k


# ------------------------------------------------------------------------------------------------------------ ambient
def kit_ambient(rng):
    ir = make_ir(rng, 2.6, 1.4, pre=0.028, bright=3600, build=0.06, dur=3.4,
                 er=((0.011, 0.3), (0.019, 0.22), (0.027, 0.16)))
    N = lambda t: rng.standard_normal(len(t))
    k = {}
    # kick: a soft sub heartbeat; no click, but enough of its overtones and a felt thump to be heard on small
    # speakers; only its upper part goes into the space
    t = t_axis(2.0)
    f = 45 + 22 * ex(t, 0.07)
    A = att(t, 0.007) * hold_rel(t, 1.2, 0.8)
    x = osc(f) * ex(t, 0.33) + 0.25 * osc(2 * f) * ex(t, 0.12) + 0.1 * osc(3 * f) * ex(t, 0.06)
    x = lp(x * A + 0.1 * norm(lp(N(t), 300) * ex(t, 0.008)) * att(t, 0.002), 600)
    wet = fit(signal.fftconvolve(hp(x, 150), ir), len(x) + int(0.8 * FS))
    k['kick'] = fit(x, len(wet)) + 0.06 * norm(wet) * np.max(np.abs(x))
    # snare: a brush: a swish of bristles with a soft tap of the head under it, far off
    t = t_axis(0.8)
    g = lp(np.abs(N(t)), 300)
    swish = band(N(t), 1200, 7000) * att(t, 0.004) * ex(t, 0.11) * (0.7 + 0.6 * norm(g))
    thump = contact(modal(t, 190, [1, 1.594, 2.136], [1, 0.5, 0.3], [0.06, 0.04, 0.03]), 0.003)
    x = lp(0.8 * norm(swish) + 0.3 * norm(thump), 7000) * hold_rel(t, 0.45, 0.35)
    k['snare'] = room(x, ir, 0.5, tail=2.2, name='ambient snare')
    # clap: a soft clap, mostly heard through the space
    t = t_axis(0.6)
    env = burst_env(t, [(0, 0.7), (0.006, 1.0), (0.013, 0.8)], 0.004, 0.0003)
    x = lp(bpq(N(t), 950, 0.9) * (env + 0.35 * after(t, 0.013, 0.05)), 4000) * hold_rel(t, 0.18, 0.15)
    k['clap'] = room(x, ir, 0.2, tail=1.0, name='ambient clap')
    # hats: an airy tick; and for the open hat a mallet on a cymbal, shimmering away
    t = t_axis(0.08)
    k['hatC'] = room(band(N(t), 7000, 13000) * att(t, 0.0008) * ex(t, 0.012), ir, 0.35, tail=1.6, name='ambient hatC')
    t = t_axis(2.6)
    cloud = partial_cloud(t, rng, 200, 3000, 10000, 0.6, 1.6, tilt=0.2)
    x = (0.75 * norm(cloud) + 0.25 * norm(band(N(t), 3000, 9000) * ex(t, 0.5))) * att(t, 0.012) * hold_rel(t, 1.2, 1.3)
    k['hatO'] = room(lp(x, 9000), ir, 0.3, tail=1.5, name='ambient hatO')
    # shaker: rain: a few dozen drops, each a small rising ping
    t = t_axis(0.8)
    env = (att(t, 0.04) * (t < 0.04) + after(t, 0.04, 0.18)) * hold_rel(t, 0.45, 0.35)
    x = drops(t, rng, 45, 2000, 7000, env + 1e-9, tau=(0.003, 0.007), chirp=0.3)
    x = x + 0.1 * np.max(np.abs(x)) * norm(hp(N(t), 4000)) * env
    k['shaker'] = room(x, ir, 0.35, tail=1.8, name='ambient shaker')
    # rim: a soft mallet on a wood block
    t = t_axis(0.4)
    x = lp(contact(modal(t, 1, [680, 1830, 3400], [1, 0.45, 0.15], [0.05, 0.02, 0.01]), 0.0007), 5000)
    k['rim'] = room(x, ir, 0.45, tail=2.0, name='ambient rim')
    # conga: a deep frame drum, struck with the hand, its gut snare buzzing against the skin
    t = t_axis(2.4)
    bend = 1 + 0.05 * ex(t, 0.03)
    x = contact(modal(t, 82, [1, 1.594, 2.136, 2.296, 2.653], [1, 0.45, 0.3, 0.25, 0.15], [0.45, 0.22, 0.15, 0.12, 0.09], bend), 0.004)
    buzz = lp(band(N(t), 1500, 4000), 3500, 4) * np.abs(np.sin(TAU * np.cumsum(82 * bend) / FS)) ** 4 * ex(t, 0.45) * att(t, 0.003)
    k['conga'] = room((norm(x) + 0.12 * norm(buzz)) * hold_rel(t, 1.3, 1.1), ir, 0.3, tail=1.5, name='ambient conga')
    return k


KITS = dict(trance=kit_trance, techno=kit_techno, house=kit_house, down=kit_down, ambient=kit_ambient)
SEEDS = dict(trance=101, techno=202, house=303, down=404, ambient=505)


# ------------------------------------------------------------------------------------------------------------ levels
def bake_generic(src, dst):
    """The generic kit as it has sounded in the app: the engine used to darken each drum by its beat level (a one-pole
    low-pass), and no longer does at the normal level, so that darkening goes into the files themselves."""
    out = {}
    for d in DRUMS:
        sr, y = read_wav(os.path.join(src, d + '.wav'))
        fc = 16000 if d == 'kick' else 1500 + 17000 * (PLAN[d] / 9) ** 1.6
        a = 1 - np.exp(-2 * np.pi * min(fc, 0.45 * sr) / sr)
        y = signal.lfilter([a], [1, -(1 - a)], y)
        write_wav(os.path.join(dst, d + '.wav'), y)
        out[d] = y
    return out


def kit_js(name, folder):
    """The kit as base64 in a script, for pages opened from disk (where the browser won't fetch the files)."""
    lines = [f'// The {name} drum kit as base64 WAV files: a fallback for pages that cannot fetch kit files.',
             f'(self.BB_KITS = self.BB_KITS || {{}})[{json.dumps(name)}] = {{']
    for d in DRUMS:
        with open(os.path.join(folder, d + '.wav'), 'rb') as fh:
            lines.append(f'  {d}: "{base64.b64encode(fh.read()).decode()}",')
    lines.append('};\n')
    with open(os.path.join(folder, 'kit.js'), 'w') as fh:
        fh.write('\n'.join(lines))


def build(out, genres, ref):
    report = {}
    for g in genres:
        kit = KITS[g](np.random.default_rng(SEEDS[g]))
        report[g] = {}
        for d in DRUMS:
            y = finish(kit[d], TAIL_DB.get(g, -60.0))
            y = y / np.max(np.abs(y)) * 0.5
            target = ref[d] + OFFSET[g][d]
            y = y * 10 ** ((target - loudness(y)) / 20)
            cap = 0.98 if d == 'kick' else 0.95
            limited = False
            if np.max(np.abs(y)) > cap:
                y = limit_peak(y, cap); limited = True
                y = y * 10 ** ((target - loudness(y)) / 20)          # (once more: the limiter takes a little off)
                if np.max(np.abs(y)) > cap: y = limit_peak(y, cap)
            write_wav(os.path.join(out, g, d + '.wav'), y)
            report[g][d] = dict(describe(y), limited=limited, target=target)
        kit_js(g, os.path.join(out, g))
    return report


if __name__ == '__main__':
    out = sys.argv[1] if len(sys.argv) > 1 else 'kit'
    genres = sys.argv[2:] or GENRES
    gen = bake_generic(os.environ.get('GENERIC_SRC', 'kit2'), out)
    kit_js('generic', out)
    ref = {d: loudness(gen[d]) for d in DRUMS}
    print('generic  ' + '  '.join(f'{d} {ref[d]:6.1f}' for d in DRUMS))
    rep = build(out, genres, ref)
    for g in genres:
        print(f'--- {g}')
        for d in DRUMS:
            r = rep[g][d]
            print(f"  {d:6s} {r['dur']:5.2f} s  peak {r['peak']:.2f}  LUFS {r['lufs']:6.1f} (target {r['target']:6.1f})  "
                  f"centroid {r['cen']:6.0f} Hz  onset {r['onset_ms']:4.1f} ms  crest {r['crest']:4.1f} dB{'  LIMITED' if r['limited'] else ''}")
