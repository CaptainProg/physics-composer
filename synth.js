// Shared by the page (visuals) and the AudioWorklet (sound), so both see exactly the same balls.
//
// BBModel: where every ball is in its bounce at sim time t, including perturbations.
//   phase(ball) = bounces_of_its_ring * t / T  (+ drift)  + offset(ball)
//   A ball touches the floor whenever its phase passes a whole number.
//   offset(ball) = held twist * angle(ball) + sum of kicks (pokes, shakes, drag-twists) that can heal.
// BBSynth: the "Pure equation" patch is a bank of resonators, one note per ring, left and right: every ball strikes its
//   ring's resonator at the exact sample it lands, so the output is exactly the equation
//   s(t) = G * sum over balls of a_r * K_r(time since that ball last landed). Other patches play the same landings as
//   note events on a polyphonic synthesiser. BBBeat plays drum samples on the same clock; BBFX adds echo and reverb.

class BBModel {
  constructor() { this.N = 0; this.NR = 0; this.kicks = []; }

  apply(m) {
    switch (m.cmd) {
      case 'setup': {
        this.T = m.T; this.nb = m.nb; this.NR = m.nb.length;
        this.ring = m.ring; this.gx = m.gx; this.gy = m.gy; this.theta = m.theta; this.N = m.ring.length;
        this.off = new Float32Array(this.N);
        this.kicks = [];
        this.tw = {from: m.twist || 0, to: m.twist || 0, t0: 0, dur: 0};
        this.u = Float64Array.from({length: this.NR}, (_, i) => { const x = Math.sin((i + 1) * 12.9898) * 43758.5453; return 2 * (x - Math.floor(x)) - 1; });
        this.acc = new Float64Array(this.NR);
        this.dr = {d: m.drift || 0, anchor: 0, calm: Infinity};
        break;
      }
      case 'twist':
        this.tw = {from: this.twistAt(m.t), to: m.to, t0: m.t, dur: m.dur};
        break;
      case 'drift': {
        const fade = this.accFade(m.t);
        for (let i = 0; i < this.NR; i++) this.acc[i] = this.acc[i] * fade + this.dr.d * this.u[i] * this.nb[i] * (m.t - this.dr.anchor) / this.T;
        this.dr = {d: m.d, anchor: m.t, calm: m.d === 0 ? m.t : Infinity};
        break;
      }
      case 'counts': {                           // new bounce counts for the same rings (floor, centre ring, speed-up): no restart.
        const t = m.t;                           // Each ring's phase becomes nb * t / T, where it would be had it always had this
        if (this.dr.d) {                         // count, so every ring still meets the others at the end of the cycle; the drift
          for (let i = 0; i < this.NR; i++) this.acc[i] += this.dr.d * this.u[i] * this.nb[i] * (t - this.dr.anchor) / this.T;
          this.dr = {...this.dr, anchor: t};     // so far is folded in first, so it carries on smoothly
        }
        this.nb = Array.from(m.nb);
        break;
      }
      case 'kick': this.kicks.push(this.makeKick(m)); break;
      case 'calm': for (const k of this.kicks) k.calm = Math.min(k.calm, m.t); break;
      case 'tempo': {                            // a new tempo or cycle length: T and every stored time scale by k, so each
        const k = m.k;                           // ball's phase (a function of t / T) carries on exactly, with no restart
        this.T *= k;
        this.tw = {...this.tw, t0: this.tw.t0 * k, dur: this.tw.dur * k};
        this.dr = {...this.dr, anchor: this.dr.anchor * k, calm: this.dr.calm * k};
        for (const kk of this.kicks) { kk.t0 *= k; kk.tau *= k; kk.calm *= k; }
        break;
      }
      case 'restore':                            // copy the page's current perturbation state (when sound starts late)
        this.tw = m.tw; this.dr = m.dr; this.acc = Float64Array.from(m.acc); this.kicks = m.kicks; break;
    }
  }

  makeKick(m) {
    const w = new Float32Array(this.N);
    if (m.kind === 'poke') {
      const s2 = 2 * m.sigma * m.sigma;
      for (let b = 0; b < this.N; b++) w[b] = Math.exp(-((this.gx[b] - m.x) ** 2 + (this.gy[b] - m.y) ** 2) / s2);
    } else if (m.kind === 'shake') {
      let s = m.seed >>> 0;
      for (let b = 0; b < this.N; b++) { s = (s * 1664525 + 1013904223) >>> 0; w[b] = s / 2147483648 - 1; }
    } else {
      w.set(this.theta);                        // drag-twist: offset grows with angle around the centre
    }
    return {t0: m.t, tau: m.tau, amp: m.amp, ramp: m.kind !== 'twist', calm: Infinity, w, src: m};   // (src: the message it came from, so a second view can rebuild it)
  }

  twistAt(t) {
    const tw = this.tw;
    if (tw.dur <= 0) return t >= tw.t0 ? tw.to : tw.from;
    if (t <= tw.t0) return tw.from;
    if (t >= tw.t0 + tw.dur) return tw.to;
    const s = (t - tw.t0) / tw.dur;
    return tw.from + (tw.to - tw.from) * s * s * (3 - 2 * s);
  }

  kickFactor(k, t) {
    const dt = t - k.t0;
    if (dt < 0) return 0;
    let f = k.amp;
    if (k.ramp) f *= 1 - Math.exp(-dt / 0.08);   // a push, not a teleport
    if (k.tau > 0) f *= Math.exp(-dt / k.tau);     // healing
    if (t > k.calm) f *= Math.exp(-(t - k.calm) / 0.4);
    return f;
  }

  prune(t) {
    this.kicks = this.kicks.filter(k => t - k.t0 < 0.5 || Math.abs(this.kickFactor(k, t)) > 1e-3);
  }

  accFade(t) { return t > this.dr.calm ? Math.exp(-(t - this.dr.calm) / 0.6) : 1; }

  ringBase(i, t) {
    return this.nb[i] * t / this.T + this.acc[i] * this.accFade(t) + this.dr.d * this.u[i] * this.nb[i] * (t - this.dr.anchor) / this.T;
  }

  offsets(t, out) {
    const tw = this.twistAt(t), th = this.theta, N = this.N;
    for (let b = 0; b < N; b++) out[b] = tw * th[b];
    for (const k of this.kicks) {
      const f = this.kickFactor(k, t);
      if (f === 0) continue;
      const w = k.w;
      for (let b = 0; b < N; b++) out[b] += f * w[b];
    }
    return out;
  }

  perturbed(t) {
    return Math.abs(this.twistAt(t)) > 0.02 || this.dr.d > 0 || this.kicks.some(k => Math.abs(this.kickFactor(k, t)) > 0.02)
      || (this.accFade(t) > 0.02 && this.acc.some(a => Math.abs(a) > 0.02));
  }

  coherence(t, tmp) {
    this.offsets(t, tmp);
    let re = 0, im = 0;
    const base = Array.from({length: this.NR}, (_, i) => this.ringBase(i, t));
    for (let b = 0; b < this.N; b++) { const p = 2 * Math.PI * (base[this.ring[b]] + tmp[b]); re += Math.cos(p); im += Math.sin(p); }
    return Math.hypot(re, im) / this.N;
  }
}

// Output quantisation: the nearest point of a (possibly swung) grid, moved there by `strength`.
// q = {g: grid step in seconds, strength: 0..1, swing: 0..1 (delays every second grid point by swing * g / 2)}
function quantiseTime(t, q) {
  if (!q || !(q.g > 0)) return t;
  const g = q.g, sw = q.swing * g / 2, c = 2 * g * Math.floor(t / (2 * g));
  let best = c - g + sw;
  for (const p of [c, c + g + sw, c + 2 * g]) if (Math.abs(p - t) < Math.abs(best - t)) best = p;
  return t + q.strength * (best - t);
}

function nz(j, seed) { const x = Math.sin((j + seed) * 12.9898) * 43758.5453; return 2 * (x - Math.floor(x)) - 1; }   // repeatable noise
function sat(x) { return x <= -3 ? -1 : x >= 3 ? 1 : x * (27 + x * x) / (27 + 9 * x * x); }                           // soft saturation
function softClip(x) { const a = x < 0 ? -x : x; if (a <= 0.8) return x; const y = 0.8 + 0.2 * Math.tanh((a - 0.8) / 0.2); return x < 0 ? -y : y; }

// ---- the beat: samples (one per slot, loaded by the page) on the balls' clock; the sub is synthesised on the key's root
const DRUMS = ['kick', 'snare', 'clap', 'hatC', 'hatO', 'shaker', 'rim', 'conga', 'sub'];
const DRUM_PAN = [0, 0, 0, 0.2, 0.15, -0.3, -0.2, 0.3, 0];        // left -1 .. right +1 (linear: gains 1 - p and 1 + p)
const DRUM_SEND = [0, 0.5, 0.3, 0.12, 0.22, 0.2, 0.45, 0.3, 0];   // how much of each drum goes to the reverb
function subSound(sr, hz) {
  return Float32Array.from({length: Math.round(2 * sr)}, (_, j) => { const t = j / sr; return 0.55 * Math.sin(2 * Math.PI * hz * t) * Math.min(1, t / 0.012) * Math.exp(-t / 0.55); });
}
class BBBeat {
  constructor(sr) { this.sr = sr; this.on = false; this.voices = []; this.kit = new Array(DRUMS.length).fill(null); this.subHz = 0; this.human = 0; this.level = 0.3; this.choke = true; this.nom = null; }
  setSample(slot, data) { this.kit[slot] = data; }
  // a whole kit at once (the genre's own, or the generic one): hits already sounding finish on the old samples
  setKit(data, choke) { for (let i = 0; i < 8; i++) if (data[i]) this.kit[i] = data[i]; this.choke = choke !== false; }
  configure(m) {
    this.on = !!(m && m.on);
    if (!this.on) return;
    Object.assign(this, {step: m.step, spb: m.spb || 16, bars: m.bars, swing: m.swing, level: m.level, rows: m.rows, fill: m.fill, human: m.human || 0, nom: m.nom || null});
    if (m.subHz !== this.subHz) { this.subHz = m.subHz; this.kit[8] = subSound(this.sr, m.subHz); }
  }
  // patterns (spb steps a bar: 16 for the old 2-bar patterns, finer for the rings' beat) restart with every cycle (or every
  // 4 bars for a 1-bar cycle); the cycle's last bar plays the fill
  pattern(k) {
    const P = this.spb || 16, b = Math.floor(k / P), st = ((k % P) + P) % P, ph = this.bars >= 2 ? this.bars : 4, cb = ((b % ph) + ph) % ph;
    if (cb === ph - 1 && this.fill) return [this.fill, st];
    return [this.rows, (cb * P + st) % this.rows[0].length];
  }
  hitTime(k, i) {
    const g = this.step;
    let t = k * g + ((((k % 2) + 2) % 2) === 1 ? this.swing * g / 2 : 0);
    if (this.human > 0 && i !== 0 && i !== 8) t += this.human * 0.008 * nz(k * 16 + i, 17.17);     // kick and sub stay tight
    return t;
  }
  hitVel(k, i, v) { return this.human > 0 ? v * (1 + this.human * (i === 0 || i === 8 ? 0.1 : 0.3) * nz(k * 16 + i, 29.31)) : v; }
  // No two hits are quite the same: each plays a touch higher or lower (struck skins and cymbals never repeat exactly).
  // A hit softer than the drum's usual level (nom, from the page) is darker, as on a real drum; at its usual level or
  // above, the sample plays as it was made (each kit is made for its genre, so nothing is taken off it).
  trigger(i, at, v, seed = 0) {
    const buf = this.kit[i];
    if (!buf || !(v > 0)) return;
    if (i === 3 && this.choke) for (const vc of this.voices) if (vc.i === 4 && vc.chokeAt < 0 && vc.wait <= at) vc.chokeAt = at;   // closed hat chokes the open hat
    const p = DRUM_PAN[i], vn = Math.min(1, v / Math.max(0.05, this.level)), nom = this.nom && i < 8 ? this.nom[i] : 0;
    const rel = nom > 0 ? vn / nom : 1, fc = i === 8 || rel >= 0.999 ? 0 : 1500 + 18500 * rel ** 1.6;
    const rate = 1 + (i === 0 || i === 8 ? 0.003 : 0.016) * nz(seed, 3.71);
    this.voices.push({buf, i, wait: at, p: 0, rate, lpA: fc ? 1 - Math.exp(-2 * Math.PI * Math.min(fc, 0.45 * this.sr) / this.sr) : 1, lpY: 0,
      gl: v * (1 - p), gr: v * (1 + p), send: v * DRUM_SEND[i], chokeAt: -1, fade: 1});
  }
  audition(i) { this.trigger(i, 0, 0.7, Math.random() * 1000); }
  hits(t0, t1) {                            // the hits in [t0, t1) as {t, i, v}, without playing them (for the picture)
    const out = [];
    if (!this.on || !this.rows) return out;
    const g = this.step;
    for (let k = Math.floor((t0 - g - 0.01) / g); k * g < t1 + g; k++) {
      const [rows, st] = this.pattern(k);
      for (let i = 0; i < rows.length; i++) {
        const v0 = rows[i][st];
        if (!(v0 > 0)) continue;
        const t = this.hitTime(k, i);
        if (t >= t0 && t < t1) out.push({t, i, v: this.hitVel(k, i, v0) * this.level});
      }
    }
    return out;
  }
  render(L, R, S, n, t0, running) {
    const sr = this.sr, t1 = t0 + n / sr;
    if (this.on && running && this.rows) {
      const g = this.step, margin = g + 0.01, hits = [];
      for (let k = Math.floor((t0 - margin) / g); k * g < t1 + margin; k++) {
        const [rows, st] = this.pattern(k);
        for (let i = 0; i < rows.length; i++) {
          const v0 = rows[i][st];
          if (!(v0 > 0)) continue;
          const at = Math.floor((this.hitTime(k, i) - t0) * sr + 0.5);
          if (at < 0 || at >= n) continue;                     // each hit plays once, on its nearest sample
          hits.push([at, i, this.hitVel(k, i, v0) * this.level, k * 16 + i]);
        }
      }
      hits.sort((a, b) => a[0] - b[0]);                       // in time order, so a later closed hat always chokes an open one
      for (const [at, i, v, sd] of hits) this.trigger(i, at, v, sd);
    }
    if (!this.voices.length) return;
    const kF = Math.exp(-1 / (0.006 * sr));
    for (const vc of this.voices) {
      const b = vc.buf, gl = vc.gl, gr = vc.gr, se = vc.send, r = vc.rate, a = vc.lpA, last = b.length - 1;
      let s = 0, p = vc.p, y = vc.lpY;
      if (vc.wait > 0) { s = Math.min(n, vc.wait); vc.wait -= s; }
      for (; s < n; s++) {
        const j = p | 0;
        if (j >= last) { p = b.length; break; }
        y += a * (b[j] + (b[j + 1] - b[j]) * (p - j) - y);
        let x = y;
        if (vc.chokeAt >= 0 && s >= vc.chokeAt) { vc.fade *= kF; x *= vc.fade; }
        L[s] += x * gl; R[s] += x * gr; S[s] += x * se;
        p += r;
      }
      vc.p = p; vc.lpY = y;
      if (vc.chokeAt >= 0) { vc.chokeAt = 0; if (vc.fade < 1e-3) vc.p = b.length; }
    }
    this.voices = this.voices.filter(vc => vc.p < vc.buf.length);
    // glue: a gentle bus compressor (3:1 above the threshold, fast attack, slow release) and a soft saturation, so the
    // drums sit together as one kit in one room rather than as separate samples
    const atk = Math.exp(-1 / (0.006 * sr)), rel = Math.exp(-1 / (0.16 * sr)), thr = 0.3;
    let env = this.gEnv || 0;
    for (let s = 0; s < n; s++) {
      const lv = Math.max(Math.abs(L[s]), Math.abs(R[s]));
      env = lv > env ? atk * env + (1 - atk) * lv : rel * env + (1 - rel) * lv;
      const g = env > thr ? (thr + (env - thr) / 3) / env * 1.2 : 1.2;
      L[s] = Math.tanh(L[s] * g * 1.1) / 1.1; R[s] = Math.tanh(R[s] * g * 1.1) / 1.1;
    }
    this.gEnv = env;
  }
}

// ---- synthesiser: the balls are the score, a patch is the instrument.
// Every landing (or quantised group of landings) of a ring is a note on that ring's pitch, with velocity = the share of
// the ring's balls that land in it (weighted by the ring's level) and pan = where they are. Landings of one ring within
// 35 ms merge into one note, so a disturbed ring plays a smear of soft notes instead of thousands of clicks.
const PATCHES = {
  pure: {name: 'Pure equation', m: {bright: 0.5, res: 0, attack: 0, release: 0.3, width: 0.7, drive: 0}},
};
// attack and release, from slider position x (0..1) to seconds: attack 1 ms to 0.3 s, release 20 ms to 0.8 s
const attackSec = x => 0.001 + 0.299 * x * x, releaseSec = x => 0.02 + 0.78 * x * x;
const TAU = 2 * Math.PI, SIN = Float64Array.from({length: 4097}, (_, j) => Math.sin(TAU * j / 4096));
function tsin(x) { x -= Math.floor(x); const y = x * 4096, j = y | 0; return SIN[j] + (SIN[j + 1] - SIN[j]) * (y - j); }   // sin(2 pi x), x in turns
function newVoice() {
  return {on: false, kind: 0, ring: -1, t0: 0, start: 0, stage: 0, env: 0, attInc: 0, dk: 0, sus: 0, rk: 0, gate: 0, vel: 0, velT: 0, vg: 0, gain: 0,
    panS: 0, vS: 0, gl: 1, gr: 1, cnt: 0, dg: 1, dn: 1,
    n: 1, i0: 0, i1: 0, i2: 0, p0: 0, p1: 0, p2: 0, l0: 0, l1: 0, l2: 0, is: 0, ps: 0, ls: 0, ln: 0, seed: 1,
    cut: 0, famt: 0, fenv: 1, fdk: 1, k: 2, poles: 2, c1: 0, c2: 0, e1: 0, e2: 0, a1: 0, a2: 0, a3: 0,
    ic: 0, im: 0, ib: 0, ip: 0, pc: 0, pm: 0, pb: 0, pp: 0, x0: 0, x1: 0, ienv: 1, idk: 1, bidx: 0, benv: 1, bdk: 1, pl: 0, penv: 1, pdk: 1};
}
class BBVoices {
  constructor(sr) {
    this.sr = sr; this.V = Array.from({length: 40}, newVoice); this.MAXA = 32; this.clock = 0; this.last = []; this.p = null; this.norm = 0.3;
    this.configure({patch: 'pure', m: PATCHES.pure.m, length: 1});
  }
  configure(m) {
    const P = PATCHES[m.patch];
    this.p = P && P.kind ? P : null;
    const M = m.m || (P || PATCHES.pure).m;
    this.bright = M.bright; this.res = Math.min(0.97, M.res); this.att = attackSec(M.attack); this.rel = releaseSec(M.release);
    this.width = M.width * 1.4; this.drive = M.drive; this.length = m.length || 1;
  }
  setRings(NR) { this.norm = 1 / Math.sqrt(Math.max(1, NR)); }
  setPan(v) { const p = Math.max(-1, Math.min(1, this.width * v.panS / v.vS)), a = (p + 1) * Math.PI / 4; v.gl = Math.cos(a) * Math.SQRT2; v.gr = Math.sin(a) * Math.SQRT2; }
  noteOn(ring, f0, vel, pan, s, period) {
    const P = this.p, sr = this.sr, now = this.clock + s;
    if (!P || !(vel > 0) || !(f0 > 0)) return;
    const lv = this.last[ring];
    if (lv && lv.on && lv.ring === ring && (lv.stage === 0 || (lv.stage === 1 && now - lv.t0 < 0.035 * sr))) {     // merge into the ring's newest note
      lv.velT = Math.min(1.6, lv.velT + vel); lv.panS += vel * pan; lv.vS += vel; this.setPan(lv); return;
    }
    let mine = 0, oldest = null, active = 0, victim = null;
    for (const v of this.V) {
      if (!v.on || v.stage === 3) continue;
      active++;
      if (v.ring === ring) { mine++; if (!oldest || v.t0 < oldest.t0) oldest = v; }
      if (!victim || (v.stage === 2) > (victim.stage === 2) || ((v.stage === 2) === (victim.stage === 2) && v.env * v.vel < victim.env * victim.vel)) victim = v;
    }
    if (mine >= P.poly && oldest) oldest.stage = 3;
    else if (active >= this.MAXA && victim) victim.stage = 3;
    let v = this.V.find(x => !x.on);
    if (!v) { v = this.V.reduce((a, b) => (a.stage === 3) !== (b.stage === 3) ? (a.stage === 3 ? a : b) : (a.env < b.env ? a : b)); }
    Object.assign(v, newVoice());
    const f = f0 * 2 ** P.oct, vc = Math.min(1, vel);
    v.on = true; v.ring = ring; v.t0 = now; v.start = s; v.stage = 0; v.env = 0;
    v.attInc = 1 / Math.max(1, this.att * sr); v.dk = Math.exp(-1 / (P.d * sr)); v.sus = P.s; v.rk = Math.exp(-3 / (this.rel * sr));
    v.gate = Math.max(this.att, this.length * period) * sr;
    v.vel = v.velT = vel; v.vg = Math.pow(vel, 0.8); v.gain = P.gain * this.norm; v.panS = vel * pan; v.vS = vel; this.setPan(v);
    v.dg = 1 + 6 * this.drive; v.dn = 1 / sat(v.dg); v.seed = (ring * 7919 + (now & 0xffff)) >>> 0 || 1;
    if (P.kind === 'va') {
      v.kind = 0; v.n = P.saws.length;
      const inc = q => f * q[0] * 2 ** (q[1] / 1200) / sr;
      v.i0 = inc(P.saws[0]); v.l0 = P.saws[0][2];
      if (v.n > 1) { v.i1 = inc(P.saws[1]); v.l1 = P.saws[1][2]; }
      if (v.n > 2) { v.i2 = inc(P.saws[2]); v.l2 = P.saws[2][2]; }
      v.p0 = 0.5 + 0.5 * nz(ring, 1.3); v.p1 = 0.5 + 0.5 * nz(ring, 2.7); v.p2 = 0.5 + 0.5 * nz(ring, 4.1);
      v.is = f * 0.5 / sr; v.ls = P.sub; v.ln = P.noise;
      v.cut = (f * 0.5 + 150) * 2 ** (this.bright * 7 - 1); v.famt = P.fenv * (0.4 + 0.6 * Math.sqrt(vc)); v.fenv = 1; v.fdk = Math.exp(-16 / (P.fdec * sr));
      v.k = 2 - 2 * this.res; v.poles = P.poles;
    } else {
      v.kind = 1;
      const sc = 2 ** ((this.bright - 0.5) * 3), vv = 0.55 + 0.6 * vc;
      v.ic = f / sr; v.im = f * P.ratio / sr; v.x0 = P.idx * sc * vv; v.x1 = P.idxEnd * sc; v.ienv = 1; v.idk = Math.exp(-1 / (P.idxTau * sr));
      if (P.part && f * P.part[0] < 0.45 * sr) { v.ip = f * P.part[0] / sr; v.pl = P.part[1]; v.pdk = Math.exp(-1 / (P.part[2] * sr)); }
      if (P.bark && f * P.bark[0] < 0.45 * sr) { v.ib = f * P.bark[0] / sr; v.bidx = P.bark[1] * sc * vv; v.bdk = Math.exp(-1 / (P.bark[2] * sr)); }
    }
    this.last[ring] = v;
  }
  render(L, R, n) {
    const V = this.V;
    for (let j = 0; j < V.length; j++) if (V[j].on) { if (V[j].kind === 0) this.va(V[j], L, R, n); else this.fm(V[j], L, R, n); }
    this.clock += n;
  }
  // envelope + velocity step shared by both voice types; returns false when the voice has finished
  va(v, L, R, n) {
    const sr = this.sr, kill = Math.exp(-1 / (0.0015 * sr));
    let {p0, p1, p2, ps, c1, c2, e1, e2, a1, a2, a3, env, seed} = v;
    const {i0, i1, i2, l0, l1, l2, is, ls, ln, dg, dn, k, poles} = v, nS = v.n, drive = dg > 1.12;
    for (let s = v.start; s < n; s++) {
      if ((v.cnt++ & 15) === 0) {
        const fc = Math.min(v.cut * 2 ** (v.famt * v.fenv), 0.42 * sr), g = Math.tan(Math.PI * fc / sr);
        a1 = 1 / (1 + g * (g + k)); a2 = g * a1; a3 = g * a2; v.fenv *= v.fdk;
        v.vel += (v.velT - v.vel) * 0.35; v.vg = Math.pow(v.vel, 0.8);
      }
      let t = p0 += i0; if (t >= 1) t = p0 -= 1;
      let x = 2 * t - 1;
      if (t < i0) { t /= i0; x -= t + t - t * t - 1; } else if (t > 1 - i0) { t = (t - 1) / i0; x -= t * t + t + t + 1; }
      x *= l0;
      if (nS > 1) {
        t = p1 += i1; if (t >= 1) t = p1 -= 1;
        let y = 2 * t - 1;
        if (t < i1) { t /= i1; y -= t + t - t * t - 1; } else if (t > 1 - i1) { t = (t - 1) / i1; y -= t * t + t + t + 1; }
        x += l1 * y;
        if (nS > 2) {
          t = p2 += i2; if (t >= 1) t = p2 -= 1;
          y = 2 * t - 1;
          if (t < i2) { t /= i2; y -= t + t - t * t - 1; } else if (t > 1 - i2) { t = (t - 1) / i2; y -= t * t + t + t + 1; }
          x += l2 * y;
        }
      }
      if (ls) { ps += is; if (ps >= 1) ps -= 1; x += ls * tsin(ps); }
      if (ln) { seed = (seed * 1664525 + 1013904223) >>> 0; x += ln * (seed / 2147483648 - 1); }
      if (drive) x = sat(x * dg) * dn;
      let v3 = x - c2, v1 = a1 * c1 + a2 * v3, v2 = c2 + a2 * c1 + a3 * v3;       // TPT state-variable low-pass
      c1 = 2 * v1 - c1; c2 = 2 * v2 - c2; let y = v2;
      if (poles === 4) { v3 = y - e2; v1 = a1 * e1 + a2 * v3; v2 = e2 + a2 * e1 + a3 * v3; e1 = 2 * v1 - e1; e2 = 2 * v2 - e2; y = v2; }
      const st = v.stage;
      if (st === 0) { env += v.attInc; if (env >= 1) { env = 1; v.stage = 1; } }
      else if (st === 1) env = v.sus + (env - v.sus) * v.dk;
      else if (st === 2) env *= v.rk;
      else env *= kill;
      if (st < 2 && --v.gate <= 0) v.stage = 2;
      const o = y * env * v.vg * v.gain;
      L[s] += o * v.gl; R[s] += o * v.gr;
      if (env < 1e-3 && (st >= 2 || (st === 1 && v.sus === 0))) { v.on = false; break; }
    }
    Object.assign(v, {p0, p1, p2, ps, c1, c2, e1, e2, a1, a2, a3, env, seed}); v.start = 0;
  }
  fm(v, L, R, n) {
    const sr = this.sr, kill = Math.exp(-1 / (0.0015 * sr));
    let {pc, pm, pb, pp, ienv, benv, penv, env} = v;
    const {ic, im, ib, ip, x0, x1, idk, bidx, bdk, pl, pdk, dg, dn} = v, drive = dg > 1.12;
    for (let s = v.start; s < n; s++) {
      if ((v.cnt++ & 15) === 0) { v.vel += (v.velT - v.vel) * 0.35; v.vg = Math.pow(v.vel, 0.8); }
      pc += ic; if (pc >= 1) pc -= 1;
      pm += im; if (pm >= 1) pm -= 1;
      let mod = (x1 + (x0 - x1) * ienv) * tsin(pm); ienv *= idk;
      if (bidx) { pb += ib; if (pb >= 1) pb -= 1; mod += bidx * benv * tsin(pb); benv *= bdk; }
      let y = tsin(pc + mod / TAU);
      if (pl) { pp += ip; if (pp >= 1) pp -= 1; y += pl * penv * tsin(pp); penv *= pdk; }
      if (drive) y = sat(y * dg) * dn;
      const st = v.stage;
      if (st === 0) { env += v.attInc; if (env >= 1) { env = 1; v.stage = 1; } }
      else if (st === 1) env = v.sus + (env - v.sus) * v.dk;
      else if (st === 2) env *= v.rk;
      else env *= kill;
      if (st < 2 && --v.gate <= 0) v.stage = 2;
      const o = y * env * v.vg * v.gain;
      L[s] += o * v.gl; R[s] += o * v.gr;
      if (env < 1e-3 && (st >= 2 || (st === 1 && v.sus === 0))) { v.on = false; break; }
    }
    Object.assign(v, {pc, pm, pb, pp, ienv, benv, penv, env}); v.start = 0;
  }
}

// ---- bass: a mono synth on the sixteenths, played by the array. At each sixteenth it looks at which balls land in
// that sixteenth: the ring with the most landing (weighted by its level) gives the note, transposed into the bass
// register, and how much of the array lands gives the velocity. The cycle's landing always gets the root, accented.
//   follow:  plays on the array's peaks: sixteenths where more lands than usual (a running average); Busy sets how
//            far above usual, so the array writes the rhythm, sparse or dense
//   rolling: a fixed rhythm: the chosen sixteenths of every beat (by default the three after it, psytrance style);
//            pitches still from the array (the ring landing most in that sixteenth; if none lands, the last note)
//   notes 'root': every note on the root, so the array only shapes the rhythm and the dynamics
// Tone opens the filter, Resonance sharpens it (with more envelope sweep), Slide glides between consecutive notes of
// different pitch; a big peak (much more landing than usual) is accented.
const BASS_STYLES = {off: 'Off', follow: 'Follow the array', rolling: 'Rolling'};
class BBBass {
  constructor(sr) {
    this.sr = sr; this.style = 'off'; this.level = 0.5; this.tone = 0.4; this.busy = 0.5; this.step = 0.2; this.swing = 0; this.hz = []; this.w = []; this.root = 65;
    this.off = new Float32Array(1); this.prevPlay = false; this.lastHz = 0; this.avg = -1; this.roll = [false, true, true, true]; this.notes = 'array'; this.res = 0.25; this.slide = 0;
    this.f = 65; this.fT = 65; this.ph = 0; this.ps = 0; this.env = 0; this.stage = 3; this.gate = 0; this.vel = 0; this.fenv = 0; this.acc = 0;
    this.c1 = 0; this.c2 = 0; this.e1 = 0; this.e2 = 0; this.cnt = 0; this.a1 = 0; this.a2 = 0; this.a3 = 0; this.b1 = 0; this.b2 = 0; this.b3 = 0;
  }
  configure(m) {
    for (const k of ['style', 'level', 'tone', 'busy', 'step', 'swing', 'root', 'roll', 'notes', 'res', 'slide']) if (m[k] != null) this[k] = m[k];
    if (this.style === 'acid') { this.style = 'follow'; }
    if (m.hz) this.hz = m.hz; if (m.w) this.w = m.w;
    if (!BASS_STYLES[this.style]) this.style = 'off';
  }
  stepTime(k) { return k * this.step + ((((k % 2) + 2) % 2) === 1 ? this.swing * this.step / 2 : 0); }
  decide(k, model) {                          // -> null (rest) or {hz, v, ring, slide, accent}
    if (this.style === 'off' || !model.N || !model.T) return null;
    const t = this.stepTime(k), N = model.N, NR = model.NR;
    if (this.off.length !== N) this.off = new Float32Array(N);
    model.offsets(t, this.off);
    const cnt = new Float64Array(NR), tot = new Float64Array(NR), base = new Float64Array(NR), h = new Float64Array(NR);
    for (let i = 0; i < NR; i++) { base[i] = model.ringBase(i, t); h[i] = Math.min(0.5, 0.5 * this.step * model.nb[i] / model.T); }
    for (let b = 0; b < N; b++) { const i = model.ring[b], p = base[i] + this.off[b]; tot[i]++; if (Math.abs(p - Math.round(p)) < h[i]) cnt[i]++; }
    let best = -1, bs = 0, sum = 0, ws = 0;
    for (let i = 0; i < NR; i++) { const w = this.w[i] || 0, sc = (tot[i] ? cnt[i] / tot[i] : 0) * w; sum += sc; ws += w; if (sc > bs) { bs = sc; best = i; } }
    const act = ws ? sum / ws : 0;
    if (this.avg < 0) this.avg = act;
    const ratio = act / Math.max(1e-6, this.avg); this.avg += (act - this.avg) * 0.08;   // compared with the recent average
    const landing = Math.abs(t / model.T - Math.round(t / model.T)) * model.T < this.step / 2, pos = ((k % 4) + 4) % 4;
    let play, hz = best >= 0 && bs > 0.02 ? this.hz[best] : (this.lastHz || this.root), v, ring = bs > 0.02 ? best : -1, accent = false;
    if (landing) { play = true; hz = this.root; v = 1; accent = true; ring = -1; }
    else if (this.style === 'rolling') { play = !!this.roll[pos]; v = 0.55 + 0.45 * Math.min(1, 3 * act); }
    else { play = act > 0.005 && ratio > 0.5 + 1.3 * (1 - this.busy); v = Math.min(1, 0.4 + 0.35 * ratio); accent = ratio > 2; }
    if (this.notes === 'root') hz = this.root;
    const slide = this.slide > 0.02 && play && this.prevPlay && hz !== this.lastHz && !landing;
    this.prevPlay = play;
    if (!play) return null;
    this.lastHz = hz;
    return {t, hz, v, ring, slide, accent};
  }
  trigger(e) {
    const sr = this.sr;
    this.fT = e.hz;
    if (e.slide && this.stage < 2) { this.gate = this.step * 0.9 * sr; this.acc = Math.max(this.acc, e.accent ? 1 : 0); return; }   // glide, no new attack
    this.f = e.hz; this.stage = 0; this.vel = e.v; this.acc = e.accent ? 1 : 0; this.fenv = 1;
    this.gate = this.step * (this.style === 'rolling' ? 0.55 : 0.7 + 0.2 * this.slide) * sr;
  }
  render(L, R, n, t0, running, model) {
    if (this.style === 'off' && this.stage === 3) return;
    const sr = this.sr, t1 = t0 + n / sr, ev = [];
    if (running && this.style !== 'off') {
      for (let k = Math.floor(t0 / this.step) - 1; this.stepTime(k) < t1; k++) {
        const tk = this.stepTime(k); if (tk < t0) continue;
        const e = this.decide(k, model); if (e) ev.push([Math.min(n - 1, Math.floor((tk - t0) * sr)), e]);
      }
    }
    const rolling = this.style === 'rolling', res = Math.min(0.92, this.res), k = 2 - 2 * res, glide = Math.exp(-1 / ((0.015 + 0.08 * this.slide) * sr));
    const att = 1 / (0.002 * sr), dk = Math.exp(-1 / ((rolling ? 0.09 : 0.25) * sr)), sus = rolling ? 0.25 : 0.6, rk = Math.exp(-1 / (0.025 * sr)), fdk = Math.exp(-16 / ((0.08 + 0.1 * res) * sr));
    const famt = 2.5 + 3 * res, saw = 0.6 + 0.3 * res, sub = 0.6 - 0.45 * res;
    const lvl = this.level * 0.8;
    let j = 0;
    for (let s = 0; s < n; s++) {
      while (j < ev.length && ev[j][0] === s) this.trigger(ev[j++][1]);
      if (this.stage === 3) continue;
      if ((this.cnt++ & 15) === 0) {
        const fc = Math.min(0.42 * sr, this.f * (1.2 + 14 * this.tone * this.tone) * (1 + famt * this.fenv * (0.6 + 0.6 * this.acc))), g = Math.tan(Math.PI * fc / sr);
        this.a1 = 1 / (1 + g * (g + k)); this.a2 = g * this.a1; this.a3 = g * this.a2; this.fenv *= fdk;
        this.b1 = 1 / (1 + g * (g + 1.4)); this.b2 = g * this.b1; this.b3 = g * this.b2;
      }
      this.f = this.fT + (this.f - this.fT) * glide;
      const inc = this.f / sr;
      let t = this.ph += inc; if (t >= 1) t = this.ph -= 1;
      let x = 2 * t - 1;
      if (t < inc) { t /= inc; x -= t + t - t * t - 1; } else if (t > 1 - inc) { t = (t - 1) / inc; x -= t * t + t + t + 1; }
      this.ps += inc / 2; if (this.ps >= 1) this.ps -= 1;
      x = saw * x + sub * tsin(this.ps);
      let v3 = x - this.c2, v1 = this.a1 * this.c1 + this.a2 * v3, v2 = this.c2 + this.a2 * this.c1 + this.a3 * v3;
      this.c1 = 2 * v1 - this.c1; this.c2 = 2 * v2 - this.c2; let y = v2;
      v3 = y - this.e2; v1 = this.b1 * this.e1 + this.b2 * v3; v2 = this.e2 + this.b2 * this.e1 + this.b3 * v3;   // a second, unresonant stage
      this.e1 = 2 * v1 - this.e1; this.e2 = 2 * v2 - this.e2; y = v2;
      if (this.stage === 0) { this.env += att; if (this.env >= 1) { this.env = 1; this.stage = 1; } }
      else if (this.stage === 1) this.env = sus + (this.env - sus) * dk;
      else { this.env *= rk; if (this.env < 1e-4) { this.stage = 3; this.env = 0; } }
      if (this.stage < 2 && --this.gate <= 0) this.stage = 2;
      const o = sat(y * (1 + this.acc * 0.6) * 1.4) * this.env * this.vel * lvl;
      L[s] += o; R[s] += o;
    }
  }
}

// ---- drone: a soft chord on the root (root, fifth, octave; two detuned saws each, low-passed) that swells as the
// balls come into step. c = coherence 0..1 from the page. The balls are only truly in step for a moment around each
// landing (and partly at the inner meetings), so the drone blooms: it follows a rise within about 0.1 s and fades
// over about 3 s, with level c^1.5. The filter opens with it.
class BBDrone {
  // Always sounding; the balls' coherence shapes it moment by moment. The page sends how in step they are (c, 0 when
  // scattered at random, 1 when all land together) and, for the "rings in step" voicing, how in step each ring is (w).
  // As c rises the drone gets louder (from about half its level to all of it), brighter (its filter opens from warm to
  // open) and purer (its voices pull into tune); as c falls it settles back, darker and gently beating. Settings: level, voicing, rise and fade times,
  // register (in the root Hz the page sends), lock (how far out of tune the voices drift apart when the balls are out of
  // step; they pull into tune as the balls align), and ringHz (each ring's note, folded into the drone's range).
  constructor(sr) {
    this.sr = sr; this.amt = 0; this.c = 0; this.cs = 0; this.f = 110; this.lvl = 0; this.voice = 'chord'; this.rise = 0.08; this.fade = 3; this.lock = 0.5; this.duck = 1;
    this.ringHz = []; this.w = []; this.ws = new Float64Array(24); this.ph = new Float64Array(30); this.st = new Float64Array(4);
    this.ph.forEach((_, i) => { this.ph[i] = i * 0.37 % 1; });
    this.tails = []; this.inG = 1; this.osc = null; this.fc = 400;
  }
  set(m) {
    // A new chord (a new root, or new ring notes in the "rings in step" voicing) comes in on its own: the chord already
    // sounding is handed over to fade out where it is, at its own pitch, while the new one rises in from silence beside it
    const fNew = m.f > 0 && Math.abs(m.f / this.f - 1) > 1e-3;
    const rNew = m.ringHz && (m.ringHz.length !== this.ringHz.length || m.ringHz.some((f, i) => Math.abs(f / this.ringHz[i] - 1) > 1e-3));
    if ((fNew || (rNew && this.voice === 'rings')) && this.lvl > 1e-4 && this.osc) {
      this.tails.push({osc: this.osc, ph: Float64Array.from(this.ph), st: Float64Array.from(this.st), fc: this.fc, lvl: this.lvl * this.inG});
      if (this.tails.length > 3) this.tails.shift();
      this.inG = 0; this.ph.forEach((_, i) => { this.ph[i] = i * 0.37 % 1; }); this.st.fill(0);
    }
    if (m.amt != null) this.amt = m.amt; if (m.c != null) this.c = Math.max(0, Math.min(1, m.c)); if (m.f > 0) this.f = m.f;
    if (m.voice) this.voice = m.voice; if (m.rise > 0) this.rise = m.rise; if (m.fade > 0) this.fade = m.fade; if (m.lock != null) this.lock = m.lock;
    if (m.ringHz) this.ringHz = m.ringHz.slice(0, 24); if (m.w) this.w = m.w;
  }
  // n samples of one chord: band-limited saws, two-pole low-pass per side, level ramped from l0 to l1
  bank(L, R, n, osc, ph, st, fc, l0, l1) {
    const sr = this.sr, K = osc.length, g = Math.tan(Math.PI * fc / sr), k = 1.6, a1 = 1 / (1 + g * (g + k)), a2 = g * a1, a3 = g * a2;
    const dl = (l1 - l0) / n; let lv = l0;
    for (let s = 0; s < n; s++) {
      let xl = 0, xr = 0;
      for (let i = 0; i < K; i++) {
        const o = osc[i]; if (o.gain < 1e-4) continue;
        let t = ph[i] += o.inc; if (t >= 1) t = ph[i] -= 1;
        const d = o.inc; let y = 2 * t - 1;
        if (t < d) { t /= d; y -= t + t - t * t - 1; } else if (t > 1 - d) { t = (t - 1) / d; y -= t * t + t + t + 1; }
        if (o.side) xr += o.gain * y; else xl += o.gain * y;
      }
      let v3 = xl - st[1], v1 = a1 * st[0] + a2 * v3, v2 = st[1] + a2 * st[0] + a3 * v3; st[0] = 2 * v1 - st[0]; st[1] = 2 * v2 - st[1]; const yl = v2;
      v3 = xr - st[3]; v1 = a1 * st[2] + a2 * v3; v2 = st[3] + a2 * st[2] + a3 * v3; st[2] = 2 * v1 - st[2]; st[3] = 2 * v2 - st[3];
      lv += dl; L[s] += yl * lv; R[s] += v2 * lv;
    }
  }
  render(L, R, n) {
    const sr = this.sr, up = this.c > this.cs;
    this.cs += (this.c - this.cs) * (1 - Math.exp(-n / ((up ? this.rise : this.fade) * sr)));
    const rings = this.voice === 'rings' && this.ringHz.length > 0;
    if (rings) for (let i = 0; i < this.ringHz.length; i++) {      // each ring's own swell
      const t = Math.max(0, Math.min(1, this.w[i] || 0));
      this.ws[i] += (t - this.ws[i]) * (1 - Math.exp(-n / ((t > this.ws[i] ? this.rise : this.fade) * sr)));
    }
    // the chords handed over: each fades out over about the drone's fade time (faster when paused), at its own pitch
    const tk = Math.exp(-n / ((this.paused ? 0.08 : Math.max(0.6, this.fade / 2.5)) * sr));
    for (let j = this.tails.length - 1; j >= 0; j--) {
      const q = this.tails[j], l1 = q.lvl * tk;
      this.bank(L, R, n, q.osc, q.ph, q.st, q.fc, q.lvl, l1); q.lvl = l1;
      if (l1 < 3e-4) this.tails.splice(j, 1);
    }
    const target = this.paused ? this.lvl * Math.exp(-n / (0.08 * sr))       // paused: fades out in a few tenths of a second
      : this.amt * (0.45 + 0.55 * this.cs) * 0.2 * this.duck;      // always on while playing; duck: steps aside while the balls ring out
    if (target < 1e-5 && this.lvl < 1e-5) { this.lvl = 0; this.osc = null; return; }
    const det = 0.15 + 0.45 * this.lock * (1 - this.cs);   // a gentle chorus at most (under 3 cents): far enough apart to breathe, never out of tune
    let osc;
    if (rings) {
      const g = 1.6 / Math.sqrt(this.ringHz.length);
      osc = this.ringHz.map((f, i) => ({inc: f * 2 ** (((i % 2 ? 1 : -1) * (3 + (i * 7) % 6)) * det / 1200) / sr, gain: g * (0.5 + 0.5 * this.ws[i]), side: i & 1}));   // every ring's note, louder as it comes into step
    } else {
      const ratios = [1, 1, 1.5, 1.5, 2, 2], cents = [-7, 6, -5, 8, -9, 4], gains = [1, 1, 0.7, 0.7, 0.45, 0.45];
      osc = ratios.map((r, i) => ({inc: this.f * r * 2 ** (cents[i] * det / 1200) / sr, gain: gains[i], side: i & 1}));
    }
    const fc = Math.min(0.4 * sr, (rings ? 2 : 1) * this.f * (3.5 + 12 * this.cs * this.cs));
    // the new chord rises in over about a quarter of a second (no click), alongside the old one fading
    const g0 = this.inG, g1 = this.inG = 1 - (1 - this.inG) * Math.exp(-n / (0.09 * sr));
    this.bank(L, R, n, osc, this.ph, this.st, fc, this.lvl * g0, target * g1);
    this.lvl = target; this.osc = osc; this.fc = fc;
  }
}

// ---- effects: tempo-synced ping-pong echo (dotted 1/8) and an 8-line feedback-delay-network reverb, then a soft clip
class BBFX {
  constructor(sr) {
    this.sr = sr; const sc = sr / 44100;
    this.dN = Math.ceil(2.6 * sr); this.bL = new Float32Array(this.dN); this.bR = new Float32Array(this.dN); this.w = 0;
    this.dT = 0.5 * sr; this.dTarget = this.dT; this.lpL = 0; this.lpR = 0; this.hpL = 0; this.hpR = 0;
    this.len = [1557, 1617, 1491, 1422, 1277, 1356, 1188, 1116].map(x => Math.round(x * 1.6 * sc));
    this.lines = this.len.map(L => new Float32Array(L)); this.pos = new Int32Array(8); this.lp = new Float64Array(8); this.g = new Float64Array(8);
    // six diffusers in front of the network (two long ones added), so a hit smears into a smooth wash rather than a flutter
    this.ap = [142, 107, 379, 277, 613, 863].map(x => new Float32Array(Math.round(x * sc))); this.apos = new Int32Array(6);
    this.pre = new Float32Array(Math.round(0.018 * sr)); this.pp = 0; this.inLP = 0;
    // the master limiter: a short look-ahead (1.5 ms) so the gain is already down when a big landing arrives
    this.laN = Math.max(8, Math.round(0.0015 * sr)); this.laL = new Float32Array(this.laN); this.laR = new Float32Array(this.laN); this.laP = 0; this.lg = 1;
    this.lAtk = 1 - Math.exp(-4 / this.laN); this.lRel = 1 - Math.exp(-1 / (0.25 * sr));
    this.set({space: 0.3, echo: 0.2, bpm: 90});
  }
  set(m) {
    // a clear room: one to one and a half seconds of tail (the page picks how much room per timbre), bright enough that the
    // notes ring out in it, with the lows kept out so it never gets muddy
    const sr = this.sr, space = m.space == null ? 0.3 : m.space, echo = m.echo == null ? 0.2 : m.echo, rt = 0.7 + 1.6 * space;
    this.rvSend = 0.7 * space; this.damp = 0.56 - 0.1 * space;
    for (let i = 0; i < 8; i++) this.g[i] = Math.pow(10, -3 * this.len[i] / (rt * sr));
    this.dSend = echo; this.dFb = 0.25 + 0.4 * echo;
    if (m.bpm > 0) this.dTarget = Math.min(this.dN - 4, 0.75 * 60 / m.bpm * sr);
  }
  process(sL, sR, dL, dR, dS, n, L, R) {
    const bL = this.bL, bR = this.bR, dN = this.dN, lines = this.lines, len = this.len, pos = this.pos, lp = this.lp, g = this.g, ap = this.ap, apos = this.apos;
    const damp = this.damp, rv = this.rvSend, ds = this.dSend, fb = this.dFb, H = Math.SQRT1_2 / 2;
    for (let s = 0; s < n; s++) {
      const xl = sL[s], xr = sR[s];
      this.dT += (this.dTarget - this.dT) * 0.0005;
      let rp = this.w - this.dT; if (rp < 0) rp += dN;
      const j0 = rp | 0, fr = rp - j0, j1 = j0 + 1 === dN ? 0 : j0 + 1;
      const el = bL[j0] + (bL[j1] - bL[j0]) * fr, er = bR[j0] + (bR[j1] - bR[j0]) * fr;
      this.lpL += 0.35 * (el - this.lpL); this.hpL += 0.017 * (this.lpL - this.hpL);
      this.lpR += 0.35 * (er - this.lpR); this.hpR += 0.017 * (this.lpR - this.hpR);
      bL[this.w] = (xl + xr) * 0.5 * ds + fb * (this.lpR - this.hpR);              // ping-pong: each side feeds the other
      bR[this.w] = fb * (this.lpL - this.hpL);
      if (++this.w === dN) this.w = 0;
      // reverb input: high-passed, pre-delayed, diffused
      let x = ((xl + xr + el + er) * 0.5 + dS[s]) * rv;
      this.inLP += 0.035 * (x - this.inLP); x -= this.inLP;                         // nothing below ~250 Hz goes in
      const pd = this.pre[this.pp]; this.pre[this.pp] = x; if (++this.pp === this.pre.length) this.pp = 0; x = pd;
      for (let a = 0; a < 6; a++) {
        const b = ap[a], q = apos[a], bo = b[q], ga = a < 2 ? 0.7 : a < 4 ? 0.6 : 0.5, w = x + ga * bo;
        x = bo - ga * w; b[q] = w; apos[a] = q + 1 === b.length ? 0 : q + 1;
      }
      const o0 = lines[0][pos[0]], o1 = lines[1][pos[1]], o2 = lines[2][pos[2]], o3 = lines[3][pos[3]], o4 = lines[4][pos[4]], o5 = lines[5][pos[5]], o6 = lines[6][pos[6]], o7 = lines[7][pos[7]];
      lp[0] += damp * (o0 - lp[0]); lp[1] += damp * (o1 - lp[1]); lp[2] += damp * (o2 - lp[2]); lp[3] += damp * (o3 - lp[3]);
      lp[4] += damp * (o4 - lp[4]); lp[5] += damp * (o5 - lp[5]); lp[6] += damp * (o6 - lp[6]); lp[7] += damp * (o7 - lp[7]);
      const a0 = lp[0] * g[0], a1 = lp[1] * g[1], a2 = lp[2] * g[2], a3 = lp[3] * g[3], a4 = lp[4] * g[4], a5 = lp[5] * g[5], a6 = lp[6] * g[6], a7 = lp[7] * g[7];
      const b0 = a0 + a1, b1 = a0 - a1, b2 = a2 + a3, b3 = a2 - a3, b4 = a4 + a5, b5 = a4 - a5, b6 = a6 + a7, b7 = a6 - a7;
      const c0 = b0 + b2, c2 = b0 - b2, c1 = b1 + b3, c3 = b1 - b3, c4 = b4 + b6, c6 = b4 - b6, c5 = b5 + b7, c7 = b5 - b7;
      // (written out in full: an array here would be 44,100 new arrays a second, and the clean-up pauses can break up the sound)
      lines[0][pos[0]] = (c0 + c4) * H + x; lines[1][pos[1]] = (c1 + c5) * H - x; lines[2][pos[2]] = (c2 + c6) * H + x; lines[3][pos[3]] = (c3 + c7) * H - x;
      lines[4][pos[4]] = (c0 - c4) * H + x; lines[5][pos[5]] = (c1 - c5) * H - x; lines[6][pos[6]] = (c2 - c6) * H + x; lines[7][pos[7]] = (c3 - c7) * H - x;
      for (let i = 0; i < 8; i++) if (++pos[i] === len[i]) pos[i] = 0;
      const wl = (o0 - o2 + o4 - o6) * 0.5, wr = (o1 - o3 + o5 - o7) * 0.5;
      // Everything at once (all the balls landing with the kick and the bass) can sum well past full scale. A limiter
      // with a little look-ahead brings the whole mix down smoothly for that moment (back up over about a quarter of a
      // second) instead of letting it clip; the soft clip after it only catches what slips through.
      const yl = xl + el + wl + dL[s], yr = xr + er + wr + dR[s], pk = Math.max(yl < 0 ? -yl : yl, yr < 0 ? -yr : yr), tg = pk > 0.7 ? 0.7 / pk : 1;
      this.lg += (tg - this.lg) * (tg < this.lg ? this.lAtk : this.lRel);
      const p = this.laP, ol = this.laL[p], or = this.laR[p]; this.laL[p] = yl; this.laR[p] = yr; if (++this.laP === this.laN) this.laP = 0;
      L[s] = softClip(ol * this.lg); R[s] = softClip(or * this.lg);
    }
  }
}

class BBSynth {
  constructor(sr) {
    this.sr = sr; this.NR = 0; this.q = null; this.G = 1; this.queue = new Map(); this.dU = 0; this.prevT1 = -1;
    this.beat = new BBBeat(sr); this.pool = new BBVoices(sr); this.fx = new BBFX(sr); this.drone = new BBDrone(sr); this.bass = new BBBass(sr); this.patch = 'pure'; this.level = 1;
    for (const k of ['sL', 'sR', 'dL', 'dR', 'dS', 'tL', 'tR']) this[k] = new Float64Array(128);
    this.mAcc = new Float64Array(4); this.mN = 0; this.meters = null;   // what each part puts out: balls, drums, bass, drone (RMS, ~20 a second)
  }

  setQuant(q) { this.q = q && q.g > 0 ? q : null; }
  setSynth(m) { this.patch = PATCHES[m.patch] ? m.patch : 'pure'; this.level = m.level == null ? 1 : m.level; this.pool.configure(m); this.fx.set(m); this.drone.set({amt: m.drone || 0, f: m.droneHz, ...(m.droneSet || {})}); }

  setRings(m) {
    // m.parts: the timbre, as [frequency ratio, amplitude, decay divisor] per partial (tau = dec / divisor)
    const NR = m.freq.length, sr = this.sr, P = m.parts || [[1, 1, 4.5], [2, 0.12, 7]], NP = P.length;
    // the same rings and partials (a new note length, new notes): what is ringing carries on, retuned, rather than cut off
    const keep = this.yl1 && this.NR === NR && this.NP === NP && this.pl && this.pl.length === m.pan.length;
    const was = keep ? {yl1: this.yl1, yl2: this.yl2, yr1: this.yr1, yr2: this.yr2, active: this.active} : null;
    this.NR = NR; this.NP = NP; this.freq = Float64Array.from(m.freq); this.T = m.T; this.nb = m.nb; this.pool.setRings(NR);
    this.c1 = new Float64Array(NR * NP); this.c2 = new Float64Array(NR * NP);
    this.w = new Float64Array(NR * NP); this.lr = new Float64Array(NR * NP); this.pa = new Float64Array(NR * NP);
    for (let i = 0; i < NR; i++) P.forEach(([ratio, a, div], p) => {
      const w = 2 * Math.PI * Math.min(m.freq[i] * ratio, sr * 0.45) / sr, lr = 1 / (m.dec[i] / div * sr), r = Math.exp(-lr), j = i * NP + p;
      this.c1[j] = 2 * r * Math.cos(w); this.c2[j] = r * r; this.w[j] = w; this.lr[j] = lr; this.pa[j] = m.freq[i] * ratio < sr * 0.45 ? a : 0;
    });
    const N = m.pan.length;
    this.ringOf = m.ring; this.panOf = m.pan; this.count = m.count;
    this.pl = new Float32Array(N); this.pr = new Float32Array(N);
    this.setGains(m.amp);
    this.yl1 = new Float64Array(NR * NP); this.yl2 = new Float64Array(NR * NP); this.yr1 = new Float64Array(NR * NP); this.yr2 = new Float64Array(NR * NP);
    this.active = new Uint8Array(NR); this.hit = new Uint8Array(NR);
    // per ring and partial: what each landing adds to the resonator's two state values, by sample
    this.d1l = new Float64Array(NR * NP * 128); this.d0l = new Float64Array(NR * NP * 128); this.d1r = new Float64Array(NR * NP * 128); this.d0r = new Float64Array(NR * NP * 128);
    this.b0 = new Float64Array(NR); this.b1 = new Float64Array(NR); this.off = new Float32Array(N);
    this.last = new Float64Array(N); this.lastOk = false; this.queue.clear(); this.open = new Array(NR).fill(null); this.qn = 0;
    if (was) Object.assign(this, was);   // (the landing finder starts afresh from here, as before: the landings ahead are found again)
  }

  setGains(amp) {                                     // per-ring level (0 = muted); each ball gets level / balls in ring
    this.ringAmp = Float64Array.from(amp); this.ampMax = Math.max(1e-12, ...amp);
    for (let b = 0; b < this.pl.length; b++) {
      const i = this.ringOf[b], a = amp[i] / this.count[i];
      this.pl[b] = a * (1 - this.panOf[b]); this.pr[b] = a * (1 + this.panOf[b]);
    }
  }

  inject(e, x, n) {
    // A note at fractional sample x: add its decaying sine's values at samples s and s-1 to the resonator state,
    // so from s+1 on the resonator plays exactly level * A_h * exp(-D/tau) * sin(2 pi h f D). Nothing is output early.
    const i = e.i, s = Math.min(n - 1, Math.floor(x)), dl = x - s;
    for (let p = 0; p < this.NP; p++) {
      const j = i * this.NP + p, w = this.w[j], lr = this.lr[j], A = this.pa[j], o = j * 128 + s;
      const v1 = A * Math.exp(lr * dl) * Math.sin(-w * dl), v0 = A * Math.exp(lr * (1 + dl)) * Math.sin(-w * (1 + dl));
      this.d1l[o] += e.l * v1; this.d0l[o] += e.l * v0; this.d1r[o] += e.r * v1; this.d0r[o] += e.r * v0;
    }
    this.hit[i] = 1; this.active[i] = 1;
  }

  noteOn(e, x, n) {                                   // a synth note: velocity = share of the ring landing, weighted by the ring's level
    const i = e.i, a = this.ringAmp[i];
    if (!(a > 0)) return;
    const v = (e.l + e.r) / (2 * a) * Math.sqrt(a / this.ampMax), pan = (e.r - e.l) / Math.max(1e-12, e.r + e.l);
    this.pool.noteOn(i, this.freq[i], v, pan, Math.min(n - 1, Math.floor(x)), this.T / this.nb[i]);
  }

  render(L, R, n, t0, running, model) {
    const {sL, sR, dL, dR, dS, tL, tR, mAcc} = this;
    const ms = (A, B) => { let e = 0; for (let s = 0; s < n; s++) e += A[s] * A[s] + B[s] * B[s]; return e / 2; };
    sL.fill(0, 0, n); sR.fill(0, 0, n); dL.fill(0, 0, n); dR.fill(0, 0, n); dS.fill(0, 0, n);
    const NR = this.NR, t1 = t0 + n / this.sr;
    if (NR && model.NR === NR) this.renderRings(sL, sR, n, t0, t1, running, model);
    this.pool.render(sL, sR, n);
    if (this.level !== 1) for (let s = 0; s < n; s++) { sL[s] *= this.level; sR[s] *= this.level; }
    // The drone ducks under the balls: it swells most just as everything lands together, which is exactly when the balls
    // need to come through. Follow the balls' level (instant attack, 0.2 s release) and turn the drone down with it:
    // a scattering of hits barely touches it, a full landing takes it down by about 15 dB until the notes ring out.
    let pk = 0;
    for (let s = 0; s < n; s++) { const a = sL[s] > 0 ? sL[s] : -sL[s], b = sR[s] > 0 ? sR[s] : -sR[s]; if (a > pk) pk = a; if (b > pk) pk = b; }
    this.duckEnv = pk > (this.duckEnv || 0) ? pk : (this.duckEnv || 0) * Math.exp(-n / (0.2 * this.sr));
    this.drone.duck = 1 / (1 + (this.duckEnv / 0.45) ** 3);
    this.drone.paused = !running;                        // silent while paused (it plays all the time otherwise)
    mAcc[0] += ms(sL, sR);
    tL.fill(0, 0, n); tR.fill(0, 0, n);
    this.drone.render(tL, tR, n); mAcc[3] += ms(tL, tR);
    for (let s = 0; s < n; s++) { sL[s] += tL[s]; sR[s] += tR[s]; }   // into the synth bus, so space and echo apply
    this.beat.render(dL, dR, dS, n, t0, running); mAcc[1] += ms(dL, dR);
    if (NR && model.NR === NR) {                        // dry, beside the drums
      tL.fill(0, 0, n); tR.fill(0, 0, n);
      this.bass.render(tL, tR, n, t0, running, model); mAcc[2] += ms(tL, tR);
      for (let s = 0; s < n; s++) { dL[s] += tL[s]; dR[s] += tR[s]; }
    }
    this.mN += n;
    if (this.mN >= this.sr * 0.05) { this.meters = Array.from(mAcc, e => Math.sqrt(e / this.mN)); mAcc.fill(0); this.mN = 0; }
    this.fx.process(sL, sR, dL, dR, dS, n, L, R);
  }

  renderRings(L, R, n, t0, t1, running, model) {
    const NR = this.NR, pure = this.patch === 'pure';
    if (!running) { this.lastOk = false; this.queue.clear(); }
    else {
      // Find landings ahead of time (by one grid step when quantising, so a note can be moved earlier as well as later;
      // otherwise by MERGE). Balls of one ring that land within MERGE of each other (a ring knocked slightly out of step,
      // or twisted) make one note at the first landing, as loud as all of them: a clean flam instead of a rattle.
      const look = Math.max(this.q ? this.q.g : 0, MERGE), ring = model.ring, off = this.off, N = model.N, last = this.last, open = this.open;
      if (!this.lastOk || Math.abs(t0 - this.prevT1) > 1e-4) { this.dU = t0; this.queue.clear(); this.open.fill(null); this.fresh = true; }
      const w0 = this.dU, w1 = t1 + look;
      if (w1 > w0) {
        model.prune(t0);
        model.offsets(w1, off);
        for (let i = 0; i < NR; i++) { this.b0[i] = model.ringBase(i, w0); this.b1[i] = model.ringBase(i, w1); }
        for (let b = 0; b < N; b++) {
          const i = ring[b], p1 = this.b1[i] + off[b], p0 = this.fresh ? this.b0[i] + off[b] : last[b], k = Math.ceil(p0);
          last[b] = p1;
          if (k < p1 && (this.pl[b] !== 0 || this.pr[b] !== 0)) {     // a whole number in [p0, p1): this ball lands in the window
            const th = w0 + (k - p0) / (p1 - p0) * (w1 - w0), tq = this.q ? quantiseTime(th, this.q) : th;
            let e = open[i];
            if (!e || e.done || Math.abs(tq - e.t) > MERGE) { e = {t: tq, i, l: 0, r: 0, done: false}; open[i] = e; this.queue.set(this.qn++, e); }
            else if (tq < e.t) e.t = tq;                                                // the note starts with the first ball
            e.l += this.pl[b]; e.r += this.pr[b];
          }
        }
        this.dU = w1; this.fresh = false;
      }
      this.prevT1 = t1; this.lastOk = true;
      const ready = [];
      for (const [key, e] of this.queue) if (e.t < t1) { ready.push(e); e.done = true; this.queue.delete(key); }
      if (!pure) ready.sort((a, b) => a.t - b.t);
      for (const e of ready) {
        const x = Math.max(0, (e.t - t0) * this.sr);
        if (pure) this.inject(e, x, n); else this.noteOn(e, x, n);
      }
    }
    for (let i = 0; i < NR; i++) {
      if (!this.active[i]) continue;
      const hit = this.hit[i];
      let e = 0;
      for (let p = 0; p < this.NP; p++) {
        const j = i * this.NP + p, c1 = this.c1[j], c2 = this.c2[j], o = j * 128;
        const d1l = this.d1l, d0l = this.d0l, d1r = this.d1r, d0r = this.d0r;
        let l1 = this.yl1[j], l2 = this.yl2[j], r1 = this.yr1[j], r2 = this.yr2[j], acc = 0;
        for (let s = 0; s < n; s++) {
          const nl = c1 * l1 - c2 * l2, nr = c1 * r1 - c2 * r2;
          l2 = l1; l1 = nl; r2 = r1; r1 = nr;
          L[s] += nl * this.G; R[s] += nr * this.G;
          if (hit) { l1 += d1l[o + s]; l2 += d0l[o + s]; r1 += d1r[o + s]; r2 += d0r[o + s]; }
        }
        this.yl1[j] = l1; this.yl2[j] = l2; this.yr1[j] = r1; this.yr2[j] = r2;
        e += Math.abs(l1) + Math.abs(l2) + Math.abs(r1) + Math.abs(r2) + acc;
        if (hit) { d1l.fill(0, o, o + 128); d0l.fill(0, o, o + 128); d1r.fill(0, o, o + 128); d0r.fill(0, o, o + 128); }
      }
      if (hit) this.hit[i] = 0;
      else if (e < 1e-7) { this.active[i] = 0; for (const a of [this.yl1, this.yl2, this.yr1, this.yr2]) a.fill(0, i * this.NP, (i + 1) * this.NP); }
    }
  }
}

// One object takes every message from the page and renders blocks of 128 samples (used by the worklet and the fallback).
const MERGE = 0.02;                              // seconds: one ring's landings closer than this make one note
const LATEST_WINS = new Set(['synth', 'groove', 'bass', 'gains', 'mix']);   // whole-state messages: the newest copy wins
class BBEngine {
  constructor(sr) { this.sr = sr; this.model = new BBModel(); this.synth = new BBSynth(sr); this.clock = {simAnchor: 0, acAnchor: 0, running: false}; this.later = []; }
  handle(m, scheduled) {
    const s = this.synth;
    // A batch for the next bar line carries full snapshots of the synth, groove, bass and mix settings as they were when
    // it was made. A newer snapshot sent straight away (a mute, a level, a step of the tour) must not be undone when that
    // batch lands: it takes the place of the batch's older copy and lands with it, at the bar line.
    if (!scheduled && LATEST_WINS.has(m.cmd) && this.later.length) {
      let replaced = false;
      for (const b of this.later) for (let k = 0; k < b.msgs.length; k++) if (b.msgs[k].cmd === m.cmd) { b.msgs[k] = m; replaced = true; }
      if (replaced) return;
    }
    switch (m.cmd) {
      case 'many': for (const x of m.msgs) this.handle(x); break;   // several sent together: all applied before the next block
      case 'clock': this.clock = m; break;
      case 'at': this.later.push(m); this.later.sort((a, b) => a.t - b.t); break;   // settings changed for the next bar line
      case 'voice': s.setRings(m); break;                 // new notes or timbre, same rhythm: no restart
      case 'gains': s.setGains(m.amp); break;             // mute / unmute voices
      case 'mix': s.G = m.G; break;                       // the equation's fixed gain
      case 'groove': s.setQuant(m.q); s.beat.configure(m.beat); break;
      case 'synth': s.setSynth(m); break;
      case 'drone': s.drone.set(m); break;            // coherence from the page
      case 'bass': s.bass.configure(m); break;
      case 'kit': s.beat.setSample(m.slot, m.data); break;
      case 'kitset': s.beat.setKit(m.data, m.choke); break;   // a genre's kit (or the generic one), at the bar line
      case 'audition': s.beat.audition(m.slot); break;
      default: this.model.apply(m); if (m.cmd === 'setup') s.setRings(m);
    }
  }
  render(L, R, n, ctxTime) {
    // a batch due at sim time t is applied at the start of the block that contains t (at most 2.9 ms early)
    while (this.later.length && this.later[0].t < this.clock.simAnchor + (ctxTime - this.clock.acAnchor) + n / this.sr) for (const m of this.later.shift().msgs) this.handle(m, true);
    const c = this.clock;
    this.synth.render(L, R, n, c.simAnchor + (ctxTime - c.acAnchor), c.running && this.model.N > 0, this.model);
    if (this.synth.meters) { if (this.onMeter) this.onMeter(this.synth.meters); this.synth.meters = null; }
  }
}

// ---- Max for Live: the same decisions as BBEngine, played as MIDI notes instead of sound. Every note is stamped with
// the beat of Live's song position it belongs to, and sent a little ahead; Max holds each one back until Live's
// transport reaches its beat, so the timing is Live's own, whatever the browser is doing.
//   rings: one MIDI channel per ring (1 to 12), its note as in the app, velocity = how much of the ring lands
//   drums: channel 16, on the first 16 pads of a Drum Rack (kick C1 36, rim C#1 37, snare D1 38, clap D#1 39, closed hat F#1 42,
//          shaker G#1 44, open hat A#1 46, conga B1 47), or General MIDI (shaker 70, conga 63)
//   sub: channel 13 (the sine under the kick, on the key's root);  bass: channel 14;  drone: channel 15, held notes,
//   with CC 1 = how in step the balls are (the bloom) and CC 11 = its swell
const MIDI_PART = {rings: 0, drums: 1, bass: 2, drone: 3, sub: 4};
const MIDI_CH = {drums: 15, bass: 13, drone: 14, sub: 12};
const PAD_NOTE = [36, 38, 39, 42, 46, 44, 37, 47], GM_NOTE = [36, 38, 39, 42, 46, 70, 37, 63];   // kick snare clap hatC hatO shaker rim conga
const LEVEL_UNITY = {rings: 0.8, drone: 0.5, bass: 0.6, drums: 0.3};     // the app's usual levels: velocity as made there
const midiOf = f => Math.max(0, Math.min(127, Math.round(69 + 12 * Math.log2(f / 440))));
class BBEvents {
  constructor() {
    this.model = new BBModel(); this.beat = new BBBeat(100); this.bass = new BBBass(100); this.drone = new BBDrone(100);
    this.clock = {simAnchor: 0, beatAnchor: 0, simBpm: 120, running: false};
    this.later = []; this.q = null; this.R = null; this.lvRings = 1; this.lvDrone = 0.5;
    this.opt = {vel: true, drums: PAD_NOTE.slice()};
    this.out = []; this.offs = new Map(); this.Bdone = null;
    this.dr = {cs: 0, notes: [], key: '', cc1: -1, cc11: -1, ccB: -1e9};
    this.count = 0;
  }
  sim(B) { const c = this.clock; return c.simAnchor + (B - c.beatAnchor) * 60 / c.simBpm; }
  beatOf(t) { const c = this.clock; return c.beatAnchor + (t - c.simAnchor) * c.simBpm / 60; }
  handle(m, scheduled) {
    if (!scheduled && LATEST_WINS.has(m.cmd) && this.later.length) {           // (as in BBEngine: the newest copy wins)
      let replaced = false;
      for (const b of this.later) for (let k = 0; k < b.msgs.length; k++) if (b.msgs[k].cmd === m.cmd) { b.msgs[k] = m; replaced = true; }
      if (replaced) return;
    }
    switch (m.cmd) {
      case 'many': for (const x of m.msgs) this.handle(x); break;
      case 'clock': this.setClock(m); break;
      case 'at':                                   // settings for a bar line; while stopped (or meant for now) they land at once
        if (!this.clock.running || m.t < -1e8) { for (const x of m.msgs) this.handle(x, true); break; }
        this.later.push(m); this.later.sort((a, b) => a.t - b.t); break;
      case 'voice': this.setRings(m); break;
      case 'gains': this.setGains(m.amp); break;
      case 'groove': this.q = m.q && m.q.g > 0 ? m.q : null; this.beat.configure(m.beat); break;
      case 'synth': this.lvRings = m.level == null ? 1 : m.level; this.lvDrone = m.drone || 0; this.drone.set({amt: m.drone || 0, f: m.droneHz, ...(m.droneSet || {})}); break;
      case 'drone': this.drone.set(m); break;
      case 'bass': this.bass.configure(m); break;
      case 'midiopt': Object.assign(this.opt, m.opt); break;
      case 'mix': case 'kit': case 'kitset': case 'audition': break;
      default: this.model.apply(m); if (m.cmd === 'setup') this.setRings(m);
    }
  }
  setClock(m) {
    const was = this.clock.running;
    this.clock = {simAnchor: m.simAnchor, beatAnchor: m.beatAnchor, simBpm: m.simBpm || this.clock.simBpm, running: !!m.running};
    if (was && !this.clock.running) this.stopAll();
    else if (!was && this.clock.running) this.Bdone = m.startB != null ? m.startB : null;   // (from where playing began)
  }
  setRings(m) {
    const NR = m.freq.length, N = m.pan.length;
    this.R = {NR, freq: Float64Array.from(m.freq), dec: Float64Array.from(m.dec), count: m.count, ringOf: m.ring, panOf: m.pan,
      pl: new Float32Array(N), pr: new Float32Array(N), amp: new Float64Array(NR), ampMax: 1, off: new Float32Array(N), last: new Float64Array(N),
      b0: new Float64Array(NR), b1: new Float64Array(NR), queue: new Map(), qn: 0, open: new Array(NR).fill(null), lastOk: false, prevT1: -1, dU: 0, fresh: true};
    this.setGains(m.amp);
  }
  setGains(amp) {
    const R = this.R; if (!R) return;
    R.amp = Float64Array.from(amp); R.ampMax = Math.max(1e-12, ...amp);
    for (let b = 0; b < R.pl.length; b++) { const a = amp[R.ringOf[b]] / R.count[R.ringOf[b]]; R.pl[b] = a * (1 - R.panOf[b]); R.pr[b] = a * (1 + R.panOf[b]); }
  }
  level(part) { return part === 'rings' ? this.lvRings : part === 'drone' ? this.lvDrone : part === 'bass' ? this.bass.level : this.beat.on ? this.beat.level : 0; }
  velMul(part) {                     // a part's level shapes its velocities (gently); at 0 (or muted) it plays nothing
    const l = this.level(part);
    if (!(l > 0)) return 0;
    return this.opt.vel ? Math.max(0.5, Math.min(1.4, Math.sqrt(l / LEVEL_UNITY[part]))) : 1;
  }
  emit(B, part, status, d1, d2) { this.out.push(B, part, status, d1, d2); }
  take() { const o = this.out; this.out = []; return o; }
  // a note: on now, off after dur. The same note still sounding on that channel ends just before the new one starts
  note(part, ch, n, vel, t, dur, legato) {
    if (!(vel >= 0.5)) return;
    n = Math.max(0, Math.min(127, Math.round(n))); vel = Math.max(1, Math.min(127, Math.round(vel)));
    const B = this.beatOf(t), key = part * 4096 + ch * 128 + n, o = this.offs.get(key);
    if (o) { this.emit(Math.min(o.B, B - 0.002), part, 0x80 | ch, n, 0); this.offs.delete(key); }
    if (legato) for (const [, p] of this.offs) if (p.part === part && p.ch === ch) p.B = Math.max(p.B, this.beatOf(t + 0.012));
    this.emit(B, part, 0x90 | ch, n, vel);
    this.offs.set(key, {B: this.beatOf(t + Math.max(0.02, dur)), part, ch, n});
    this.count++;
  }
  flushOffs(Bupto) { for (const [key, o] of this.offs) if (o.B <= Bupto) { this.emit(o.B, o.part, 0x80 | o.ch, o.n, 0); this.offs.delete(key); } }
  flushLater() { while (this.later.length) for (const m of this.later.shift().msgs) if (m.cmd !== 'clock') this.handle(m, true); }
  stopAll() {                        // the transport stopped: everything sounding ends now (beat -1: at once)
    for (const [, o] of this.offs) this.emit(-1, o.part, 0x80 | o.ch, o.n, 0);
    this.offs.clear();
    for (const n of this.dr.notes) this.emit(-1, MIDI_PART.drone, 0x80 | MIDI_CH.drone, n, 0);
    Object.assign(this.dr, {notes: [], key: '', cc1: -1, cc11: -1, ccB: -1e9});
    if (this.R) { this.R.lastOk = false; this.R.queue.clear(); }
    this.flushLater(); this.Bdone = null;
  }
  // Everything up to Live's beat Bahead (Bnow: where the transport is now). Settings waiting for a bar line land
  // exactly there, between two windows, as in the sound engine.
  advance(Bnow, Bahead) {
    if (!this.clock.running) { this.flushLater(); return; }
    if (this.Bdone === null || this.Bdone < Bnow - 2 || this.Bdone > Bahead + 2) this.Bdone = Bnow;   // started, or the song position jumped
    for (let guard = 0; this.Bdone < Bahead - 1e-9 && guard < 600; guard++) {
      let t0 = this.sim(this.Bdone);
      while (this.later.length && this.later[0].t <= t0 + 1e-9) {
        for (const m of this.later.shift().msgs) this.handle(m, true);
        if (!this.clock.running) return;
        t0 = this.sim(this.Bdone);
      }
      let t1 = Math.min(this.sim(Bahead), t0 + 0.025);
      if (this.later.length && this.later[0].t < t1) t1 = this.later[0].t;
      if (!(t1 > t0 + 1e-7)) t1 = t0 + 1e-6;
      if (this.model.N) { this.rings(t0, t1); this.drums(t0, t1); this.bassline(t0, t1); this.droneNotes(t0, t1); }
      this.Bdone = this.beatOf(t1);
    }
    this.flushOffs(this.Bdone);
  }
  // the rings: the landing finder of BBSynth.renderRings (merging, quantising), each landing a note
  rings(t0, t1) {
    const R = this.R, model = this.model;
    if (!R || model.NR !== R.NR || model.N !== R.pl.length) return;
    const NR = R.NR, look = Math.max(this.q ? this.q.g : 0, MERGE), ring = model.ring, off = R.off, N = model.N, last = R.last, open = R.open;
    if (!R.lastOk || Math.abs(t0 - R.prevT1) > 1e-4) { R.dU = t0; R.queue.clear(); open.fill(null); R.fresh = true; }
    const w0 = R.dU, w1 = t1 + look;
    if (w1 > w0) {
      model.prune(t0);
      model.offsets(w1, off);
      for (let i = 0; i < NR; i++) { R.b0[i] = model.ringBase(i, w0); R.b1[i] = model.ringBase(i, w1); }
      for (let b = 0; b < N; b++) {
        const i = ring[b], p1 = R.b1[i] + off[b], p0 = R.fresh ? R.b0[i] + off[b] : last[b], k = Math.ceil(p0);
        last[b] = p1;
        if (k < p1 && (R.pl[b] !== 0 || R.pr[b] !== 0)) {
          const th = w0 + (k - p0) / (p1 - p0) * (w1 - w0), tq = this.q ? quantiseTime(th, this.q) : th;
          let e = open[i];
          if (!e || e.done || Math.abs(tq - e.t) > MERGE) { e = {t: tq, i, l: 0, r: 0, done: false}; open[i] = e; R.queue.set(R.qn++, e); }
          else if (tq < e.t) e.t = tq;
          e.l += R.pl[b]; e.r += R.pr[b];
        }
      }
      R.dU = w1; R.fresh = false;
    }
    R.prevT1 = t1; R.lastOk = true;
    const mul = this.velMul('rings'), ready = [];
    for (const [key, e] of R.queue) if (e.t < t1) { ready.push(e); e.done = true; R.queue.delete(key); }
    ready.sort((a, b) => a.t - b.t);
    for (const e of ready) {
      const i = e.i, a = R.amp[i];
      if (!(a > 0) || !(mul > 0)) continue;
      const v = (e.l + e.r) / (2 * a) * Math.sqrt(a / R.ampMax);                // the share of the ring landing, by the ring's level
      this.note(MIDI_PART.rings, i % 12, midiOf(R.freq[i]), (1 + 126 * Math.min(1, v) ** 0.7) * mul, Math.max(e.t, t0), Math.max(0.15, Math.min(4, R.dec[i] * 0.5)));
    }
  }
  drums(t0, t1) {
    const B = this.beat; if (!B.on || !B.rows) return;
    const mul = this.velMul('drums'); if (!(mul > 0)) return;
    for (const h of B.hits(t0, t1)) {
      const vn = Math.min(1, h.v / Math.max(1e-6, B.level));
      if (h.i === 8) { if (B.subHz > 0) this.note(MIDI_PART.sub, MIDI_CH.sub, midiOf(B.subHz), 127 * vn * mul, h.t, 0.4); }
      else this.note(MIDI_PART.drums, MIDI_CH.drums, this.opt.drums[h.i] || PAD_NOTE[h.i], 127 * vn * mul, h.t, 0.06);
    }
  }
  bassline(t0, t1) {
    const S = this.bass; if (S.style === 'off' || !this.model.T) return;
    const mul = this.velMul('bass');
    for (let k = Math.floor(t0 / S.step) - 1; S.stepTime(k) < t1; k++) {
      const tk = S.stepTime(k); if (tk < t0) continue;
      const e = S.decide(k, this.model); if (!e || !(mul > 0)) continue;      // (decided even when silent: it remembers)
      const gate = S.step * (S.style === 'rolling' ? 0.55 : 0.7 + 0.2 * S.slide);
      this.note(MIDI_PART.bass, MIDI_CH.bass, midiOf(e.hz), (e.accent ? 127 : 22 + 100 * e.v) * mul, e.t, gate, e.slide);
    }
  }
  // the drone: held notes (root, fifth and octave, or each ring's note), changed only where they differ; how in step
  // the balls are comes as CC 1, rising and fading as the app's drone does, and its swell as CC 11
  droneNotes(t0, t1) {
    const D = this.drone, S = this.dr, mul = this.velMul('drone'), B = this.beatOf(t0);
    const up = D.c > S.cs; S.cs += (D.c - S.cs) * (1 - Math.exp(-(t1 - t0) / Math.max(0.01, up ? D.rise : D.fade)));
    let want = [];
    if (mul > 0) {
      if (D.voice === 'rings' && D.ringHz.length) want = [...new Set(D.ringHz.map(midiOf))].sort((a, b) => a - b).slice(0, 12);
      else if (D.f > 0) { const r = midiOf(D.f); want = [r, r + 7, r + 12]; }
    }
    const key = want.join(',');
    if (key !== S.key) {
      for (const n of S.notes) if (!want.includes(n)) this.emit(B - 0.002, MIDI_PART.drone, 0x80 | MIDI_CH.drone, n, 0);
      for (const n of want) if (!S.notes.includes(n)) this.emit(B, MIDI_PART.drone, 0x90 | MIDI_CH.drone, n, Math.round(Math.min(127, 96 * mul)));
      S.notes = want; S.key = key;
    }
    if (S.notes.length && (B - S.ccB >= 0.06 || B < S.ccB)) {
      const cc1 = Math.round(127 * Math.max(0, Math.min(1, S.cs))), cc11 = Math.round(127 * Math.min(1, (0.45 + 0.55 * S.cs) * Math.min(1, mul)));
      if (cc1 !== S.cc1) { this.emit(B, MIDI_PART.drone, 0xB0 | MIDI_CH.drone, 1, cc1); S.cc1 = cc1; }
      if (cc11 !== S.cc11) { this.emit(B, MIDI_PART.drone, 0xB0 | MIDI_CH.drone, 11, cc11); S.cc11 = cc11; }
      S.ccB = B;
    }
  }
}

if (typeof registerProcessor === 'function') {
  registerProcessor('bb-synth', class extends AudioWorkletProcessor {
    constructor() { super(); this.engine = new BBEngine(sampleRate); this.port.onmessage = e => this.engine.handle(e.data); this.engine.onMeter = v => this.port.postMessage({cmd: 'meters', v}); }
    process(inputs, outputs) {
      const out = outputs[0], L = out[0], R = out[1] || out[0];
      this.engine.render(L, R, L.length, currentTime);
      return true;
    }
  });
}
