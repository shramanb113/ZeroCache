"""Original hard-techno bed for the Zerocache brag video (22.5 s).

Pure numpy/scipy synthesis, seeded, no samples. The tempo map is anchored so the
three video hits land exactly on kick/impact events:
  5.80s  "$0.00" slam      = beat 13   (drop 1)
  9.50s  cached-run snap   = beat 22   (drop 2)
 17.91s  ZEROCACHE wordmark= beat 42   (final hit)
Average ~144 BPM; tempo drifts <3% between anchors.
"""
import sys
import numpy as np
import scipy.signal as sg
from scipy.io import wavfile

SR = 48000
DUR = 22.5
N = int(SR * DUR)
rng = np.random.default_rng(1437)

ANCH_N = [0, 13, 22, 42, 60]
BEAT = 0.4175
ANCH_T = [5.80 - 13 * BEAT, 5.80, 9.50, 17.91, 17.91 + 18 * BEAT]


def bt(n):
    return float(np.interp(n, ANCH_N, ANCH_T))


def sos(kind, fc, order=4):
    return sg.butter(order, fc, kind, fs=SR, output="sos")


def tarr(n):
    return np.arange(n) / SR


def new():
    return np.zeros((2, N))


def place(buf, t, sig, gain=1.0, pan=0.0):
    i = int(round(t * SR))
    if i < 0 or i >= N:
        return
    j = min(N, i + len(sig))
    s = sig[: j - i] * gain
    ang = (pan + 1) * np.pi / 4
    buf[0, i:j] += s * np.cos(ang)
    buf[1, i:j] += s * np.sin(ang)


def saw(f, n, ph0=0.0):
    f = np.broadcast_to(np.asarray(f, dtype=float), (n,))
    ph = ph0 + np.cumsum(f) / SR
    return 2 * (ph % 1.0) - 1


# ---------------------------------------------------------------- voices
def make_kick(dur=0.38, drive=2.6, f0=46, f1=215, tau=0.026, decay=0.15):
    t = tarr(int(dur * SR))
    f = f0 + (f1 - f0) * np.exp(-t / tau)
    ph = 2 * np.pi * np.cumsum(f) / SR
    body = np.sin(ph) * np.exp(-t / decay) * (1 - np.exp(-t / 0.0015))
    click = sg.sosfilt(sos("hp", 3000, 2), rng.standard_normal(len(t))) * np.exp(-t / 0.002) * 0.3
    k = np.tanh((body + click) * drive) / np.tanh(drive)
    return k


KICK = make_kick()
KICK_SOFT = sg.sosfilt(sos("lp", 95), KICK) * 1.6


def make_hat(dur, decay, hp=7000):
    n = int(dur * SR)
    t = tarr(n)
    x = sg.sosfilt(sos("hp", hp), rng.standard_normal(n))
    return x * np.exp(-t / decay) * (1 - np.exp(-t / 0.0004))


HATS_C = [make_hat(0.07, 0.016 + 0.004 * i) for i in range(6)]
HAT_O = make_hat(0.28, 0.075, 6000)


def make_clap():
    n = int(0.34 * SR)
    t = tarr(n)
    x = sg.sosfilt(sos("bp", [900, 3200], 2), rng.standard_normal(n))
    env = np.zeros(n)
    for d in (0.0, 0.011, 0.022):
        env += np.where(t >= d, np.exp(-(t - d) / 0.010), 0) * 0.55
    env += np.where(t >= 0.03, np.exp(-(t - 0.03) / 0.09), 0)
    return x * env


CLAP = make_clap()


def make_snare():
    n = int(0.2 * SR)
    t = tarr(n)
    x = sg.sosfilt(sos("bp", [1500, 7500], 2), rng.standard_normal(n)) * np.exp(-t / 0.055)
    tone = np.sin(2 * np.pi * 190 * t) * np.exp(-t / 0.045) * 0.5
    return x + tone


SNARE = make_snare()


def make_rim():
    n = int(0.05 * SR)
    t = tarr(n)
    return (np.sin(2 * np.pi * 1750 * t) + 0.5 * np.sin(2 * np.pi * 2650 * t)) * np.exp(-t / 0.010)


RIM = make_rim()


def make_boom(dur=2.2):
    t = tarr(int(dur * SR))
    f = 36 + 44 * np.exp(-t / 0.11)
    body = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.75)
    thud = sg.sosfilt(sos("lp", 220), rng.standard_normal(len(t))) * np.exp(-t / 0.06) * 2.0
    return np.tanh((body + thud) * 1.4)


BOOM = make_boom()


def make_crash(dur=1.6, decay=0.5):
    t = tarr(int(dur * SR))
    x = sg.sosfilt(sos("hp", 3500), rng.standard_normal(len(t)))
    return x * np.exp(-t / decay) * (1 - np.exp(-t / 0.002))


CRASH = make_crash()
REV_CRASH = make_crash(1.3, 0.42)[::-1].copy()  # swells INTO its end point


def stab(freqs, dur=0.24, lp=3300, decay=0.10, det=(-7, 0, 7)):
    n = int(dur * SR)
    t = tarr(n)
    x = np.zeros(n)
    for f in freqs:
        for c in det:
            x += saw(f * 2 ** (c / 1200), n, rng.random())
    env = (1 - np.exp(-t / 0.002)) * (0.25 + 0.75 * np.exp(-t / decay))
    env *= np.clip((dur - t) / 0.02, 0, 1)
    x = sg.sosfilt(sos("lp", lp, 4), x * env)
    return x / (len(freqs) * len(det)) * 2.4


def offbeat_bass(f, dur=0.15):
    n = int(dur * SR)
    t = tarr(n)
    x = saw(f, n) * 0.9 + np.sin(2 * np.pi * f * t) * 0.9
    x = sg.sosfilt(sos("lp", 210, 4), x)
    return np.tanh(x * 1.6) * (1 - np.exp(-t / 0.003)) * np.exp(-t / 0.075) * np.clip((dur - t) / 0.02, 0, 1)


def svf_lp(x, fc, q):
    """Chamberlin state-variable low-pass, per-sample cutoff (Hz)."""
    f = np.minimum(2 * np.sin(np.pi * np.minimum(fc, SR * 0.22) / SR), 1.3).tolist()
    xs = x.tolist()
    out = [0.0] * len(xs)
    low = band = 0.0
    for i in range(len(xs)):
        low += f[i] * band
        high = xs[i] - low - q * band
        band += f[i] * high
        out[i] = low
    return np.array(out)


def riser(t0, t1, f_lo=250, f_hi=9000):
    T = t1 - t0
    n = int(T * SR)
    t = tarr(n)
    p = t / T
    f = f_lo * (f_hi / f_lo) ** p
    ph = 2 * np.pi * np.cumsum(f) / SR
    ring = rng.standard_normal(n) * np.sin(ph) * p ** 1.8
    tone = np.sin(ph) * p ** 1.6 * 0.22
    L = ring * 0.8 + tone
    R = np.roll(ring, 220) * 0.8 + tone
    return L, R


# ---------------------------------------------------------------- stems
stems = {k: new() for k in ("kick", "bass", "acid", "hats", "perc", "stab", "drone", "fx")}
rev = new()  # reverb send
kick_times = []  # for sidechain

# ----- intro 0 -> 5.80 : tension build (n 0..13)
# muffled heartbeat kick, rising
for n in range(1, 13):
    g = 0.42 + 0.05 * n
    place(stems["kick"], bt(n), KICK_SOFT, g)

# dark detuned drone (Reese) that slowly opens
t_d = tarr(int(5.74 * SR))
dr = saw(55 * 2 ** (-9 / 1200), len(t_d)) + saw(55 * 2 ** (9 / 1200), len(t_d), 0.3)
dr_lo = sg.sosfilt(sos("lp", 110), dr)
dr_hi = sg.sosfilt(sos("lp", 850), dr)
p = np.clip(t_d / 5.74, 0, 1) ** 2
drone = (dr_lo * (1 - p) + dr_hi * p) * (0.55 + 0.45 * p)
drone *= np.clip(t_d / 0.4, 0, 1)
stems["drone"][0, : len(drone)] += drone * 0.55
stems["drone"][1, : len(drone)] += np.roll(drone, 90) * 0.55

# crescendo 16th hats from beat 4 (not during the final vacuum)
for k in range(int((13 - 4) * 4)):
    n = 4 + k / 4
    tt = bt(n)
    if tt > 5.72:
        break
    g = 0.05 + 0.20 * (k / 36.0)
    if k % 4 == 2:
        g *= 1.6
    place(stems["hats"], tt, HATS_C[k % 6], g, pan=(-0.35 if k % 2 else 0.35))

# snare roll 3.70 (beat 8) -> vacuum, accelerating and rising
roll_beats = [8, 9, 10, 10.5, 11, 11.25, 11.5, 11.75, 12, 12.125, 12.25, 12.375, 12.5, 12.625, 12.75, 12.85]
for i, n in enumerate(roll_beats):
    g = 0.22 + 0.5 * (i / len(roll_beats))
    place(stems["perc"], bt(n), SNARE, g, pan=0.0)
    place(rev, bt(n), SNARE, g * 0.25)

# risers
for (a, b) in ((3.70, 5.735),):
    L, R = riser(a, b)
    stems["fx"][0, int(a * SR): int(a * SR) + len(L)] += L * 0.55
    stems["fx"][1, int(a * SR): int(a * SR) + len(R)] += R * 0.55
place(stems["fx"], 5.80 - 1.3, REV_CRASH, 0.32)

# ----- DROP 1 @ 5.80 (beat 13 .. 21)
place(stems["fx"], 5.80, BOOM, 0.95)
place(stems["fx"], 5.80, CRASH, 0.35)
place(rev, 5.80, CRASH, 0.15)
place(stems["stab"], 5.80, stab([220, 261.63, 233.08, 329.63], 0.5, 3600, 0.16), 0.55)
place(rev, 5.80, stab([220, 261.63, 233.08, 329.63], 0.5, 3600, 0.16), 0.35)

BASS_ROOT = {0: 55.0, 1: 55.0, 2: 58.27, 3: 55.0, 4: 49.0}


def four_floor(n0, n1, gain=1.0):
    for n in range(n0, n1):
        place(stems["kick"], bt(n), KICK, gain)
        kick_times.append(bt(n))


four_floor(13, 21)
four_floor(22, 53)

# offbeat bass (n + 0.5)
for n in range(13, 21):
    place(stems["bass"], bt(n + 0.5), offbeat_bass(BASS_ROOT[((n - 13) // 4) % 5]), 0.95)
for n in range(22, 53):
    if n >= 42:
        root = 55.0
    else:
        root = BASS_ROOT[((n - 22) // 4) % 5]
    place(stems["bass"], bt(n + 0.5), offbeat_bass(root), 0.95)

# hats: open offbeat + ghost 16ths
for n in range(13, 21):
    place(stems["hats"], bt(n + 0.5), HAT_O, 0.42, pan=0.25)
    for s in (0.25, 0.75):
        place(stems["hats"], bt(n + s), HATS_C[int(rng.integers(0, 6))], 0.16, pan=-0.3)
for n in range(22, 53):
    place(stems["hats"], bt(n + 0.5), HAT_O, 0.42, pan=0.25)
    for k, s in enumerate((0.0, 0.25, 0.75)):
        place(stems["hats"], bt(n + s), HATS_C[int(rng.integers(0, 6))], 0.14 + 0.1 * (k == 1), pan=(-0.35 if k % 2 else 0.35))

# claps on 2 & 4 (drop 1 from beat 15; main from beat 22)
for n in range(15, 21):
    if (n - 13) % 2 == 1:
        place(stems["perc"], bt(n), CLAP, 0.55)
        place(rev, bt(n), CLAP, 0.28)
for n in range(22, 53):
    if (n - 22) % 2 == 1:
        place(stems["perc"], bt(n), CLAP, 0.6)
        place(rev, bt(n), CLAP, 0.3)

# 3+3+2 syncopated rim ticks (16th steps 2,5,9,14 of each bar) from beat 17
def bars(n0, n1):
    n = n0
    while n + 4 <= n1 + 0.001:
        yield n
        n += 4


for b0 in list(bars(17, 21)) + list(bars(22, 42)) + [42, 46, 50]:
    for s in (2, 5, 9, 14):
        place(stems["perc"], bt(b0 + s / 4), RIM, 0.32, pan=0.5 if s in (5, 14) else -0.5)

# ----- pickup fill into drop 2 (beat 21 -> 9.44) : 16th snares + reverse crash
for k in range(0, 8):
    n = 21 + k / 8
    tt = bt(n)
    if tt > 9.44:
        break
    place(stems["perc"], tt, SNARE, 0.25 + 0.4 * k / 8)
place(stems["fx"], 9.50 - 1.3, REV_CRASH, 0.3)

# ----- DROP 2 @ 9.50 (beat 22)
place(stems["fx"], 9.50, BOOM, 1.0)
place(stems["fx"], 9.50, CRASH, 0.4)
place(rev, 9.50, CRASH, 0.2)
CH = [220, 261.63, 233.08, 329.63, 440]
place(stems["stab"], 9.50, stab(CH, 0.6, 3800, 0.2), 0.6)
place(rev, 9.50, stab(CH, 0.6, 3800, 0.2), 0.35)

# ----- final build (beat 38 -> 17.85) + FINAL HIT @ 17.91 (beat 42)
L, R = riser(bt(38), 17.85, 300, 10000)
a = int(bt(38) * SR)
stems["fx"][0, a: a + len(L)] += L * 0.5
stems["fx"][1, a: a + len(R)] += R * 0.5
place(stems["fx"], 17.91 - 1.3, REV_CRASH, 0.35)
for i, n in enumerate([39, 39.5, 40, 40.5, 41, 41.25, 41.5, 41.75, 41.875]):
    place(stems["perc"], bt(n), SNARE, 0.3 + 0.05 * i)
place(stems["fx"], 17.91, BOOM, 1.05)
place(stems["fx"], 17.91, CRASH, 0.45)
place(rev, 17.91, CRASH, 0.25)
CH2 = [110, 220, 261.63, 233.08, 329.63, 440]
big = stab(CH2, 1.7, 3000, 0.7)
place(stems["stab"], 17.91, big, 0.75)
place(rev, 17.91, big, 0.5)

# ----- syncopated chord stabs with ping-pong echo (main bars 3-5)
def stab_pp(t, notes, gain, beat):
    s = stab(notes, 0.2, 3300, 0.085)
    place(stems["stab"], t, s, gain)
    d = beat * 0.75
    for k, g in enumerate((0.5, 0.26, 0.13), start=1):
        place(stems["stab"], t + d * k, s, gain * g, pan=(-0.75 if k % 2 else 0.75))
    place(rev, t, s, gain * 0.25)


CHORDS = [[220, 261.63, 329.63], [233.08, 293.66, 349.23], [220, 261.63, 329.63], [196, 233.08, 293.66]]
for bi, b0 in enumerate(bars(30, 42)):
    for s in (0, 3, 6):
        stab_pp(bt(b0 + s / 4), CHORDS[bi % 4], 0.5 if s == 0 else 0.36, 0.42)
for b0 in (46, 50):
    stab_pp(bt(b0), CHORDS[0], 0.42, 0.42)
    stab_pp(bt(b0 + 6 / 4), CHORDS[1], 0.3, 0.42)

# ----- acid line (303-style, phrygian) ------------------------------------
PAT_A = {0: (0, 1), 1: (0, 0), 3: (12, 0), 4: (0, 0), 6: (3, 0), 7: (0, 1), 8: (10, 0),
         10: (0, 0), 11: (1, 0), 12: (0, 1), 14: (7, 0), 15: (5, 0)}
PAT_B = {0: (0, 1), 2: (12, 0), 3: (0, 0), 4: (15, 1), 6: (12, 0), 7: (10, 0), 8: (0, 1),
         9: (0, 0), 11: (7, 0), 12: (1, 1), 13: (0, 0), 14: (3, 0), 15: (12, 1)}
PAT_C = {0: (0, 1), 1: (12, 0), 2: (0, 0), 3: (12, 1), 4: (0, 0), 5: (12, 0), 6: (0, 1), 7: (12, 0),
         8: (1, 1), 9: (13, 0), 10: (1, 0), 11: (13, 1), 12: (0, 1), 13: (12, 0), 14: (0, 0), 15: (12, 1)}


def acid_segment(n0, n1, patterns, fc_lo, fc_hi, gain, pan=0.0):
    t0, t1 = bt(n0), bt(n1)
    i0, i1 = int(t0 * SR), min(N, int(t1 * SR))
    n = i1 - i0
    freq = np.zeros(n)
    amp = np.zeros(n)
    envc = np.zeros(n)
    bars_ = int(round((n1 - n0) / 4))
    cur_f = 110.0
    for bi in range(bars_):
        pat = patterns[bi % len(patterns)]
        for st in range(16):
            a = int(bt(n0 + bi * 4 + st / 4) * SR) - i0
            b = int(bt(n0 + bi * 4 + (st + 1) / 4) * SR) - i0
            a, b = max(a, 0), min(b, n)
            if a >= b:
                continue
            if st in pat:
                semi, acc = pat[st]
                cur_f = 110.0 * 2 ** (semi / 12)
                freq[a:b] = cur_f
                tt = np.arange(b - a) / SR
                gate_len = (b - a) / SR * 0.8
                amp[a:b] = (0.75 + 0.35 * acc) * np.clip((gate_len - tt) / 0.006, 0, 1)
                envc[a:b] = (1.0 + 0.7 * acc) * np.exp(-tt / 0.13)
            else:
                freq[a:b] = cur_f
    # glide
    freq = sg.sosfilt(sos("lp", 40, 1), freq)
    freq = np.maximum(freq, 40)
    osc = saw(freq, n)
    sweep = np.linspace(0, 1, n) ** 1.3
    base = fc_lo + (fc_hi - fc_lo) * sweep
    fc = base * (1 + 1.6 * envc)
    y = svf_lp(osc, fc, 0.11)
    y = np.tanh(y * 2.2) * amp
    y = sg.sosfilt(sos("hp", 70, 2), y)
    place_arr = stems["acid"]
    ang = (pan + 1) * np.pi / 4
    place_arr[0, i0:i1] += y * np.cos(ang) * gain
    place_arr[1, i0:i1] += y * np.sin(ang) * gain


acid_segment(17, 21, [PAT_A], 260, 700, 0.42)
acid_segment(22, 42, [PAT_A, PAT_A, PAT_B, PAT_C, PAT_C], 380, 3000, 0.62)
acid_segment(42, 54, [PAT_A], 550, 1400, 0.36)

# ---------------------------------------------------------------- mix
# sidechain duck keyed to every full kick
duck = np.ones(N)
shape = 1 - 0.82 * np.exp(-tarr(int(0.32 * SR)) / 0.085)
shape = np.minimum(1.0, shape + np.clip(tarr(len(shape)) / 0.32, 0, 1) ** 3)
for tk in kick_times:
    i = int(tk * SR)
    j = min(N, i + len(shape))
    duck[i:j] = np.minimum(duck[i:j], shape[: j - i])

# vacuum gaps right before each hit
gate = np.ones(N)
for (a, b) in ((5.735, 5.80), (9.44, 9.50), (17.85, 17.91)):
    i, j = int(a * SR), int(b * SR)
    gate[i:j] = 0.0
    r = int(0.004 * SR)
    gate[i - r: i] = np.linspace(1, 0, r)

# reverb bus
ir_n = int(1.5 * SR)
ir_t = tarr(ir_n)
ir = np.stack([rng.standard_normal(ir_n) * np.exp(-ir_t / 0.32) for _ in range(2)])
ir = sg.sosfilt(sos("hp", 250, 2), ir, axis=1)
rev_out = np.stack([sg.fftconvolve(rev[c], ir[c])[:N] for c in range(2)]) * 0.05

ducked = ("bass", "acid", "stab", "drone")
mix = new()
lvl = {"kick": 1.0, "bass": 0.9, "acid": 1.0, "hats": 0.8, "perc": 0.85, "stab": 0.85, "drone": 0.9, "fx": 0.85}
for k, s in stems.items():
    x = s * lvl[k]
    if k in ducked:
        x = x * duck
    if k != "fx":
        x = x * gate
    mix += x
mix += rev_out * gate

# master: hp, glue-saturate, normalise, fades
mix = sg.sosfilt(sos("hp", 28, 2), mix, axis=1)
mix = np.tanh(mix * 1.15) / np.tanh(1.15)
fade_in = np.clip(tarr(N) / 0.03, 0, 1)
fade_out = np.clip((DUR - tarr(N)) / 1.2, 0, 1) ** 1.5
mix *= fade_in * fade_out
mix *= 0.40 / np.max(np.abs(mix))  # ~ -14 LUFS integrated, true peak well under -1 dBTP

out = sys.argv[1] if len(sys.argv) > 1 else "techno.wav"
wavfile.write(out, SR, mix.T.astype(np.float32))
print("wrote", out, "peak", float(np.max(np.abs(mix))), "kicks", len(kick_times))
