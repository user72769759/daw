"""Hard techno sound pack for daw — all sounds synthesized from scratch (no samples used).
Key: G (kick/rumble/bass tail ~49 Hz = G1) so they sit together."""
import numpy as np
from scipy import signal
import sys, os

SR = 48000
OS = 4                      # oversampling for oscillators / nonlinear stages
RNG = np.random.default_rng(7)
OUT = sys.argv[1] if len(sys.argv) > 1 else '.'


def t_axis(dur, sr=SR):
    return np.arange(int(round(dur * sr))) / sr


def sos(kind, f, sr=SR, order=2):
    return signal.butter(order, f, btype=kind, fs=sr, output='sos')


def filt(x, kind, f, sr=SR, order=2):
    return signal.sosfilt(sos(kind, f, sr, order), x, axis=-1)


def peaking(x, f0, gain_db, q, sr=SR):
    A = 10 ** (gain_db / 40); w = 2 * np.pi * f0 / sr; al = np.sin(w) / (2 * q)
    b = [1 + al * A, -2 * np.cos(w), 1 - al * A]; a = [1 + al / A, -2 * np.cos(w), 1 - al / A]
    return signal.lfilter(np.array(b) / a[0], np.array(a) / a[0], x, axis=-1)


def svf(x, fc, q, sr, mode='lp'):
    """Zavalishin TPT state-variable filter with per-sample cutoff (stable under fast sweeps)."""
    fc = np.broadcast_to(np.clip(fc, 10, sr * 0.45), x.shape)
    g = np.tan(np.pi * fc / sr); k = 1.0 / q
    a1 = 1 / (1 + g * (g + k)); a2 = g * a1; a3 = g * a2
    ic1 = ic2 = 0.0; y = np.empty_like(x)
    for i in range(len(x)):
        v3 = x[i] - ic2; v1 = a1[i] * ic1 + a2[i] * v3; v2 = ic2 + a2[i] * ic1 + a3[i] * v3
        ic1 = 2 * v1 - ic1; ic2 = 2 * v2 - ic2
        y[i] = v2 if mode == 'lp' else v1 if mode == 'bp' else x[i] - k * v1 - v2
    return y


def saw(phase):            # phase in cycles; band-limited enough after oversampling + decimation
    return 2 * (phase % 1.0) - 1


def osc_phase(freq, sr):
    return np.cumsum(freq) / sr


def down(x):
    return signal.resample_poly(x, 1, OS, axis=-1)


def fade(x, ms_in=0.0, ms_out=4.0):
    n = x.shape[-1]; e = np.ones(n)
    if ms_in: i = int(SR * ms_in / 1000); e[:i] = np.linspace(0, 1, i)
    o = int(SR * ms_out / 1000); e[n - o:] *= np.linspace(1, 0, o) ** 2
    return x * e


def norm(x, db=-0.5):
    x = x - np.mean(x, axis=-1, keepdims=True) * 0      # keep transient shape; DC removed by HP below
    return x / np.max(np.abs(x)) * 10 ** (db / 20)


def softlim(x, k=1.15):
    return np.tanh(k * x) / np.tanh(k)


def write24(path, x):
    x = np.atleast_2d(x); ch, n = x.shape
    pcm = np.ascontiguousarray(np.clip(np.round(x.T * 8388607), -8388608, 8388607).astype('<i4'))
    raw = pcm.view(np.uint8).reshape(n, ch, 4)[:, :, :3].tobytes()
    with open(path, 'wb') as f:
        f.write(b'RIFF'); f.write((36 + len(raw)).to_bytes(4, 'little')); f.write(b'WAVEfmt ')
        f.write((16).to_bytes(4, 'little')); f.write((1).to_bytes(2, 'little')); f.write(ch.to_bytes(2, 'little'))
        f.write(SR.to_bytes(4, 'little')); f.write((SR * ch * 3).to_bytes(4, 'little')); f.write((ch * 3).to_bytes(2, 'little'))
        f.write((24).to_bytes(2, 'little')); f.write(b'data'); f.write(len(raw).to_bytes(4, 'little')); f.write(raw)


G1 = 49.0   # tail pitch of kick / rumble / bass


# ---------------------------------------------------------------- 1. hard techno kick
def kick():
    sr = SR * OS; t = t_axis(0.5, sr)
    f = G1 + 560 * np.exp(-t / 0.0065) + 70 * np.exp(-t / 0.035)        # fast click-y drop, then body settles on G1
    body = np.sin(2 * np.pi * osc_phase(f, sr))
    env = np.where(t < 0.07, 1.0, np.exp(-(t - 0.07) / 0.15)) * np.minimum(1, t / 0.0006)
    x = body * env
    x = np.tanh(5.0 * x)                                                 # stage 1: squash the body square-ish
    x = peaking(x, 1150, 9, 0.7, sr)                                     # push the 'tok' + grit band hard before stage 2
    x = peaking(x, 3200, 4, 1.0, sr)
    x = peaking(x, 300, -5, 1.0, sr)                                     # keep low-mids from turning to mud
    x = np.tanh(4.5 * x + 0.25 * x * x)                                  # stage 2: brutal asymmetric drive
    x = x + 0.3 * np.sin(3.2 * x)                                        # light wavefold = metallic crunch
    x = np.clip(2.4 * x, -1, 1)                                          # stage 3: hard clip at 4x rate = flat-topped crunch
    x = filt(x, 'lowpass', 16000, sr, 2)                                 # smooth the clip edges before decimation
    x = down(x); t = t_axis(len(x) / SR)
    x = filt(x, 'highpass', 10, order=1)                                 # DC only: a higher HP tilts the flat tops and kills the crunch
    x = filt(x, 'lowpass', 9000, order=2)
    clk = filt(RNG.standard_normal(len(t)), 'highpass', 2500) * np.exp(-t / 0.0022) * 0.6
    clk += np.sin(2 * np.pi * 3100 * t) * np.exp(-t / 0.003) * 0.3
    x *= np.where(t < 0.055, 1, np.exp(-(t - 0.055) / 0.2))             # post-drive decay: keeps the crunch, lets the tail breathe
    x = softlim(x / np.max(np.abs(x)) + clk, 1.6)
    x *= np.where(t < 0.42, 1, np.cos(np.clip((t - 0.42) / 0.08, 0, 1) * np.pi / 2) ** 2)
    return fade(norm(x, -0.3), 0, 3)


# ---------------------------------------------------------------- 2. rumble (built from the kick)
def rumble(k):
    ir_t = t_axis(1.6)
    ir = RNG.standard_normal(len(ir_t)) * np.exp(-ir_t / 0.45)
    ir = filt(ir, 'lowpass', 1800, order=2); ir[:int(SR * 0.012)] = 0          # small pre-delay, dark room
    src = k[int(SR * 0.09):] * np.minimum(1, np.arange(len(k) - int(SR * 0.09)) / (SR * 0.01))   # settled tail only = exactly G1
    wet = signal.fftconvolve(src, ir)[:int(SR * 0.9)]
    x = filt(wet, 'highpass', 30, order=4)
    x = filt(x, 'lowpass', 260, order=4)
    x = x / np.max(np.abs(x))
    x = np.tanh(5.0 * x)                                                 # drive the tail = the 'rumble'
    x = filt(x, 'lowpass', 170, order=4)                                 # keep it sub/low-mid only
    x = peaking(x, G1, 3, 1.0); x = peaking(x, G1 * 2, 2, 1.2)           # lock energy on the kick's pitch (G1, G2)
    n = int(SR * 0.41); x = x[:n]; t = t_axis(0.41)                       # one beat at ~146 BPM
    duck = np.clip(t / 0.07, 0, 1) ** 1.6                                 # side-chain style swell after the kick
    tail = np.where(t < 0.24, 1, np.cos(np.clip((t - 0.24) / 0.17, 0, 1) * np.pi / 2) ** 1.5)
    x = filt(x * duck * tail, 'highpass', 25, order=2)
    return fade(norm(x, -1.0), 0, 4)


# ---------------------------------------------------------------- 3. screech synth shot (stereo)
def screech():
    dur = 0.78; sr = SR * OS; t = t_axis(dur, sr); f0 = 783.99                       # G5
    semis = -2.5 + 7.5 * (1 - np.exp(-t / 0.11)) + 0.35 * np.sin(2 * np.pi * 7.2 * t) * np.clip(t / 0.25, 0, 1)
    f = f0 * 2 ** (semis / 12)
    out = []
    for side, dets in ((0, (-19, -7, 4, 13)), (1, (-14, -3, 8, 21))):
        v = sum(saw(osc_phase(f * 2 ** (d / 1200), sr) + RNG.random()) for d in dets) / len(dets)
        idx = 2.8 * np.exp(-t / 0.16) + 0.6                                            # FM bite that settles
        fm = np.sin(2 * np.pi * osc_phase(f, sr) + idx * np.sin(2 * np.pi * osc_phase(f * 2.01, sr)))
        x = 0.7 * v + 0.45 * fm
        fc = 1300 + 4200 * (1 - np.exp(-t / 0.18))                                     # resonant sweep up = the screech
        x = svf(x, fc, 7.5, sr, 'bp') * 2.2 + 0.25 * x
        x = np.tanh(4.2 * x)
        out.append(down(x))
    x = np.vstack(out); t = t_axis(x.shape[1] / SR)
    x = filt(x, 'highpass', 180, order=2); x = filt(x, 'lowpass', 12500, order=2)
    x = peaking(x, 3200, -3, 1.4)                                                      # take the ear-piercing edge off
    env = np.minimum(1, t / 0.003) * np.where(t < 0.12, 1, np.exp(-(t - 0.12) / 0.2))
    x = x * env
    ir_t = t_axis(0.5); ir = RNG.standard_normal((2, len(ir_t))) * np.exp(-ir_t / 0.12); ir = filt(ir, 'lowpass', 6000)
    rv = np.vstack([signal.fftconvolve(x[c], ir[c])[:x.shape[1]] for c in range(2)])
    x = x + 0.12 * rv / np.max(np.abs(rv)) * np.max(np.abs(x))
    return fade(norm(softlim(x, 1.1), -1.0), 0, 6)


# ---------------------------------------------------------------- 4. hard techno bass hit
def bass():
    dur = 0.5; sr = SR * OS; t = t_axis(dur, sr)
    f = 2 * G1 * (1 + 0.06 * np.exp(-t / 0.01))                                        # G2 with a tiny pluck bend
    x = 0.6 * saw(osc_phase(f, sr)) + 0.45 * np.sign(np.sin(2 * np.pi * osc_phase(f / 2, sr))) + 0.7 * np.sin(2 * np.pi * osc_phase(f / 2, sr))
    fc = 260 + 3800 * np.exp(-t / 0.055)
    x = svf(x, fc, 2.2, sr, 'lp')
    x = np.tanh(3.0 * x)
    x = down(x); t = t_axis(len(x) / SR)
    x = filt(x, 'highpass', 30, order=2); x = filt(x, 'lowpass', 7000, order=2)
    x = peaking(x, 900, 3, 1.0)                                                        # mid growl so it reads on small speakers
    env = np.minimum(1, t / 0.002) * np.where(t < 0.05, 1, np.exp(-(t - 0.05) / 0.13))
    x = filt(softlim(x * env, 1.2), 'highpass', 25, order=2)
    return fade(norm(x, -0.5), 0, 5)


# ---------------------------------------------------------------- 5. old school techno synth shot (stereo chord stab)
def oldschool():
    dur = 1.3; sr = SR * OS; t = t_axis(dur, sr)
    notes = [196.00, 233.08, 293.66, 349.23, 440.00]                                    # G minor 9 stab (G Bb D F A)
    out = []
    for side, det in ((0, -8), (1, 8)):
        x = np.zeros_like(t)
        for i, f in enumerate(notes):
            x += saw(osc_phase(np.full_like(t, f * 2 ** ((det + (i % 2) * 3) / 1200)), sr) + RNG.random())
            x += 0.5 * np.sign(np.sin(2 * np.pi * osc_phase(np.full_like(t, f / 2 * 2 ** (-det / 1200)), sr)))
        x /= len(notes)
        fc = 700 + 5200 * np.exp(-t / 0.09)                                              # classic plucky filter envelope
        x = svf(x, fc, 2.6, sr, 'lp')
        x = np.tanh(2.4 * x)
        out.append(down(x))
    x = np.vstack(out); t = t_axis(x.shape[1] / SR)
    x = filt(x, 'highpass', 120, order=2)
    env = np.minimum(1, t / 0.002) * np.exp(-t / 0.22)
    x = x * env
    ir_t = t_axis(1.4); ir = RNG.standard_normal((2, len(ir_t))) * np.exp(-ir_t / 0.38); ir = filt(ir, 'lowpass', 5500); ir = filt(ir, 'highpass', 250)
    rv = np.vstack([signal.fftconvolve(x[c], ir[c])[:x.shape[1]] for c in range(2)])
    x = x + 0.28 * rv / np.max(np.abs(rv)) * np.max(np.abs(x))
    return fade(norm(softlim(x, 1.05), -1.0), 0, 30)


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    k = kick()
    sounds = {'ht-kick.wav': k, 'ht-rumble.wav': rumble(k), 'ht-screech.wav': screech(),
              'ht-bass.wav': bass(), 'ht-oldschool-stab.wav': oldschool()}
    for name, x in sounds.items():
        write24(os.path.join(OUT, name), x)
        print(name, x.shape)
