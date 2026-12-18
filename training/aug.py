"""Mic-realism augmentation. Linear parts (room IR + phone-mic EQ) are applied identically to every stem
(so targets stay = sum-consistent reverberant stems); noise is added to the mixture only."""
import numpy as np, torch
SR = 44100

def make_fir(rng, n_ir=None):
    """Synthetic room IR (direct + exponentially decaying noise tail, RT60 0.15-0.9 s) convolved with a
    phone-mic EQ (high-pass 80-250 Hz, random tilt / presence bump, low-pass 7-16 kHz)."""
    rt60 = rng.uniform(0.15, 0.9); L = int(SR * min(rt60, 0.8)) if n_ir is None else n_ir
    t = np.arange(L) / SR
    tail = rng.standard_normal(L) * np.exp(-6.91 * t / rt60)
    pre = int(rng.uniform(0.002, 0.02) * SR); tail[:pre] = 0
    drr = 10 ** (rng.uniform(-3, 12) / 20)                   # direct-to-reverb ratio
    tail /= np.sqrt((tail ** 2).sum()) + 1e-9
    ir = tail; ir[0] += drr
    nf = 1 << int(np.ceil(np.log2(L + 1)))
    f = np.fft.rfftfreq(nf, 1 / SR); IR = np.fft.rfft(ir, nf)
    hp = rng.uniform(80, 250); lp = rng.uniform(7000, 16000)
    eq = 1 / np.sqrt(1 + (hp / np.maximum(f, 1)) ** 4) / np.sqrt(1 + (f / lp) ** 4)
    tilt = rng.uniform(-3, 3)                                # dB per octave around 1 kHz
    eq *= 10 ** (tilt * np.log2(np.maximum(f, 20) / 1000) / 20)
    pk, g = rng.uniform(2000, 5000), rng.uniform(0, 6)       # presence bump
    eq *= 10 ** (g * np.exp(-0.5 * (np.log2(np.maximum(f, 1) / pk) / 0.5) ** 2) / 20)
    h = np.fft.irfft(IR * eq, nf)[:L]
    return (h / (np.abs(np.fft.rfft(h)).max() + 1e-9)).astype(np.float32)

def fftconv(x, h):  # x [...,N] torch, h np [L] -> same length (causal)
    n = x.shape[-1] + len(h) - 1; nf = 1 << int(np.ceil(np.log2(n)))
    X = torch.fft.rfft(x, nf); Hh = torch.fft.rfft(torch.from_numpy(h).to(x.device), nf)
    return torch.fft.irfft(X * Hh, nf)[..., :x.shape[-1]]

def colored_noise(rng, n, kind=None):
    kind = kind or rng.choice(["white", "pink", "brown", "hum"])
    w = rng.standard_normal(n).astype(np.float32)
    if kind == "hum":
        t = np.arange(n) / SR; f0 = rng.choice([50, 60])
        return (0.3 * w + sum(np.sin(2 * np.pi * f0 * k * t + rng.uniform(0, 6)) / k for k in range(1, 6))).astype(np.float32)
    if kind == "white": return w
    W = np.fft.rfft(w); f = np.fft.rfftfreq(n, 1 / SR); f[0] = f[1]
    W /= np.sqrt(f) if kind == "pink" else f
    return np.fft.irfft(W, n).astype(np.float32)

def mic_augment(stems, rng, snr=None):
    """stems [S,N] torch (one channel) -> (mix [N], stems_aug [S,N])"""
    h = make_fir(rng)
    s = fftconv(stems, h)
    mix = s.sum(0)
    p = mix.pow(2).mean().item() + 1e-9
    snr = rng.uniform(12, 35) if snr is None else snr
    nz = torch.from_numpy(colored_noise(rng, mix.shape[-1]))
    nz = nz * np.sqrt(p / (nz.pow(2).mean().item() + 1e-12) / 10 ** (snr / 10))
    return mix + nz, s
