"""v2 augmentation helpers on top of tiny-v1 aug.py (copied here as aug.py).
Room IR + phone-mic EQ are linear and applied to every stem (targets = reverberant stems, sum-consistent);
noise goes into the mixture only (the model must learn to drop it)."""
import numpy as np, torch
from aug import make_fir, fftconv, colored_noise

def room_mic(stems, rng, snr=None):
    """stems [S,C,N] or [S,N] torch cpu -> (mix, stems_aug); one IR for all channels/stems."""
    h = make_fir(rng)
    s = fftconv(stems.float(), h)
    mix = s.sum(0)
    p = mix.pow(2).mean().item() + 1e-9
    snr = rng.uniform(12, 35) if snr is None else snr
    nz = torch.from_numpy(colored_noise(rng, mix.shape[-1]))
    nz = nz * float(np.sqrt(p / (nz.pow(2).mean().item() + 1e-12) / 10 ** (snr / 10)))
    return mix + nz, s
