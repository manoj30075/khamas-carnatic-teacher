"""Shared helpers: data loading, model loading, separation (same path as `demucs` CLI), SDR."""
import glob, os, numpy as np, soundfile as sf, torch
from fractions import Fraction

SR = 44100
SOURCES = ["drums", "bass", "other", "vocals"]  # htdemucs head order

def read(path):
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    assert sr == SR, (path, sr)
    return torch.from_numpy(x.T.copy())  # [2, T]

def load_song(d):
    """-> mixture [2,T], stems [4,2,T] in htdemucs source order."""
    mix = read(os.path.join(d, "mixture.flac"))
    stems = torch.stack([read(os.path.join(d, s + ".flac")) for s in SOURCES])
    n = min(mix.shape[-1], stems.shape[-1])
    return mix[..., :n], stems[..., :n]

def song_dirs(root, split):
    return sorted(d for d in glob.glob(os.path.join(root, split, "*")) if os.path.isdir(d))

from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training_base import pretrained_bag

@torch.no_grad()
def separate(model, mix, device, shifts=1, overlap=0.25):
    """Exactly what demucs.api.Separator does for the CLI: normalise by mixture mean/std,
    apply_model(split=True, overlap=0.25, shifts=1), de-normalise. mix: [2,T] cpu float."""
    from demucs.apply import apply_model
    ref = mix.mean(0); mean = ref.mean(); std = ref.std() + 1e-8
    out = apply_model(model, ((mix - mean) / std)[None], shifts=shifts, split=True,
                      overlap=overlap, device=device, progress=False)
    out = out * std + mean
    return {s: out[0, i].cpu() for i, s in enumerate(model.sources)}

def sdr(e, r):  # identical to baseline score.py
    e = e.reshape(-1).astype(np.float64); r = r.reshape(-1).astype(np.float64)
    return 10 * np.log10((r @ r + 1e-12) / (((r - e) @ (r - e)) + 1e-12))

def sisdr(e, r):  # identical to baseline score.py
    e = e.reshape(-1).astype(np.float64); r = r.reshape(-1).astype(np.float64)
    a = (e @ r) / (r @ r + 1e-12); t = a * r; n = e - t
    return 10 * np.log10((t @ t + 1e-12) / (n @ n + 1e-12))

def both(e, r, CH=30 * SR):  # identical to baseline score.py (arrays are [T,2] there)
    n = min(len(e), len(r)); e, r = e[:n], r[:n]
    fs = (sdr(e, r), sisdr(e, r))
    ch = np.array([(sdr(e[i:i + CH], r[i:i + CH]), sisdr(e[i:i + CH], r[i:i + CH]))
                   for i in range(0, n - CH // 2, CH)]) if n > CH // 2 else np.array([fs])
    return dict(sdr_full=float(fs[0]), sisdr_full=float(fs[1]),
                sdr_med=float(np.median(ch[:, 0])), sisdr_med=float(np.median(ch[:, 1])))
