#!/usr/bin/env python3
"""Build a MUSDB-style 4-stem dataset from Sanidha Concert01 for fine-tuning htdemucs.
This study kept the prepared recordings private. See NOTICE.md for data access and credits.

Stem mapping onto htdemucs heads:
  vocals = vocals
  drums  = mridangam-left + mridangam-right + ghatam-close + ghatam-far   (song 07 has no ghatam)
  bass   = tanpura
  other  = violin-1 + violin-2
Mixture = sum of all stems (same as baseline prep.py). If the mixture peak > 0.9 the same gain
(0.9/peak) is applied to mixture and every stem, again exactly as baseline prep.py.

Split: test = 01 (Vanajakshi Varnam, matches the baseline), valid = 02 (Naada Sudha),
train = 03..07. Files are 24-bit FLAC (lossless for the 16-bit sources and their sums).
The test song also gets mridangam.flac and ghatam.flac so the baseline score groups can be rebuilt.
"""
import argparse, glob, json, os, subprocess, sys
import numpy as np, soundfile as sf

SR = 44100
MAP = {"vocals": ["vocals"],
       "drums": ["mridangam-left", "mridangam-right", "ghatam-close", "ghatam-far"],
       "bass": ["tanpura"],
       "other": ["violin-1", "violin-2"]}
SPLIT = {"01": "test", "02": "valid"}  # everything else -> train

def load(path):
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    if x.shape[1] == 1:
        x = np.repeat(x, 2, axis=1)
    x = x[:, :2]
    if sr != SR:  # not needed for Concert01 (all 44.1 kHz stereo) but kept for later concerts
        import torch, julius
        x = julius.resample_frac(torch.from_numpy(x.T.copy()), sr, SR).numpy().T
    return x

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/Concert01")
    ap.add_argument("--out", default="private/v1")
    ap.add_argument("--max-seconds", type=float, default=None, help="crop each song (smoke test)")
    ap.add_argument("--songs", default=None, help="comma list of song number prefixes, e.g. 01,02,03")
    a = ap.parse_args()
    manifest = {}
    for d in sorted(glob.glob(os.path.join(a.src, "[0-9][0-9]-*"))):
        name = os.path.basename(d); num = name[:2]
        if a.songs and num not in a.songs.split(","):
            continue
        split = SPLIT.get(num, "train")
        md = os.path.join(d, "Audio-Multitracks-Clean")
        avail = {os.path.basename(f)[:-4]: f for f in glob.glob(md + "/*.wav")}
        raw = {k: load(v) for k, v in avail.items()}
        n = min(len(v) for v in raw.values())
        if a.max_seconds:
            n = min(n, int(a.max_seconds * SR))
        raw = {k: v[:n] for k, v in raw.items()}
        stems, used = {}, {}
        for s, parts in MAP.items():
            have = [p for p in parts if p in raw]
            used[s] = have
            stems[s] = sum(raw[p] for p in have) if have else np.zeros((n, 2), np.float32)
        unused = sorted(set(raw) - {p for v in used.values() for p in v})
        if unused:
            print(f"WARNING {name}: unmapped tracks {unused}", file=sys.stderr)
        mix = sum(stems.values())
        peak = float(np.abs(mix).max()); gain = 0.9 / peak if peak > 0.9 else 1.0
        od = os.path.join(a.out, split, name); os.makedirs(od, exist_ok=True)
        sf.write(os.path.join(od, "mixture.flac"), mix * gain, SR, subtype="PCM_24")
        for s, x in stems.items():
            sf.write(os.path.join(od, s + ".flac"), x * gain, SR, subtype="PCM_24")
        if split == "test":
            for g, parts in [("mridangam", ["mridangam-left", "mridangam-right"]),
                             ("ghatam", ["ghatam-close", "ghatam-far"])]:
                sf.write(os.path.join(od, g + ".flac"), sum((raw[p] for p in parts if p in raw), np.zeros((n, 2), np.float32)) * gain, SR, subtype="PCM_24")
        manifest[name] = dict(split=split, seconds=round(n / SR, 2), peak=peak, gain=gain, tracks=used)
        print(f"{split:5s} {name:28s} {n/SR:7.1f}s peak={peak:.3f} gain={gain:.3f} drums={used['drums']}")
    json.dump(manifest, open(os.path.join(a.out, "manifest.json"), "w"), indent=1)
    for sp in ["train", "valid", "test"]:
        print(sp, round(sum(v["seconds"] for v in manifest.values() if v["split"] == sp) / 60, 1), "min")

if __name__ == "__main__":
    main()
