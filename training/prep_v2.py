#!/usr/bin/env python3
"""v2: build a MUSDB-style 4-stem dataset from local Sanidha concerts for the v2 study.
Heads (htdemucs order): drums = mridangam/ghatam/kanjira/morsing/any percussion, bass = tanpura,
other = violin(s), vocals = vocal(s). Unknown stems are DROPPED (mixture = sum of mapped stems, so targets
stay sum-consistent) and listed in manifest.json. Review the manifest before training.

Split (default): test = Concert01/01 (comparable with v1) + every song of --holdout-concert (new artists ->
honest generalisation number); valid = first remaining song of each other concert; train = the rest.
Use --holdout-concert none to train on everything except C01/01 and the valid songs.
Output: <out>/{train,valid,test}/<ConcertNN>__<song>/{mixture,drums,bass,other,vocals}.flac (24-bit) + manifest.json
"""
import argparse, glob, json, os, re
import numpy as np, soundfile as sf
SR = 44100
PATTERNS = [("vocals", r"vocal|voice|singer"), ("other", r"violin"), ("bass", r"tanpura|tambura|sruti|shruti|drone"),
            ("drums", r"mridang|ghatam|kanjira|khanjira|morsing|thavil|percussion|tabla")]

def group_of(stem):
    s = stem.lower()
    for g, p in PATTERNS:
        if re.search(p, s): return g
    return None

def load(path):
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    if x.shape[1] == 1: x = np.repeat(x, 2, axis=1)
    x = x[:, :2]
    if sr != SR:
        import torch, julius
        x = julius.resample_frac(torch.from_numpy(x.T.copy()), sr, SR).numpy().T
    return x

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/sanidha")
    ap.add_argument("--out", default="dataset")
    ap.add_argument("--holdout-concert", default="auto", help="ConcertNN | auto (shortest of 02-05) | none")
    ap.add_argument("--max-seconds", type=float, default=None, help="crop songs (smoke test)")
    ap.add_argument("--concerts", default=None, help="comma list e.g. Concert01,Concert02")
    ap.add_argument("--songs-per-concert", type=int, default=None, help="smoke test")
    ap.add_argument("--only-songs", default=None, help="comma list of ConcertNN__<song> names; merge into existing manifest")
    a = ap.parse_args()
    only = set(a.only_songs.split(",")) if a.only_songs else None
    concerts = sorted(d for d in glob.glob(os.path.join(a.src, "Concert*")) if os.path.isdir(d))
    if a.concerts: concerts = [c for c in concerts if os.path.basename(c) in a.concerts.split(",")]
    songs = {os.path.basename(c): sorted(glob.glob(os.path.join(c, "[0-9][0-9]-*")))[:a.songs_per_concert] for c in concerts}
    hold = a.holdout_concert
    if hold == "auto":
        cand = {c: sum(sf.info(f).duration for s in v for f in glob.glob(s + "/Audio-Multitracks-Clean/vocal*.wav"))
                for c, v in songs.items() if c != "Concert01"}
        hold = min(cand, key=cand.get) if cand else "none"
    mpath = os.path.join(a.out, "manifest.json")
    if only and os.path.exists(mpath):
        manifest = json.load(open(mpath)); manifest.setdefault("dropped_stems", {})
        manifest["holdout_concert"] = hold
    else:
        manifest = {"holdout_concert": hold, "songs": {}, "dropped_stems": {}}
    for c, lst in songs.items():
        valid_done = False
        for d in lst:
            name = f"{c}__{os.path.basename(d)}"
            if c == "Concert01" and os.path.basename(d).startswith("01"): split = "test"
            elif c == hold: split = "test"
            elif not valid_done: split, valid_done = "valid", True
            else: split = "train"
            if only and name not in only: continue
            files = sorted(glob.glob(os.path.join(d, "Audio-Multitracks-Clean", "*.wav")))
            if not files: print("skip (no clean multitracks)", d); continue
            lengths = []
            for f in files:
                info = sf.info(f)
                lengths.append(info.frames if info.samplerate == SR else len(load(f)))
            n = min(lengths)
            if a.max_seconds: n = min(n, int(a.max_seconds * SR))
            groups = {g: np.zeros((n, 2), np.float32) for g in ["drums", "bass", "other", "vocals"]}
            used, dropped = {g: [] for g in groups}, []
            for f in files:
                k = os.path.basename(f)[:-4]
                g = group_of(k)
                if g is None: dropped.append(k); continue
                x = load(f); groups[g] += x[:n]; used[g].append(k); del x
            if dropped: manifest["dropped_stems"][name] = dropped; print("DROPPED unknown stems", name, dropped)
            mix = sum(groups.values()); peak = float(np.abs(mix).max()); gain = 0.9 / peak if peak > 0.9 else 1.0
            od = os.path.join(a.out, split, name); os.makedirs(od, exist_ok=True)
            sf.write(os.path.join(od, "mixture.flac"), mix * gain, SR, subtype="PCM_24")
            for g, x in groups.items(): sf.write(os.path.join(od, g + ".flac"), x * gain, SR, subtype="PCM_24")
            manifest["songs"][name] = dict(split=split, seconds=round(n / SR, 1), gain=round(gain, 4), used=used)
            print(split, name, f"{n/SR:.0f}s", {g: len(v) for g, v in used.items()}, flush=True)
    json.dump(manifest, open(mpath, "w"), indent=1)
    tot = {}
    for v in manifest["songs"].values(): tot[v["split"]] = tot.get(v["split"], 0) + v["seconds"] / 60
    print("minutes per split", {k: round(x, 1) for k, x in tot.items()}, "holdout", hold)

if __name__ == "__main__":
    main()
