"""Evaluate private, prepared Sanidha test data, leaving audio on the machine."""
import argparse
import json
from pathlib import Path
import random
import sys

import numpy as np
import torch

from teacher import FILES, load_bundle, separate

root = Path(__file__).resolve().parent
recipe = root / "training"
sys.path.insert(0, str(recipe if recipe.is_dir() else root.parent / "finetune-v2"))
from aug_v2 import room_mic
from common import load_song, sdr


def evaluate(bundle, data, device):
    model = load_bundle(bundle)
    torch.backends.cudnn.enabled = False
    random.seed(42)
    torch.manual_seed(42)
    results = {}
    for directory in sorted((data / "test").glob("*/mixture.flac")):
        name = directory.parent.name
        mix, stems = load_song(str(directory.parent))
        simulated, refs = room_mic(stems.mean(1), np.random.default_rng(1234), snr=20.0)
        clean = separate(model, mix, device, shifts=1)
        mic = separate(model, simulated.repeat(2, 1), device, shifts=1).mean(1)
        row = {}
        for i, key in enumerate(FILES):
            if stems[i].abs().max() > 1e-4:
                row[key] = {"clean": float(sdr(clean[i].numpy(), stems[i].numpy())),
                            "mic": float(sdr(mic[i].numpy(), refs[i].numpy()))}
        results[name] = row
    if not results:
        raise ValueError("Expected prepared test/<song>/mixture.flac and four reference stems")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    results = evaluate(args.bundle, args.data, args.device)
    held_out = [r for song, r in results.items() if song.startswith("Concert03__")]
    means = {}
    for key in FILES:
        rows = [r[key] for r in held_out if key in r]
        if rows:
            means[key] = dict(songs=len(rows), **{k: float(np.mean([r[k] for r in rows]))
                                                 for k in ("clean", "mic")})
    print(json.dumps({"songs": results, "concert03_mean_sdr_db": means}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
