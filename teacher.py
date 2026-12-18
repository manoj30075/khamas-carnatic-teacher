"""Khamas four-source HTDemucs teacher. Local files only, no pretrained download."""
import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import shutil
import tarfile
import tempfile

from demucs.apply import BagOfModels, apply_model
from demucs.htdemucs import HTDemucs
from safetensors import safe_open
from safetensors.torch import load_file, save_file
import soundfile as sf
import torch

RATE = 44100
HEADS = ["drums", "bass", "other", "vocals"]
MAPPING = dict(drums="mridangam+ghatam", bass="tanpura", other="violin", vocals="vocals")
FILES = ["percussion", "tanpura", "violin", "vocals"]
WEIGHTS = "khamas-teacher-fp32.safetensors"
BASE = "htdemucs (demucs 4.1.0), warm start v1"
META = {"architecture": "htdemucs-955717e8", "precision": "float32",
        "sample_rate": str(RATE), "heads": ",".join(HEADS), "format": "pt"}


def architecture():
    # Non-default constructor settings from 955717e8, including the training segment.
    return HTDemucs(sources=HEADS, segment=Fraction(39, 5), multi_freqs=[],
                    dconv_mode=3, bottom_channels=512, t_dropout=0.02,
                    t_sparse_attn_window=400).eval()


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def validate_state(state, expected):
    if not isinstance(state, dict) or state.keys() != expected.keys():
        raise ValueError("Parameter names do not match the four-source HTDemucs teacher")
    for name, tensor in state.items():
        if not isinstance(tensor, torch.Tensor) or tensor.shape != expected[name].shape:
            raise ValueError(f"Wrong tensor shape for {name}")
        # load_state_dict silently promotes half precision. Reject it before loading.
        if tensor.dtype != torch.float32 or tensor.layout != torch.strided:
            raise ValueError(f"Expected dense FP32 at {name}")
        if not torch.isfinite(tensor).all():
            raise ValueError(f"Non-finite parameter at {name}")


def read_checkpoint(path):
    with path.open("rb") as handle:
        if handle.read(42).startswith(b"version https://git-lfs.github.com/"):
            raise ValueError("This is a Git LFS pointer. Supply the original v2 teacher checkpoint.")
    pkg = torch.load(path, weights_only=True, map_location="cpu")
    if not isinstance(pkg, dict) or pkg.get("sources") != HEADS or pkg.get("mapping") != MAPPING:
        raise ValueError("Missing or incorrect teacher source order or mapping")
    if pkg.get("base") == BASE:
        score = pkg.get("best_val_mean_sdr")
    elif "base" not in pkg and isinstance(pkg.get("args"), dict) and "p_mic" in pkg["args"]:
        # Native train_teacher.py checkpoints contain optimizer and private path data.
        score = pkg.get("best")
    else:
        raise ValueError("Expected v2 teacher export or train_teacher.py checkpoint")
    if type(pkg.get("epoch")) is not int or pkg["epoch"] <= 0:
        raise ValueError("Expected a trained checkpoint after epoch zero")
    if type(score) not in (int, float) or not math.isfinite(score):
        raise ValueError("Missing finite validation score")
    return pkg["model"], pkg["epoch"], score


def load_bundle(folder):
    info = json.loads((folder / "manifest.json").read_text())
    path = folder / WEIGHTS
    if (info.get("schema") != 1 or info.get("file") != WEIGHTS or info.get("heads") != HEADS
            or info.get("mapping") != MAPPING or info.get("precision") != "float32"
            or info.get("sample_rate") != RATE or info.get("architecture") != META["architecture"]):
        raise ValueError("Invalid teacher manifest")
    if digest(path) != info.get("sha256"):
        raise ValueError("Weight checksum mismatch")
    with safe_open(path, framework="pt", device="cpu") as handle:
        if handle.metadata() != META:
            raise ValueError("Incorrect tensor file metadata")
    state = load_file(path, device="cpu")
    model = architecture()
    validate_state(state, model.state_dict())
    model.load_state_dict(state, strict=True)
    return BagOfModels([model]).eval()


@torch.inference_mode()
def separate(model, mix, device="cpu", shifts=0):
    if mix.ndim != 2 or mix.shape[0] != 2 or mix.shape[1] < 2 or not torch.isfinite(mix).all():
        raise ValueError("Expected finite stereo audio with at least two frames")
    ref = mix.mean(0)
    mean, std = ref.mean(), ref.std() + 1e-8
    if not mix.any():
        return mix.new_zeros((4, 2, mix.shape[1]))
    result = apply_model(model, ((mix - mean) / std)[None], device=device, split=True,
                         shifts=shifts, overlap=0.25, progress=False)[0].cpu() * std + mean
    if result.shape != (4, 2, mix.shape[1]) or not torch.isfinite(result).all():
        raise ValueError("Invalid separator output")
    return result


def smoke(model):
    t = torch.arange(RATE, dtype=torch.float32) / RATE
    tone = 0.1 * torch.sin(2 * math.pi * (220 * t + 15 * t.square()))
    y = separate(model, torch.stack([tone, tone.roll(19)]))
    if not y.abs().amax(dim=(1, 2)).gt(0).all():
        raise ValueError("Empty output in synthetic smoke test")


def export(path, dest):
    if dest.exists():
        raise FileExistsError(dest)
    if path.suffix != ".tar":
        return export_file(path, dest)
    # Read one regular file without extracting paths or links from the training tar.
    target = "results/finetuned_htdemucs_sanidha_v2.th"
    with tarfile.open(path, "r:") as archive, tempfile.TemporaryDirectory() as scratch:
        matches = [m for m in archive if m.name.removeprefix("./") == target]
        if len(matches) != 1 or not matches[0].isfile() or not 0 < matches[0].size <= 256 * 1024**2:
            raise ValueError("Expected one regular v2 teacher result in the archive")
        checkpoint = Path(scratch) / "teacher.th"
        with archive.extractfile(matches[0]) as src, checkpoint.open("xb") as out:
            shutil.copyfileobj(src, out)
        return export_file(checkpoint, dest)


def export_file(path, dest):
    state, epoch, score = read_checkpoint(path)
    validate_state(state, architecture().state_dict())
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as scratch:
        tmp = Path(scratch)
        weights = tmp / WEIGHTS
        save_file({k: v.detach().contiguous() for k, v in state.items()}, weights, metadata=META)
        info = dict(schema=1, file=WEIGHTS, sha256=digest(weights), checkpoint_sha256=digest(path),
                    heads=HEADS, mapping=MAPPING, precision="float32", sample_rate=RATE,
                    epoch=epoch, best_val_mean_sdr=score, parameter_count=sum(t.numel() for t in state.values()),
                    redistribution="unresolved", architecture=META["architecture"])
        (tmp / "manifest.json").write_text(json.dumps(info, indent=2, sort_keys=True) + "\n")
        model = load_bundle(tmp)
        for key, saved in model.models[0].state_dict().items():
            if not torch.equal(state[key], saved):
                raise ValueError(f"Tensor changed during export: {key}")
        smoke(model)
        tmp.rename(dest)
    return info


def separate_file(model, path, dest, device="cpu", shifts=0):
    data, rate = sf.read(path, dtype="float32", always_2d=True)
    if rate != RATE or data.shape[1] not in (1, 2):
        raise ValueError("Supply a 44100 Hz mono or stereo WAV or FLAC")
    mix = torch.from_numpy(data.T.copy()).expand(2, -1)
    y = separate(model, mix, device, shifts)
    dest.mkdir(parents=True, exist_ok=False)
    for stem, audio in zip(FILES, y, strict=True):
        sf.write(dest / f"{stem}.wav", audio.T.numpy(), RATE, subtype="FLOAT")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    convert = actions.add_parser("export", help="Prepare a private FP32 bundle from a trusted v2 checkpoint")
    convert.add_argument("checkpoint", type=Path)
    convert.add_argument("bundle", type=Path)
    verify = actions.add_parser("verify", help="Check tensor integrity and run a one-second signal")
    verify.add_argument("bundle", type=Path)
    run = actions.add_parser("separate", help="Write four stereo float WAV files")
    run.add_argument("bundle", type=Path)
    run.add_argument("input", type=Path)
    run.add_argument("output", type=Path)
    run.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    run.add_argument("--shifts", choices=[0, 1], type=int, default=0)
    args = parser.parse_args()
    if args.action == "export":
        print(json.dumps(export(args.checkpoint, args.bundle), indent=2))
    elif args.action == "verify":
        smoke(load_bundle(args.bundle))
        print("Verified FP32 tensor structure, SHA-256 and four stereo outputs.")
    else:
        separate_file(load_bundle(args.bundle), args.input, args.output, args.device, args.shifts)


if __name__ == "__main__":
    main()
