# Khamas · Carnatic music separation

Khamas adapts the full-size HTDemucs model to separate Carnatic concert recordings into **vocals, violin, percussion and tanpura**. This repository includes the training code, evaluation scripts, FP32 export and local inference for the v2 teacher.

**Source-only release.** The tests run without trained weights or recordings. To separate a concert, supply a compatible trained checkpoint or follow the training instructions below. The MIT license covers the software and documentation.

[Model card and benchmarks](MODEL_CARD.md) · [Attribution and rights](NOTICE.md) · [Software license](LICENSE)

## Install and test

Use Python 3.12 and matching builds of PyTorch and torchaudio. For Linux with a CPU, run these commands.

```sh
git clone https://github.com/manoj30075/khamas-carnatic-teacher.git
cd khamas-carnatic-teacher
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
OMP_NUM_THREADS=3 python -m unittest discover -s tests -v
```

The offline tests use random parameters at the full architecture size and synthetic sound. They require roughly 400 MB of temporary disk space. They check file handling, precision, output order and numerical consistency. They do not measure musical quality.

## Use a local teacher

If you already have a verified bundle, start with the second command. Otherwise, export a trusted v2 training result. Each destination directory must be new.

```sh
python teacher.py export /path/to/finetuned_htdemucs_sanidha_v2.th private/teacher
python teacher.py verify private/teacher
python teacher.py separate private/teacher concert.wav outputs/first-song
```

Supply a 44.1 kHz mono or stereo WAV or FLAC. Mono channels are duplicated. Output consists of four stereo float WAV files. For CUDA install matching CUDA builds of PyTorch and torchaudio and add `--device cuda`. Long recordings require enough RAM for the input and all four outputs.

You can also pass the original uncompressed `results_v2.tar` directly to `export`. It reads just the v2 teacher checkpoint, ignoring other training artifacts.

The exporter accepts the original v2 result or a trained `training/train_v2.py` checkpoint such as `ckpt/best.th`. It validates the mapping, names, shapes, precision and finiteness of tensors before loading them. It writes SafeTensors and a JSON manifest with SHA-256 hashes, reloads and compares every tensor and runs a test signal. It omits optimizer state and training paths. Verify provenance separately. A local checksum detects file damage but cannot establish which data trained a model. Use only trusted checkpoints. There is no fallback download.

## Reproduce the training procedure

Run the following commands from the repository root with your virtual environment active. The [training directory](training/) contains the preparation and training scripts for both stages.

Obtain the [Sanidha multitracks](https://ccml.gtcmt.gatech.edu/data/Sanidha/) separately and place them under `data/ConcertNN/NN-song/Audio-Multitracks-Clean/`. Supply an authorized local copy of the [upstream base](https://github.com/adefossez/demucs/blob/main/demucs/remote/files.txt). The loader checks the local file against its pinned SHA-256 digest. Use fresh data directories and check the split manifests for missing or dropped instruments before starting either run.

```sh
export HTDEMUCS_BASE=/path/to/955717e8-8726e21a.th
python training/prep_v1.py --src data/Concert01 --out private/data1
python training/prep_v2.py --src data --concerts Concert01,Concert02,Concert03,Concert04 --holdout-concert Concert03 --out private/data2
python training/train_v1.py --data private/data1 --out private/run1
python training/train_v2.py --data private/data2 --init private/run1/best.th --out private/run2
python teacher.py export private/run2/best.th private/retrained
python evaluate.py private/retrained private/data2 --device cuda > private/scores.json
```

Training loads the data into RAM and is intended for a large GPU. The historical runs used an A100. Exact scores depend on hardware, training time and randomness. Evaluation expects seven test songs for the reported comparison, six of them from Concert 03. It reports per-song SDR and the Concert 03 mean by stem. No recordings are uploaded.

The MIT license covers software and documentation. See [NOTICE.md](NOTICE.md) for separate model and dataset considerations.
