#!/usr/bin/env python3
"""Lean fine-tune of pretrained htdemucs on the Sanidha MUSDB-style dataset.
Heads are re-purposed: vocals=vocals, drums=mridangam+ghatam, bass=tanpura, other=violin.

Budget: stops at whichever comes first
  --max-hours (wall clock of the training loop, default 2.5 h)
  --epochs    (default 40 epochs x 300 steps)
  early stop: --patience epochs (default 6) with no gain in validation mean SDR (>0.05 dB);
              LR is halved after --lr-patience (default 3) flat epochs.
Checkpoints (state_dict + optimizer) every epoch: last.th, best.th; history.json; resumable (--resume).
fp32 + TF32 (bf16 autocast is NOT used: htdemucs's complex spectrogram path does not support it).
"""
import argparse, json, math, os, random, sys, time
from fractions import Fraction
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import SR, SOURCES, load_song, song_dirs, pretrained_bag, separate, sdr

def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)

class Sampler:
    """Random segments with demucs-style augmentation: per-source remix across songs,
    random gain (0.25-1.25), sign flip, L/R swap. Songs normalised by their mixture mean/std
    (same as demucs training with normalize=true and the CLI at inference)."""
    def __init__(self, dirs, seg, remix_p=0.5):
        self.songs = []
        for d in dirs:
            mix, stems = load_song(d)
            ref = mix.mean(0); m, s = ref.mean(), ref.std() + 1e-8
            stems = (stems - m / len(SOURCES)) / s  # so that sum(stems) == normalised mixture
            self.songs.append(stems.contiguous())
            log(f"loaded {os.path.basename(d)} {stems.shape[-1]/SR:.1f}s")
        self.seg = seg; self.remix_p = remix_p
        lens = np.array([max(1, x.shape[-1] - seg) for x in self.songs], dtype=np.float64)
        self.w = lens / lens.sum()

    def _crop(self, si, src=None):
        x = self.songs[si]; off = random.randint(0, max(0, x.shape[-1] - self.seg))
        c = x[:, :, off:off + self.seg] if src is None else x[src, :, off:off + self.seg]
        if c.shape[-1] < self.seg:
            c = torch.nn.functional.pad(c, (0, self.seg - c.shape[-1]))
        return c

    def batch(self, bs):
        out = []
        for _ in range(bs):
            if random.random() < self.remix_p:
                st = torch.stack([self._crop(np.random.choice(len(self.songs), p=self.w), k)
                                  for k in range(len(SOURCES))])
            else:
                st = self._crop(np.random.choice(len(self.songs), p=self.w)).clone()
            g = torch.empty(len(SOURCES), 1, 1).uniform_(0.25, 1.25)
            g *= torch.where(torch.rand(len(SOURCES), 1, 1) < 0.5, -1.0, 1.0)
            st = st * g
            swap = torch.rand(len(SOURCES)) < 0.5
            st[swap] = st[swap].flip(1)
            out.append(st)
        stems = torch.stack(out)            # [B,4,2,T]
        return stems.sum(1), stems          # mix [B,2,T]

@torch.no_grad()
def validate(model_bag, dirs, device, max_seconds=None):
    """Full-song separation through the exact CLI path; demucs-style SDR per source (full track)."""
    res = {s: [] for s in SOURCES}
    for d in dirs:
        mix, stems = load_song(d)
        if max_seconds:
            n = int(max_seconds * SR); mix, stems = mix[:, :n], stems[..., :n]
        est = separate(model_bag, mix, device, shifts=0)
        for i, s in enumerate(SOURCES):
            if stems[i].abs().max() > 1e-4:  # skip silent references
                res[s].append(sdr(est[s].numpy(), stems[i].numpy()))
    per = {s: float(np.mean(v)) if v else float("nan") for s, v in res.items()}
    per["mean"] = float(np.nanmean([per[s] for s in SOURCES]))
    return per

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-hours", type=float, default=2.5)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--steps-per-epoch", type=int, default=300)
    ap.add_argument("--batch", type=int, default=0, help="0 = auto (8 if >=70 GB VRAM, 4 if >=40 GB, else 2)")
    ap.add_argument("--effective-batch", type=int, default=8, help="grad accumulation target")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--clip", type=float, default=5.0)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--lr-patience", type=int, default=3)
    ap.add_argument("--segment", type=float, default=None, help="seconds; default = model segment 7.8 s")
    ap.add_argument("--val-max-seconds", type=float, default=None)
    ap.add_argument("--remix-p", type=float, default=0.5)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    # Cloud GPUs often advertise 100-250 CPUs; the default intra-op pool
    # then spends most of each step on thread overhead and the GPU sits idle.
    nthreads = int(os.environ.get("OMP_NUM_THREADS", "8"))
    torch.set_num_threads(nthreads)
    try:
        torch.set_num_interop_threads(min(4, nthreads))
    except RuntimeError:
        pass
    dev = torch.device(a.device)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        vram = torch.cuda.get_device_properties(0).total_memory / 2**30
        log(f"GPU {torch.cuda.get_device_name(0)} {vram:.0f} GB")
        if not a.batch:
            a.batch = 8 if vram >= 70 else (4 if vram >= 40 else 2)  # ~7 GB activations per 7.8 s item
    a.batch = a.batch or 2
    log(f"device={dev} batch={a.batch} effective={a.effective_batch} threads={torch.get_num_threads()}")
    bag = pretrained_bag("htdemucs")
    model = bag.models[0].to(dev)
    assert list(model.sources) == SOURCES, model.sources
    TRAIN_SEG = Fraction(39, 5)
    seg = int((a.segment or float(TRAIN_SEG)) * SR)
    train = Sampler(song_dirs(a.data, "train"), seg, a.remix_p)
    vdirs = song_dirs(a.data, "valid")
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    hist, ep0, best, bad, flat = [], 0, -1e9, 0, 0
    if a.resume and os.path.exists(a.resume):
        pkg = torch.load(a.resume, map_location="cpu", weights_only=True)
        model.load_state_dict(pkg["model"]); opt.load_state_dict(pkg["opt"])
        hist, ep0, best, bad, flat = pkg["hist"], pkg["epoch"], pkg["best"], pkg["bad"], pkg["flat"]
        log(f"resumed at epoch {ep0}, best {best:.2f}")
    def run_val():
        model.eval(); model.segment = TRAIN_SEG
        from demucs.apply import BagOfModels
        v = validate(BagOfModels([model]), vdirs, dev, a.val_max_seconds)
        model.train(); return v
    def save(path, ep):
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), hist=hist, epoch=ep,
                        best=best, bad=bad, flat=flat, args=vars(a), sources=SOURCES,
                        mapping=dict(vocals="vocals", drums="mridangam+ghatam", bass="tanpura", other="violin")),
                   path + ".tmp")
        os.replace(path + ".tmp", path)
    if not hist:
        v = run_val(); hist.append(dict(epoch=0, val=v, train_loss=None, minutes=0)); best = v["mean"]
        log("epoch 0 (pretrained) val SDR", json.dumps({k: round(x, 2) for k, x in v.items()}))
        save(os.path.join(a.out, "best.th"), 0)
    t0 = time.time(); step = ep0 * a.steps_per_epoch; stop = None
    model.train()
    for ep in range(ep0 + 1, a.epochs + 1):
        losses = []; te = time.time()
        for it in range(a.steps_per_epoch):
            lr = a.lr * min(1.0, (step + 1) / a.warmup) * (0.5 ** sum(h.get("halved", 0) for h in hist))
            for g in opt.param_groups: g["lr"] = lr
            accum = max(1, a.effective_batch // a.batch); opt.zero_grad(set_to_none=True); tot = 0.0
            for _ in range(accum):
                mix, stems = train.batch(a.batch)
                mix, stems = mix.to(dev, non_blocking=True), stems.to(dev, non_blocking=True)
                try:
                    est = model(mix)
                    loss = torch.nn.functional.l1_loss(est, stems) / accum
                    loss.backward()
                except torch.cuda.OutOfMemoryError:
                    if a.batch <= 1: raise
                    a.batch //= 2; torch.cuda.empty_cache(); log(f"OOM -> batch {a.batch}")
                    opt.zero_grad(set_to_none=True); tot = None; break
                tot += loss.item()
            if tot is None: continue
            if a.clip: torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
            opt.step(); step += 1; losses.append(tot)
            if it % 50 == 0:
                log(f"ep {ep} it {it} loss {tot:.4f} lr {lr:.2e} {(time.time()-te)/(it+1):.2f}s/step")
            if (time.time() - t0) / 3600 > a.max_hours:
                stop = "time budget"; break
        v = run_val(); mins = (time.time() - t0) / 60
        rec = dict(epoch=ep, val=v, train_loss=float(np.mean(losses)) if losses else None,
                   minutes=round(mins, 1), batch=a.batch, step=step)
        if v["mean"] > best + 0.05:
            best, bad, flat = v["mean"], 0, 0; save(os.path.join(a.out, "best.th"), ep); rec["best"] = True
        else:
            bad += 1; flat += 1
            if flat >= a.lr_patience: rec["halved"] = 1; flat = 0
        hist.append(rec); save(os.path.join(a.out, "last.th"), ep)
        json.dump(hist, open(os.path.join(a.out, "history.json"), "w"), indent=1)
        log(f"epoch {ep} loss {rec['train_loss']} val", json.dumps({k: round(x, 2) for k, x in v.items()}),
            f"best {best:.2f} bad {bad} {mins:.1f} min")
        if stop: break
        if bad >= a.patience: stop = "early stop"; break
    stop = stop or "epoch budget"
    json.dump(hist, open(os.path.join(a.out, "history.json"), "w"), indent=1)
    log(f"done ({stop}); best val mean SDR {best:.2f} dB; {step} steps; {(time.time()-t0)/3600:.2f} h")
    open(os.path.join(a.out, "STOP_REASON"), "w").write(stop + "\n")

if __name__ == "__main__":
    main()
