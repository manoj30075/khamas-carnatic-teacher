#!/usr/bin/env python3
"""v2 teacher: htdemucs (4 heads: drums=mridangam+ghatam, bass=tanpura, other=violin, vocals) fine-tuned on all
downloaded Sanidha concerts. Warm-starts from the v1 Concert01 fine-tune (--init) so GPU time goes to new data.
Augmentation: cross-song/cross-concert random stem remix (p=--remix-p), gain 0.25-1.25, sign flip, L/R swap,
plus room-IR + phone-mic EQ + noise (p=--p-mic). Validation = mean SDR over valid songs (one per concert).
Stops at the first of --max-hours / --epochs x --steps-per-epoch / early stop. Resumable (ckpt/last.th).
The original research weights remain private. See NOTICE.md."""
import argparse, json, os, random, sys, time
from fractions import Fraction
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import SR, SOURCES, load_song, song_dirs, pretrained_bag, separate, sdr
from aug_v2 import room_mic

def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)

class Sampler:
    def __init__(self, dirs, seg, remix_p, p_mic, seed=0):
        self.songs = []
        for d in dirs:
            mix, stems = load_song(d)
            ref = mix.mean(0); m, s = ref.mean(), ref.std() + 1e-8
            self.songs.append(((stems - m / len(SOURCES)) / s).half().contiguous())  # fp16 in RAM (8 h x 4 stems)
        self.seg, self.remix_p, self.p_mic = seg, remix_p, p_mic
        lens = np.array([max(1, x.shape[-1] - seg) for x in self.songs], dtype=np.float64); self.w = lens / lens.sum()
        self.rng = np.random.default_rng(seed)
        log(f"train songs {len(self.songs)}, {sum(x.shape[-1] for x in self.songs)/SR/60:.1f} min")
    def _crop(self, si, k=None):
        x = self.songs[si]; off = random.randint(0, max(0, x.shape[-1] - self.seg))
        c = (x[:, :, off:off + self.seg] if k is None else x[k, :, off:off + self.seg]).float()
        return torch.nn.functional.pad(c, (0, self.seg - c.shape[-1])) if c.shape[-1] < self.seg else c
    def batch(self, bs):
        mixes, tg = [], []
        for _ in range(bs):
            pick = lambda: np.random.choice(len(self.songs), p=self.w)
            st = torch.stack([self._crop(pick(), k) for k in range(4)]) if random.random() < self.remix_p else self._crop(pick()).clone()
            g = torch.empty(4, 1, 1).uniform_(0.25, 1.25) * torch.where(torch.rand(4, 1, 1) < 0.5, -1.0, 1.0)
            st = st * g; sw = torch.rand(4) < 0.5; st[sw] = st[sw].flip(1)
            if random.random() < self.p_mic:
                mix, st = room_mic(st, self.rng)
            else:
                mix = st.sum(0)
            mixes.append(mix); tg.append(st)
        return torch.stack(mixes), torch.stack(tg)

@torch.no_grad()
def validate(bag, dirs, device, max_seconds=None):
    res = {s: [] for s in SOURCES}
    for d in dirs:
        mix, stems = load_song(d)
        if max_seconds: n = int(max_seconds * SR); mix, stems = mix[:, :n], stems[..., :n]
        est = separate(bag, mix, device, shifts=0)
        for i, s in enumerate(SOURCES):
            if stems[i].abs().max() > 1e-4: res[s].append(sdr(est[s].numpy(), stems[i].numpy()))
    per = {s: float(np.mean(v)) if v else float("nan") for s, v in res.items()}
    per["mean"] = float(np.nanmean([per[s] for s in SOURCES])); return per

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--segment", type=float, default=7.8, help="Training crop in seconds. Use 1 for CPU smoke tests.")
    ap.add_argument("--init", required=True, help="v1 fine-tuned weights (finetuned_htdemucs_sanidha_v1.th)")
    ap.add_argument("--max-hours", type=float, default=3.0); ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--steps-per-epoch", type=int, default=300); ap.add_argument("--batch", type=int, default=0)
    ap.add_argument("--effective-batch", type=int, default=8); ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--warmup", type=int, default=100); ap.add_argument("--clip", type=float, default=5.0)
    ap.add_argument("--patience", type=int, default=6); ap.add_argument("--lr-patience", type=int, default=3)
    ap.add_argument("--val-max-seconds", type=float, default=120); ap.add_argument("--remix-p", type=float, default=0.7)
    ap.add_argument("--p-mic", type=float, default=0.3); ap.add_argument("--resume", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu"); ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    if not 1 <= a.segment <= 7.8: ap.error("--segment must be between 1 and 7.8 seconds")
    os.makedirs(a.out, exist_ok=True)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    dev = torch.device(a.device)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True; torch.backends.cudnn.benchmark = True
        vram = torch.cuda.get_device_properties(0).total_memory / 2**30; log(f"GPU {torch.cuda.get_device_name(0)} {vram:.0f} GB")
        a.batch = a.batch or (8 if vram >= 70 else 4 if vram >= 40 else 2)
    a.batch = a.batch or 1
    bag = pretrained_bag("htdemucs"); model = bag.models[0].to(dev); assert list(model.sources) == SOURCES
    if not os.path.isfile(a.init): raise FileNotFoundError(a.init)
    if a.init:
        pkg = torch.load(a.init, map_location="cpu", weights_only=True); model.load_state_dict(pkg["model"] if "model" in pkg else pkg)
        log("warm start from", a.init)
    SEG = Fraction(39, 5); seg = int(a.segment * SR)
    train = Sampler(song_dirs(a.data, "train"), seg, a.remix_p, a.p_mic, a.seed); vdirs = song_dirs(a.data, "valid")
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    hist, ep0, best, bad, flat = [], 0, -1e9, 0, 0
    if a.resume and os.path.exists(a.resume):
        p = torch.load(a.resume, map_location="cpu", weights_only=True); model.load_state_dict(p["model"]); opt.load_state_dict(p["opt"])
        hist, ep0, best, bad, flat = p["hist"], p["epoch"], p["best"], p["bad"], p["flat"]; log(f"resumed epoch {ep0}")
    from demucs.apply import BagOfModels
    def run_val():
        model.eval(); model.segment = SEG; v = validate(BagOfModels([model]), vdirs, dev, a.val_max_seconds); model.train(); return v
    def save(path, ep):
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), hist=hist, epoch=ep, best=best, bad=bad, flat=flat,
                        args=vars(a), sources=SOURCES, mapping=dict(vocals="vocals", drums="mridangam+ghatam", bass="tanpura", other="violin")), path + ".tmp")
        os.replace(path + ".tmp", path)
    if not hist:
        v = run_val(); hist.append(dict(epoch=0, val=v)); best = v["mean"]; log("epoch 0 val", json.dumps({k: round(x, 2) for k, x in v.items()}))
        save(os.path.join(a.out, "best.th"), 0)
    t0 = time.time(); step = ep0 * a.steps_per_epoch; stop = None; model.train()
    for ep in range(ep0 + 1, a.epochs + 1):
        losses = []; te = time.time()
        for it in range(a.steps_per_epoch):
            lr = a.lr * min(1.0, (step + 1) / a.warmup) * (0.5 ** sum(h.get("halved", 0) for h in hist))
            for g in opt.param_groups: g["lr"] = lr
            accum = max(1, a.effective_batch // a.batch); opt.zero_grad(set_to_none=True); tot = 0.0
            for _ in range(accum):
                mix, stems = train.batch(a.batch); mix, stems = mix.to(dev), stems.to(dev)
                try:
                    loss = torch.nn.functional.l1_loss(model(mix), stems) / accum; loss.backward()
                except torch.cuda.OutOfMemoryError:
                    if a.batch <= 1: raise
                    a.batch //= 2; torch.cuda.empty_cache(); log(f"OOM -> batch {a.batch}"); tot = None; break
                tot += loss.item()
            if tot is None: continue
            torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip); opt.step(); step += 1; losses.append(tot)
            if it % 50 == 0: log(f"ep {ep} it {it} loss {tot:.4f} lr {lr:.1e} {(time.time()-te)/(it+1):.2f}s/step")
            if (time.time() - t0) / 3600 > a.max_hours: stop = "time budget"; break
        v = run_val(); rec = dict(epoch=ep, val=v, train_loss=float(np.mean(losses)) if losses else None, minutes=round((time.time()-t0)/60, 1), step=step)
        if v["mean"] > best + 0.05: best, bad, flat = v["mean"], 0, 0; save(os.path.join(a.out, "best.th"), ep); rec["best"] = True
        else:
            bad += 1; flat += 1
            if flat >= a.lr_patience: rec["halved"] = 1; flat = 0
        hist.append(rec); save(os.path.join(a.out, "last.th"), ep); json.dump(hist, open(os.path.join(a.out, "history.json"), "w"), indent=1)
        log(f"epoch {ep} val", json.dumps({k: round(x, 2) for k, x in v.items()}), f"best {best:.2f} bad {bad}")
        if stop: break
        if bad >= a.patience: stop = "early stop"; break
    stop = stop or "epoch budget"; json.dump(hist, open(os.path.join(a.out, "history.json"), "w"), indent=1)
    open(os.path.join(a.out, "STOP_REASON"), "w").write(stop + "\n"); log(f"done ({stop}) best {best:.2f} dB, {step} steps")

if __name__ == "__main__":
    main()
