"""Offline contract tests. These never fetch or publish learned weights."""
from pathlib import Path
import json
import tarfile
import tempfile
import unittest

import numpy as np
import soundfile as sf
import torch

import teacher as t


class Contract(unittest.TestCase):
    def test_reject_wrong_precision_shape_keys_and_nonfinite(self):
        ref = {"x": torch.ones(2)}
        for tensor in (torch.ones(2).half(), torch.ones(2).bfloat16(), torch.ones(2).byte(),
                       torch.ones(3), torch.tensor([1., float("nan")])):
            with self.subTest(tensor=tensor), self.assertRaises(ValueError):
                t.validate_state({"x": tensor}, ref)
        with self.assertRaises(ValueError):
            t.validate_state({"wrong": ref["x"]}, ref)

    def test_never_guess_teacher_lineage(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "file.th"
            path.write_text("version https://git-lfs.github.com/spec/v1\n")
            with self.assertRaisesRegex(ValueError, "LFS"):
                t.read_checkpoint(path)
            pkg = dict(sources=t.HEADS, mapping=t.MAPPING, epoch=2, best_val_mean_sdr=12.,
                       model={}, base=t.BASE)
            for changes in (dict(base="htdemucs (demucs 4.1.0)"), dict(epoch=0),
                            dict(mapping={}), dict(sources=t.HEADS[::-1]), dict(base=None)):
                torch.save({**pkg, **changes}, path)
                with self.assertRaises(ValueError):
                    t.read_checkpoint(path)

    def test_archive_refuses_links_and_missing_teacher(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for entry in ("results/students/multi/best.pt", "results/finetuned_htdemucs_sanidha_v2.th"):
                with tarfile.open(root / "bad.tar", "w") as archive:
                    link = tarfile.TarInfo(entry)
                    link.type = tarfile.SYMTYPE
                    link.linkname = "../outside"
                    archive.addfile(link)
                with self.assertRaisesRegex(ValueError, "regular v2"):
                    t.export(root / "bad.tar", root / "bundle")
                self.assertFalse((root / "bundle").exists())

    def test_bad_audio(self):
        for mix in (torch.ones(1, 100), torch.zeros(2, 1), torch.full((2, 10), float("inf"))):
            with self.assertRaises(ValueError):
                t.separate(None, mix)
        self.assertEqual(t.separate(None, torch.zeros(2, 20)).shape, (4, 2, 20))

    def test_full_size_offline_roundtrip(self):
        # Random FP32 initialization in the trainer's native envelope, deliberately no audio corpus.
        torch.manual_seed(12)
        model = t.architecture()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt, bundle = root / "dummy.th", root / "private"
            torch.save(dict(model=model.state_dict(), args={"p_mic": 0.3, "data": "PRIVATE_PATH"},
                            opt={"key": "PRIVATE_OPT"}, epoch=1, best=0., sources=t.HEADS,
                            mapping=t.MAPPING), ckpt)
            info = t.export(ckpt, bundle)
            self.assertEqual(info["parameter_count"], 41984456)
            self.assertNotIn("PRIVATE", json.dumps(info))
            self.assertEqual({p.name for p in bundle.iterdir()}, {"manifest.json", t.WEIGHTS})
            with self.assertRaises(FileExistsError):
                t.export(ckpt, bundle)
            restored = t.load_bundle(bundle)
            with torch.no_grad():
                tone = torch.sin(torch.arange(44100) * 0.05) / 4
                signal = tone.repeat(2, 1)
                expected = t.separate(t.BagOfModels([model]).eval(), signal)
            sf.write(root / "tone.wav", tone.numpy(), t.RATE, subtype="FLOAT")
            t.separate_file(restored, root / "tone.wav", root / "out")
            for i, name in enumerate(("percussion", "tanpura", "violin", "vocals")):
                audio, rate = sf.read(root / "out" / (name + ".wav"), dtype="float32")
                self.assertEqual(rate, 44100)
                self.assertEqual(audio.shape, (44100, 2))
                np.testing.assert_allclose(audio, expected[i].numpy().T, rtol=1e-5, atol=1e-6)
            with (bundle / t.WEIGHTS).open("ab") as fp:
                fp.write(b"changed")
            with self.assertRaisesRegex(ValueError, "checksum"):
                t.load_bundle(bundle)


if __name__ == "__main__":
    unittest.main()
