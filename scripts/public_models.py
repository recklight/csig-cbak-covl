# Copyright (c) 2026 Fu-Kai Chuang
# SPDX-License-Identifier: MIT
#
# Parts of this file are adapted from CMGAN (https://github.com/ruizhecao96/CMGAN),
# MIT License, Copyright (c) 2022 Ruizhe Cao (full notice in NOTICE): the forward pass
# of the time-frequency conformer block and the inference steps of src/evaluation.py.
# MetricGAN+ is in third_party/metricganplus/ (Apache License 2.0).
"""Enhance the VoiceBank+DEMAND test set with three public checkpoints (CPU).

Systems (outputs are written as 32-bit float WAV to ``OUT/<system>/<file>.wav``):

* ``metricgan+``: MetricGAN+ (Fu et al., Interspeech 2021), SpeechBrain's
  ``speechbrain/metricgan-plus-voicebank`` checkpoint ``enhance_model.ckpt``, with
  ``third_party/metricganplus/model.py`` (rebuilt in plain PyTorch from the model's
  ``hyperparams.yaml`` and SpeechBrain's ``SpectralMaskEnhancement``). The mask is
  floored at 0.05 and the output is not normalized, as SpeechBrain's training recipe
  evaluates it (comparable with the published numbers).
* ``metricgan+_peaknorm``: the same model as SpeechBrain's public interface returns it
  (no mask floor, output peak-normalized to 1); an output gain that float-input WSS is
  sensitive to.
* ``cmgan``: CMGAN (Cao et al., Interspeech 2022), ``src/best_ckpt/ckpt`` with the
  model code of the CMGAN repository (``--cmgan-src``, the ``src`` folder of a clone at
  commit 39946005d9; not included here). Inference follows its ``src/evaluation.py``:
  unit-RMS input, wrap padding to a multiple of 100 samples, 400-point Hamming STFT,
  hop 100, power-law compression 0.3. The time conformers run in groups of frequency
  rows (attention is per row, so the result is the same) to keep the memory small, and
  the five fixed reshapes the conformer asks einops for are provided here, so einops is
  not needed.
* ``mp-senet``: MP-SENet (Lu et al., 2023/2025), the authors' ``best_ckpt/g_best_vb``
  with ``third_party/mpsenet/model.py``.

Usage::

    python scripts/public_models.py metricgan+ metricgan+_peaknorm cmgan mp-senet \\
        --noisy-dir noisy_testset_wav_16k --out enhanced \\
        --metricgan-ckpt metricgan-plus-voicebank/enhance_model.ckpt \\
        --cmgan-src CMGAN/src --mpsenet-ckpt MP-SENet/best_ckpt/g_best_vb
"""
from __future__ import annotations

import argparse
import sys
import types
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SYSTEMS = ("metricgan+", "metricgan+_peaknorm", "cmgan", "mp-senet")


# --------------------------------------------------------------------------- CMGAN
def _einops_shim():
    """The reshapes CMGAN's conformer asks einops for, and nothing else."""
    def rearrange(t, pattern, **kw):
        if pattern == "b n (h d) -> b h n d":
            b, n, _ = t.shape
            return t.view(b, n, kw["h"], -1).transpose(1, 2)
        if pattern == "b h n d -> b n (h d)":
            b, h, n, d = t.shape
            return t.transpose(1, 2).reshape(b, n, h * d)
        if pattern == "i -> i ()":
            return t[:, None]
        if pattern == "j -> () j":
            return t[None, :]
        raise NotImplementedError(pattern)

    class Rearrange(nn.Module):
        def __init__(self, pattern):
            super().__init__()
            if pattern not in ("b n c -> b c n", "b c n -> b n c"):
                raise NotImplementedError(pattern)

        def forward(self, x):
            return x.transpose(1, 2)

    mod, layers, lt = (types.ModuleType(n) for n in ("einops", "einops.layers", "einops.layers.torch"))
    mod.rearrange, lt.Rearrange = rearrange, Rearrange
    mod.layers, layers.torch = layers, lt
    sys.modules.update({"einops": mod, "einops.layers": layers, "einops.layers.torch": lt})


class CMGAN:
    N_FFT, HOP, CUT = 400, 100, 16000 * 16

    def __init__(self, src: Path, ckpt: Path = None, group: int = 8):
        _einops_shim()
        sys.path.insert(0, str(src))
        from models import generator                      # CMGAN's model code (MIT)
        import utils as cm_utils
        self.compress, self.uncompress = cm_utils.power_compress, cm_utils.power_uncompress
        self.model = generator.TSCNet(num_channel=64, num_features=self.N_FFT // 2 + 1)
        self.model.load_state_dict(torch.load(ckpt or src / "best_ckpt" / "ckpt", map_location="cpu",
                                              weights_only=True))
        self.model.eval()
        for blk in (self.model.TSCB_1, self.model.TSCB_2, self.model.TSCB_3, self.model.TSCB_4):
            blk.forward = types.MethodType(self._tscb_forward(group), blk)
        self.window = torch.hamming_window(self.N_FFT)

    @staticmethod
    def _tscb_forward(group):
        def forward(self, x_in):                          # = TSCB.forward, rows in groups
            b, c, t, f = x_in.size()
            x_t = x_in.permute(0, 3, 2, 1).contiguous().view(b * f, t, c)
            x_t = torch.cat([self.time_conformer(x) + x for x in x_t.split(group)])
            x_f = x_t.view(b, f, t, c).permute(0, 2, 1, 3).contiguous().view(b * t, f, c)
            x_f = self.freq_conformer(x_f) + x_f
            return x_f.view(b, t, f, c).permute(0, 3, 1, 2)
        return forward

    @torch.no_grad()
    def __call__(self, noisy: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(np.asarray(noisy, np.float32))[None]
        c = torch.sqrt(x.size(-1) / torch.sum(x ** 2.0, dim=-1))
        x = (x.T * c).T
        length = x.size(-1)
        padded = int(np.ceil(length / 100)) * 100
        x = torch.cat([x, x[:, :padded - length]], dim=-1)
        if padded > self.CUT:
            batch = int(np.ceil(padded / self.CUT))
            while 100 % batch:
                batch += 1
            x = x.reshape(batch, -1)
        spec = torch.view_as_real(torch.stft(x, self.N_FFT, self.HOP, window=self.window,
                                             onesided=True, return_complex=True))
        spec = self.compress(spec).permute(0, 1, 3, 2)
        real, imag = self.model(spec)
        est = self.uncompress(real.permute(0, 1, 3, 2), imag.permute(0, 1, 3, 2)).squeeze(1)
        audio = torch.istft(torch.view_as_complex(est.contiguous()), self.N_FFT, self.HOP,
                            window=self.window, onesided=True)
        return (torch.flatten(audio / c)[:length]).numpy()


# ----------------------------------------------------------------------------- run
def build(name, args):
    if name == "cmgan":
        if not args.cmgan_src:
            sys.exit("cmgan needs --cmgan-src (the src folder of a CMGAN clone)")
        return CMGAN(args.cmgan_src)
    if name in ("metricgan+", "metricgan+_peaknorm"):
        from third_party.metricganplus.model import MetricGANPlus
        if not args.metricgan_ckpt:
            sys.exit(f"{name} needs --metricgan-ckpt (enhance_model.ckpt)")
        if name == "metricgan+":                          # SpeechBrain recipe
            return MetricGANPlus(args.metricgan_ckpt, min_mask=0.05, peak_normalise=False)
        return MetricGANPlus(args.metricgan_ckpt, min_mask=0.0, peak_normalise=True)
    if name == "mp-senet":
        if not args.mpsenet_ckpt:
            sys.exit("mp-senet needs --mpsenet-ckpt (best_ckpt/g_best_vb)")
        from third_party.mpsenet.model import Enhancer
        return Enhancer(args.mpsenet_ckpt)
    raise ValueError(name)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("systems", nargs="+", choices=SYSTEMS)
    ap.add_argument("--noisy-dir", type=Path, required=True, help="16-kHz noisy test files")
    ap.add_argument("--out", type=Path, required=True, help="outputs go to OUT/<system>/")
    ap.add_argument("--metricgan-ckpt", type=Path)
    ap.add_argument("--cmgan-src", type=Path)
    ap.add_argument("--mpsenet-ckpt", type=Path)
    ap.add_argument("--limit", type=int, help="enhance only the first N files")
    ap.add_argument("--threads", type=int, default=4, help="CPU threads for torch")
    args = ap.parse_args(argv)
    torch.set_num_threads(args.threads)
    names = sorted(p.name for p in args.noisy_dir.glob("*.wav"))[:args.limit]
    for system in args.systems:
        enhance = build(system, args)
        out = args.out / system
        out.mkdir(parents=True, exist_ok=True)
        for i, name in enumerate(names, 1):
            noisy, sr = sf.read(str(args.noisy_dir / name), dtype="float32")
            if sr != 16000:
                sys.exit(f"{name}: need 16 kHz, found {sr} Hz")
            sf.write(str(out / name), enhance(noisy), sr, subtype="FLOAT")
            print(f"\r{system}: {i}/{len(names)}", end="", file=sys.stderr)
        print(file=sys.stderr)


if __name__ == "__main__":
    main()
