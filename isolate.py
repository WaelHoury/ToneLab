"""Run in the optional local Demucs environment. Accept the known local model only."""

import hashlib
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from demucs.apply import apply_model
from demucs.states import load_model
from scipy.signal import resample_poly


def main(model, src, out):
    if hashlib.sha256(Path(model).read_bytes()).hexdigest() != CHECKSUM:
        raise ValueError("Unexpected six-stem checkpoint. No weights loaded.")
    net = load_model(torch.load(model, map_location="cpu", weights_only=False)).eval()
    x, s = sf.read(src, always_2d=True, dtype="float32")
    if s != 48000 or net.samplerate != 44100:
        raise ValueError("Unexpected sample rate")
    if x.shape[1] == 1:
        x = np.repeat(x, 2, axis=1)
    audio = torch.from_numpy(resample_poly(x, 147, 160, axis=0).T.copy())
    mu, sig = audio.mean(), audio.std().clamp(min=1e-6)
    with torch.inference_mode():
        pred = (
            apply_model(
                net,
                ((audio - mu) / sig)[None],
                device="cuda" if torch.cuda.is_available() else "cpu",
                overlap=0.25,
                shifts=0,
                split=True,
                progress=False,
            )[0, net.sources.index("guitar")]
            * sig
            + mu
        )
    y = resample_poly(pred.detach().cpu().numpy().T, 160, 147, axis=0)[: len(x)]
    sf.write(out, y, 48000, subtype="FLOAT")


CHECKSUM = "34c22ccb381c6f9fdbf324f04e1e2fe21aaaf293f5ded163a162697ff9a02ddd"
if __name__ == "__main__":
    main(*sys.argv[1:])
