"""Local-only bounded decoding at 48 kHz. DI levels are never normalized before a rig."""

import io
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pyloudnorm as pyln
import soundfile as sf
from scipy import signal

from config import DEMUCS, FORMATS, ROOT, SR, WEIGHTS


def db(x):
    return 20 * np.log10(np.maximum(np.abs(x), 1e-8))


def mono(x, notes=None, fit=None):
    """Preserve the recorded gain of a DI in a one-sided stereo export."""
    if x.ndim == 1:
        return x
    if x.shape[1] == 1:
        return x[:, 0]
    probe = x if fit is None else fit
    levels = np.array([np.std(v, dtype=np.float64) for v in probe.T])
    louder = int(np.argmax(levels))
    if levels.min() <= max(1e-7, levels.max() * 0.001):
        reason = "The other channel is silent or at least 60 dB lower."
    else:
        m = probe.mean(axis=1)
        if m.std() >= 0.22 * np.sqrt(np.mean(levels**2)):
            return m if fit is None else x.mean(axis=1)
        reason = "The channels nearly cancel when summed."
    if notes is not None:
        notes.append(
            f"Using the {('left', 'right')[louder]} DI channel at its recorded gain. " + reason
        )
    return x[:, louder]


def local_audio(path):
    if not path or not isinstance(path, (str, Path)):
        raise ValueError("Choose an audio file first.")
    if isinstance(path, str) and "://" in path:
        raise ValueError("Use a local audio or video file. Web links need a local excerpt first.")
    path = Path(path).expanduser().resolve()
    if not path.is_file() or path.suffix.lower() not in FORMATS:
        raise ValueError("Choose a supported local recording.")
    return path


def window_length(path, start, duration):
    """Available samples after resampling. Use the actual decoder for containers."""
    path = local_audio(path)
    try:
        with sf.SoundFile(path) as f:
            rate = f.samplerate
            samples = min(round(duration * rate), len(f) - round(start * rate))
            if samples <= 0:
                raise ValueError("Start time is beyond " + path.name)
            return (samples * SR + rate - 1) // rate
    except sf.LibsndfileError:
        return len(load(path, start, duration))


def resample(x, sr):
    if sr == SR:
        return x
    g = math.gcd(sr, SR)
    return signal.resample_poly(x, SR // g, sr // g, axis=0)


def load(path, start=0, duration=30, channel="mix", *, process_source=None):
    path = local_audio(path)
    if channel not in ("mix", "center", "side", "guitar", "left", "right"):
        raise ValueError("Unknown audio channel.")
    start, duration = float(start), float(duration)
    if not (0 <= start <= 86400 and 0.5 <= duration <= 180):
        raise ValueError("Choose a nonnegative start and 0.5–180 seconds of audio.")
    try:
        with sf.SoundFile(path) as f:
            sr = f.samplerate
            if not 8000 <= sr <= 384000:
                raise ValueError("Unsupported sample rate. Use 8–384 kHz.")
            if f.channels > 2:
                raise ValueError(
                    "Export a mono or stereo file before importing multichannel audio."
                )
            if start * sr >= len(f):
                raise ValueError("Start time is beyond the recording.")
            f.seek(round(start * sr))
            x = f.read(round(duration * sr), dtype="float32", always_2d=True)[:, :2]
    except sf.LibsndfileError as err:
        if not shutil.which("ffmpeg"):
            raise ValueError("Unsupported file. Convert to WAV first.") from err
        # Preserve the input channel layout. Forcing a stereo encode drops
        # the gain of a mono performance by 3.01 dB before reamping.
        seek = ["-seek_timestamp", "1"] if path.suffix.casefold() == ".webm" else []
        proc = subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-nostdin",
                "-protocol_whitelist",
                "file,pipe",
                *seek,
                "-ss",
                str(start),
                "-i",
                str(path),
                "-t",
                str(duration),
                "-map",
                "0:a:0",
                "-vn",
                *([] if process_source else ["-ar", str(SR)]),
                "-c:a",
                "pcm_f32le",
                "-f",
                "wav",
                "pipe:1",
            ],
            capture_output=True,
            timeout=100,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if proc.returncode:
            raise ValueError("Audio decoding failed. Try an uncompressed WAV.") from err
        with sf.SoundFile(io.BytesIO(proc.stdout)) as f:
            if f.channels > 2:
                raise ValueError(
                    "Export a mono or stereo file before importing multichannel audio."
                ) from err
            sr = f.samplerate
            if not 8000 <= sr <= 384000:
                raise ValueError("Unsupported sample rate. Use 8–384 kHz.")
            x = f.read(round(duration * sr), dtype="float32", always_2d=True)
    if len(x) < sr * 0.48:
        raise ValueError("Less than half a second remains. Check the starting time.")
    if process_source is None:
        x = resample(x, sr)
    if channel in ("left", "right"):
        if channel == "right" and x.shape[1] < 2:
            raise ValueError("No right channel in a mono recording.")
        x = x[:, [int(channel == "right")]]
    if channel == "side":
        if x.shape[1] < 2:
            raise ValueError("Side extraction needs a stereo mix.")
        x = (x[:, 0:1] - x[:, 1:2]) * 0.5
    if channel == "center":
        x = x.mean(axis=1, keepdims=True)
    if (
        not np.isfinite(x).all()
        or np.max(abs(x)) > 64
        or all(v.std(dtype=np.float64) < 1e-6 for v in x.T)
    ):
        raise ValueError("Silent or invalid recording. Check time and channel.")
    if process_source is not None:
        x = resample(process_source(x, sr), sr)
    return x


def wav(path, x, raw=False):
    if not np.isfinite(x).all():
        raise ValueError("Render contains invalid samples.")
    if not raw:
        x = x / max(1.0, np.max(abs(x)) / 0.98)
    sf.write(path, x, SR, subtype="FLOAT" if raw else "PCM_24")


def loudness(x, relative=False):
    # Measure quiet material above the absolute loudness gate, then subtract
    # that offset. This keeps equivalent quiet and loud auditions comparable.
    peak = float(np.max(abs(x)))
    if peak < 1e-8:
        raise ValueError("No measurable loudness. Check the selected range.")
    gain = 0.8 / peak if relative or peak < 0.003 else 1.0
    meter = pyln.Meter(SR)
    lu = float(meter.integrated_loudness(x * gain if gain != 1 else x))
    if not math.isfinite(lu) and gain == 1:
        return loudness(x, relative=True)
    if not math.isfinite(lu):
        raise ValueError("No measurable loudness. Check the selected range.")
    return lu - 20 * math.log10(gain)


def level_match(files, folder, progress=None):
    """Common target drops for all clips when any one would clip."""
    levels = []
    for i, f in enumerate(files):
        if progress:
            progress(i, 2 * len(files))
        x, s = sf.read(folder / f, always_2d=True, dtype="float32")
        if s != SR:
            raise ValueError("Unexpected audition sample rate")
        if x.shape[1] == 1:
            x = np.repeat(x, 2, axis=1)
        levels.append((loudness(x, relative=True), float(db(abs(x).max()))))
    target = min([-18.0] + [l - p - 2 for l, p in levels])
    results = []
    for i, (f, (l, _)) in enumerate(zip(files, levels, strict=True)):
        if progress:
            progress(i + len(files), 2 * len(files))
        y = sf.read(folder / f, always_2d=True, dtype="float32")[0]
        if y.shape[1] == 1:
            y = np.repeat(y, 2, axis=1)
        name = f"Listen-{i + 1:02}.wav"
        wav(folder / name, y * 10 ** ((target - l) / 20))
        results.append(dict(file=name, lufs=round(target, 2), gain=round(target - l, 2)))
    return results


def isolate(x, folder):
    """Use only the cached six-source weights. No torch hub download path."""
    if not DEMUCS.is_file() or not WEIGHTS.is_file():
        raise ValueError(
            "Local six-stem model unavailable. Choose a channel or use a previously separated stem."
        )
    inp, out = folder / "Source.wav", folder / "Guitar.wav"
    wav(inp, x, True)
    p = subprocess.run(
        [str(DEMUCS), str(ROOT / "isolate.py"), str(WEIGHTS), str(inp), str(out)],
        capture_output=True,
        timeout=900,
    )
    if p.returncode:
        raise ValueError("Local Demucs failed. " + p.stderr.decode("utf8", "replace")[-350:])
    return load(out, duration=180)


def wave_plot(x):
    m = mono(x)
    w = max(1, len(m) // 420)
    peaks = np.max(np.abs(m[: w * 420].reshape(420, w)), axis=1)
    return np.round(peaks / max(0.000001, peaks.max()), 3).tolist()
