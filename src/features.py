"""Audio framing and feature extraction for VAD."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import librosa
import numpy as np
from numpy.typing import NDArray


@dataclass
class AudioConfig:
    sample_rate: int = 16000
    frame_len: int = 400  # 25 ms
    hop_len: int = 160  # 10 ms
    n_mels: int = 40
    n_mfcc: int = 13
    n_fft: int = 512


def load_audio(
    path_or_bytes,
    sr: int = 16000,
    *,
    is_bytes: bool = False,
) -> NDArray[np.float32]:
    """Load mono float32 audio resampled to ``sr``."""
    if is_bytes:
        import io

        import soundfile as sf

        audio, file_sr = sf.read(io.BytesIO(path_or_bytes), always_2d=False)
        audio = np.asarray(audio, dtype=np.float32)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if file_sr != sr:
            audio = librosa.resample(audio, orig_sr=file_sr, target_sr=sr)
    else:
        audio, _ = librosa.load(path_or_bytes, sr=sr, mono=True)
        audio = audio.astype(np.float32)
    return normalize(audio)


def normalize(audio: NDArray[np.floating]) -> NDArray[np.float32]:
    audio = np.asarray(audio, dtype=np.float32)
    peak = float(np.max(np.abs(audio))) + 1e-9
    return (audio / peak).astype(np.float32)


def frame_signal(
    audio: NDArray[np.floating],
    frame_len: int = 400,
    hop_len: int = 160,
    window: bool = True,
) -> NDArray[np.float32]:
    """Return framed audio of shape (n_frames, frame_len)."""
    audio = np.asarray(audio, dtype=np.float32)
    if len(audio) < frame_len:
        audio = np.pad(audio, (0, frame_len - len(audio)))

    n_frames = 1 + (len(audio) - frame_len) // hop_len
    if n_frames <= 0:
        n_frames = 1
        audio = np.pad(audio, (0, frame_len - len(audio)))

    frames = np.lib.stride_tricks.as_strided(
        audio,
        shape=(n_frames, frame_len),
        strides=(audio.strides[0] * hop_len, audio.strides[0]),
        writeable=False,
    ).copy()

    if window:
        frames *= np.hanning(frame_len).astype(np.float32)
    return frames.astype(np.float32)


def short_time_energy(frames: NDArray[np.floating]) -> NDArray[np.float32]:
    return np.mean(frames**2, axis=1).astype(np.float32)


def zero_crossing_rate(frames: NDArray[np.floating]) -> NDArray[np.float32]:
    signs = np.sign(frames)
    signs[signs == 0] = 1
    zcr = np.mean(np.abs(np.diff(signs, axis=1)) > 0, axis=1)
    return zcr.astype(np.float32)


def log_mel_spectrogram(
    audio: NDArray[np.floating],
    cfg: Optional[AudioConfig] = None,
) -> NDArray[np.float32]:
    """Return log-mel of shape (n_frames, n_mels)."""
    cfg = cfg or AudioConfig()
    mel = librosa.feature.melspectrogram(
        y=np.asarray(audio, dtype=np.float32),
        sr=cfg.sample_rate,
        n_fft=cfg.n_fft,
        hop_length=cfg.hop_len,
        win_length=cfg.frame_len,
        n_mels=cfg.n_mels,
        window="hann",
        center=False,
        power=2.0,
    )
    log_mel = librosa.power_to_db(mel, ref=np.max).T  # (T, n_mels)
    return log_mel.astype(np.float32)


def mfcc_features(
    audio: NDArray[np.floating],
    cfg: Optional[AudioConfig] = None,
    with_deltas: bool = True,
) -> NDArray[np.float32]:
    """Return MFCC (+ optional deltas) of shape (n_frames, D)."""
    cfg = cfg or AudioConfig()
    mfcc = librosa.feature.mfcc(
        y=np.asarray(audio, dtype=np.float32),
        sr=cfg.sample_rate,
        n_mfcc=cfg.n_mfcc,
        n_fft=cfg.n_fft,
        hop_length=cfg.hop_len,
        win_length=cfg.frame_len,
        n_mels=cfg.n_mels,
        center=False,
    )
    feats = [mfcc]
    if with_deltas:
        feats.append(librosa.feature.delta(mfcc))
        feats.append(librosa.feature.delta(mfcc, order=2))
    stacked = np.vstack(feats).T
    return stacked.astype(np.float32)


def extract_frame_features(
    audio: NDArray[np.floating],
    cfg: Optional[AudioConfig] = None,
) -> Dict[str, NDArray[np.float32]]:
    """Extract all V1/V2 features aligned to the same frame grid."""
    cfg = cfg or AudioConfig()
    audio = normalize(audio)
    frames = frame_signal(audio, cfg.frame_len, cfg.hop_len, window=True)
    energy = short_time_energy(frames)
    zcr = zero_crossing_rate(frames)
    mel = log_mel_spectrogram(audio, cfg)

    # Align lengths (librosa center=False should match, but be safe)
    n = min(len(energy), len(zcr), mel.shape[0])
    return {
        "frames": frames[:n],
        "energy": energy[:n],
        "zcr": zcr[:n],
        "mel": mel[:n],
        "n_frames": np.asarray([n], dtype=np.int32),
    }


def frame_times(
    n_frames: int,
    hop_len: int = 160,
    sample_rate: int = 16000,
) -> NDArray[np.float32]:
    return (np.arange(n_frames) * hop_len / sample_rate).astype(np.float32)


def downsample_labels(labels: NDArray[np.floating], factor: int = 2) -> NDArray[np.float32]:
    """Align labels to CNN stride-2 output by max-pooling adjacent frames."""
    labels = np.asarray(labels, dtype=np.float32)
    n = (len(labels) // factor) * factor
    if n == 0:
        return labels[:0]
    reshaped = labels[:n].reshape(-1, factor)
    return reshaped.max(axis=1)


def upsample_probs(probs: NDArray[np.floating], target_len: int, factor: int = 2) -> NDArray[np.float32]:
    """Repeat stride-2 probabilities back to original hop resolution."""
    probs = np.asarray(probs, dtype=np.float32)
    up = np.repeat(probs, factor)
    if len(up) < target_len:
        up = np.pad(up, (0, target_len - len(up)), constant_values=float(up[-1]) if len(up) else 0.0)
    return up[:target_len].astype(np.float32)
