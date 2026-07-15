"""On-the-fly VAD training dataset with SNR mixing and transitions."""

from __future__ import annotations

import glob
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from .features import AudioConfig, extract_frame_features, load_audio, normalize


AUDIO_EXTS = (".flac", ".wav", ".mp3", ".ogg", ".WAV", ".FLAC")


def list_audio_files(root: str | Path, limit: Optional[int] = None) -> List[str]:
    root = Path(root)
    files: List[str] = []
    if not root.exists():
        return files
    for ext in AUDIO_EXTS:
        files.extend(str(p) for p in root.rglob(f"*{ext}"))
    files = sorted(files)
    if limit is not None:
        files = files[:limit]
    return files


@dataclass
class DatasetConfig:
    speech_dir: str = "data/speech"
    noise_dir: str = "data/noise"
    sample_rate: int = 16000
    clip_duration: float = 3.0
    clips_per_file: int = 5
    snr_min: float = 0.0
    snr_max: float = 20.0
    mix_probability: float = 0.6
    transition_probability: float = 0.2
    gain_jitter_db: float = 6.0
    max_speech_files: Optional[int] = None
    max_noise_files: Optional[int] = None


def mix_at_snr(speech: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    speech = normalize(speech)
    noise = normalize(noise)
    if len(noise) < len(speech):
        reps = int(np.ceil(len(speech) / len(noise)))
        noise = np.tile(noise, reps)[: len(speech)]
    else:
        start = random.randint(0, max(0, len(noise) - len(speech)))
        noise = noise[start : start + len(speech)]
    speech_power = np.mean(speech**2) + 1e-9
    noise_power = np.mean(noise**2) + 1e-9
    target_noise_power = speech_power / (10 ** (snr_db / 10.0))
    scale = np.sqrt(target_noise_power / noise_power)
    mixed = speech + scale * noise
    return normalize(mixed)


def apply_gain_jitter(audio: np.ndarray, db_range: float) -> np.ndarray:
    db = random.uniform(-db_range, db_range)
    return normalize(audio * (10 ** (db / 20.0)))


class VADDataset(Dataset):
    """Returns mel features and frame labels for CNN+Transformer training.

    Labels are at original hop resolution; the training module downsamples
    them to match the CNN stride-2 output.
    """

    MODES = ("pure_speech", "pure_noise", "mixed", "transition", "transition_reverse")

    def __init__(self, cfg: DatasetConfig, audio_cfg: Optional[AudioConfig] = None):
        self.cfg = cfg
        self.audio_cfg = audio_cfg or AudioConfig(sample_rate=cfg.sample_rate)
        self.clip_samples = int(cfg.clip_duration * cfg.sample_rate)
        self.speech_files = list_audio_files(cfg.speech_dir, cfg.max_speech_files)
        self.noise_files = list_audio_files(cfg.noise_dir, cfg.max_noise_files)
        if not self.speech_files:
            # Synthetic fallback so unit smoke tests / Space builds don't crash
            self.speech_files = ["__synthetic_speech__"]
        if not self.noise_files:
            self.noise_files = ["__synthetic_noise__"]
        self.index: List[Tuple[str, int]] = []
        for path in self.speech_files:
            for clip_i in range(cfg.clips_per_file):
                self.index.append((path, clip_i))

    def __len__(self) -> int:
        return len(self.index)

    def _load_or_synth(self, path: str, kind: str) -> np.ndarray:
        if path.startswith("__synthetic_"):
            t = np.linspace(0, self.cfg.clip_duration, self.clip_samples, endpoint=False)
            if kind == "speech":
                # voiced-ish harmonic + silence gaps
                audio = 0.3 * np.sin(2 * np.pi * 180 * t)
                audio += 0.1 * np.sin(2 * np.pi * 360 * t)
                gate = ((t % 1.0) < 0.6).astype(np.float32)
                audio = audio * gate
            else:
                audio = 0.05 * np.random.randn(self.clip_samples)
            return normalize(audio.astype(np.float32))
        audio = load_audio(path, sr=self.cfg.sample_rate)
        return audio

    def _random_clip(self, audio: np.ndarray) -> np.ndarray:
        if len(audio) <= self.clip_samples:
            out = np.zeros(self.clip_samples, dtype=np.float32)
            out[: len(audio)] = audio
            return out
        start = random.randint(0, len(audio) - self.clip_samples)
        return audio[start : start + self.clip_samples].astype(np.float32)

    def _choose_mode(self) -> str:
        r = random.random()
        if r < self.cfg.transition_probability / 2:
            return "transition"
        if r < self.cfg.transition_probability:
            return "transition_reverse"
        r2 = random.random()
        if r2 < self.cfg.mix_probability:
            return "mixed"
        return random.choice(["pure_speech", "pure_noise"])

    def __getitem__(self, idx: int):
        speech_path, _ = self.index[idx]
        speech = self._random_clip(self._load_or_synth(speech_path, "speech"))
        noise_path = random.choice(self.noise_files)
        noise = self._random_clip(self._load_or_synth(noise_path, "noise"))
        mode = self._choose_mode()
        n = self.clip_samples
        half = n // 2

        if mode == "pure_speech":
            audio = speech
            frame_label_value = 1.0
            transition = False
            first_half_speech = True
        elif mode == "pure_noise":
            audio = noise
            frame_label_value = 0.0
            transition = False
            first_half_speech = False
        elif mode == "mixed":
            snr = random.uniform(self.cfg.snr_min, self.cfg.snr_max)
            audio = mix_at_snr(speech, noise, snr)
            frame_label_value = 1.0
            transition = False
            first_half_speech = True
        elif mode == "transition":
            audio = np.concatenate([noise[:half], speech[half:n]])
            transition = True
            first_half_speech = False
            frame_label_value = None
        else:  # transition_reverse
            audio = np.concatenate([speech[:half], noise[half:n]])
            transition = True
            first_half_speech = True
            frame_label_value = None

        # Optional time shift
        shift = random.randint(-int(0.2 * self.cfg.sample_rate), int(0.2 * self.cfg.sample_rate))
        if shift != 0:
            audio = np.roll(audio, shift)

        audio = apply_gain_jitter(audio, self.cfg.gain_jitter_db)
        # Light hiss
        if random.random() < 0.3:
            hiss = 0.01 * np.random.randn(len(audio)).astype(np.float32)
            audio = normalize(audio + hiss)

        feats = extract_frame_features(audio, self.audio_cfg)
        mel = feats["mel"]  # (T, 40)
        t_frames = mel.shape[0]

        if transition:
            labels = np.zeros(t_frames, dtype=np.float32)
            mid = t_frames // 2
            if first_half_speech:
                labels[:mid] = 1.0
            else:
                labels[mid:] = 1.0
        else:
            labels = np.full(t_frames, frame_label_value, dtype=np.float32)

        return {
            "mel": torch.from_numpy(mel),
            "labels": torch.from_numpy(labels),
            "mode": mode,
        }


def collate_vad(batch: Sequence[dict]):
    """Pad variable-length mels/labels in a batch."""
    max_t = max(item["mel"].shape[0] for item in batch)
    n_mels = batch[0]["mel"].shape[1]
    bsz = len(batch)
    mels = torch.zeros(bsz, max_t, n_mels)
    labels = torch.zeros(bsz, max_t)
    lengths = torch.zeros(bsz, dtype=torch.long)
    modes = []
    for i, item in enumerate(batch):
        t = item["mel"].shape[0]
        mels[i, :t] = item["mel"]
        labels[i, :t] = item["labels"]
        lengths[i] = t
        modes.append(item["mode"])
    return {"mel": mels, "labels": labels, "lengths": lengths, "modes": modes}
