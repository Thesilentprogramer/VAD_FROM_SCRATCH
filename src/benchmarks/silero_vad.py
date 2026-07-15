"""Silero VAD benchmark wrapper."""

from __future__ import annotations

import numpy as np
import torch
from numpy.typing import NDArray


class SileroVADWrapper:
    def __init__(self, sample_rate: int = 16000, device: str = "cpu"):
        self.sample_rate = sample_rate
        self.device = device
        self.model, utils = torch.hub.load(
            repo_or_dir="snakers4/silero-vad",
            model="silero_vad",
            force_reload=False,
            onnx=False,
            trust_repo=True,
        )
        self.model.to(device)
        self.model.eval()
        (self.get_speech_timestamps, _, _, _, _) = utils

    def probs(self, audio: NDArray[np.floating], hop_len: int = 160) -> NDArray[np.float32]:
        wav = torch.from_numpy(np.asarray(audio, dtype=np.float32)).to(self.device)
        # Silero window is 512 samples @ 16k (~32ms). Collect window probs then align.
        window = 512
        if len(wav) < window:
            wav = torch.nn.functional.pad(wav, (0, window - len(wav)))

        probs_win = []
        with torch.no_grad():
            for start in range(0, len(wav) - window + 1, window):
                chunk = wav[start : start + window]
                p = self.model(chunk, self.sample_rate).item()
                probs_win.append(p)

        if not probs_win:
            probs_win = [0.0]

        n_out = max(1, 1 + (len(audio) - 400) // hop_len) if len(audio) >= 400 else 1
        # Each Silero window advances by 512 samples ≈ 3.2 hops of 160
        hops_per_win = max(1, window // hop_len)
        out = np.zeros(n_out, dtype=np.float32)
        for i, p in enumerate(probs_win):
            a = i * hops_per_win
            b = min(n_out, a + hops_per_win)
            out[a:b] = p
        if n_out > len(out):
            out = np.pad(out, (0, n_out - len(out)), constant_values=float(out[-1]))
        return out[:n_out]
