"""WebRTC VAD benchmark wrapper."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


class WebRTCVADWrapper:
    def __init__(self, sample_rate: int = 16000, aggressiveness: int = 2):
        try:
            import webrtcvad
        except Exception as e:
            # setuptools/pkg_resources issues on some Pythons — soft fail
            raise ImportError(
                "webrtcvad is unavailable. Install setuptools<81 and webrtcvad. "
                f"Original error: {e}"
            ) from e

        if sample_rate not in (8000, 16000, 32000, 48000):
            raise ValueError("WebRTC VAD requires 8/16/32/48 kHz")
        self.sample_rate = sample_rate
        self.vad = webrtcvad.Vad(aggressiveness)
        # WebRTC frame must be 10/20/30 ms
        self.frame_ms = 10
        self.frame_bytes = int(sample_rate * self.frame_ms / 1000) * 2  # int16

    def probs(self, audio: NDArray[np.floating], hop_len: int = 160) -> NDArray[np.float32]:
        pcm = np.clip(audio, -1.0, 1.0)
        pcm16 = (pcm * 32767.0).astype(np.int16).tobytes()
        n_webrtc = len(pcm16) // self.frame_bytes
        webrtc_labels = []
        for i in range(n_webrtc):
            chunk = pcm16[i * self.frame_bytes : (i + 1) * self.frame_bytes]
            try:
                webrtc_labels.append(1.0 if self.vad.is_speech(chunk, self.sample_rate) else 0.0)
            except Exception:
                webrtc_labels.append(0.0)
        if not webrtc_labels:
            return np.zeros(1, dtype=np.float32)

        # Map 10ms WebRTC frames onto hop_len grid (also 10ms at 16k / hop 160)
        n_out = max(1, 1 + (len(audio) - 400) // hop_len) if len(audio) >= 400 else 1
        probs = np.zeros(n_out, dtype=np.float32)
        for i in range(n_out):
            j = min(i, len(webrtc_labels) - 1)
            probs[i] = webrtc_labels[j]
        return probs
