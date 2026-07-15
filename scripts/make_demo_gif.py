"""Generate a simple demo GIF for README without matplotlib animation (Pillow only)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def main():
    from src.features import normalize
    from src.vad_inference import VADEngine

    audio = normalize(
        np.concatenate(
            [
                0.04 * np.random.randn(16000).astype(np.float32),
                0.3 * np.sin(2 * np.pi * 170 * np.linspace(0, 1.0, 16000, endpoint=False)).astype(np.float32),
                0.04 * np.random.randn(8000).astype(np.float32),
            ]
        )
    )
    result = VADEngine().infer(audio, model_name="threshold")
    probs = np.asarray(result["probs"], dtype=float)
    labels = np.asarray(result["labels"], dtype=int)
    wave = np.asarray(result["waveform"]["y"], dtype=float)

    w, h = 720, 280
    frames = []
    n = 36
    for i in range(n):
        frac = (i + 1) / n
        img = Image.new("RGB", (w, h), (15, 20, 25))
        draw = ImageDraw.Draw(img)
        # waveform panel
        nw = max(2, int(len(wave) * frac))
        pts = []
        for x in range(w):
            idx = int(x / max(1, w - 1) * (nw - 1))
            y = int(90 - wave[idx] * 70)
            pts.append((x, y))
        if len(pts) > 1:
            draw.line(pts, fill=(143, 214, 181), width=2)
        # prob panel
        np_ = max(2, int(len(probs) * frac))
        pts2 = []
        for x in range(w):
            idx = int(x / max(1, w - 1) * (np_ - 1))
            y = int(250 - probs[idx] * 100)
            pts2.append((x, y))
        if len(pts2) > 1:
            draw.line(pts2, fill=(126, 182, 255), width=2)
        thr_y = int(250 - 0.5 * 100)
        draw.line([(0, thr_y), (w, thr_y)], fill=(240, 163, 94), width=1)
        decision = "SPEECH" if labels[min(np_ - 1, len(labels) - 1)] == 1 else "SILENCE"
        color = (62, 207, 142) if decision == "SPEECH" else (232, 93, 93)
        draw.text((16, 8), f"VAD From Scratch — {decision}", fill=color)
        frames.append(img)

    out = ROOT / "assets" / "demo.gif"
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=80, loop=0)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
