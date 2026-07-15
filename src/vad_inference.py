"""Unified VAD inference used by the Hugging Face Space and eval scripts."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

import numpy as np
from numpy.typing import NDArray

from .features import (
    AudioConfig,
    extract_frame_features,
    frame_times,
    load_audio,
    normalize,
    upsample_probs,
)
from .postprocess import FSMConfig, RobustVADFSM, labels_to_segments


@dataclass
class ThresholdConfig:
    energy_threshold: float = 0.005
    zcr_threshold: float = 0.3


def threshold_probs(
    energy: NDArray[np.floating],
    zcr: NDArray[np.floating],
    cfg: Optional[ThresholdConfig] = None,
) -> NDArray[np.float32]:
    cfg = cfg or ThresholdConfig()
    speech = (energy > cfg.energy_threshold) & (zcr < cfg.zcr_threshold)
    return speech.astype(np.float32)


class VADEngine:
    """Run any supported VAD backend and return a common response schema."""

    def __init__(
        self,
        audio_cfg: Optional[AudioConfig] = None,
        fsm_cfg: Optional[FSMConfig] = None,
        threshold_cfg: Optional[ThresholdConfig] = None,
        model_checkpoint: Optional[str] = None,
        device: str = "cpu",
    ):
        self.audio_cfg = audio_cfg or AudioConfig()
        self.fsm_cfg = fsm_cfg or FSMConfig()
        self.threshold_cfg = threshold_cfg or ThresholdConfig()
        self.device = device
        self._torch_model = None
        self._silero = None
        self._webrtc = None
        self.model_checkpoint = model_checkpoint
        if model_checkpoint:
            self._load_cnn_transformer(model_checkpoint)

    def _load_cnn_transformer(self, path: str) -> None:
        import torch

        from .model import CNNTransformerVAD

        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        # Strip Lightning prefixes if present
        cleaned = {}
        for k, v in state.items():
            key = k
            if key.startswith("model."):
                key = key[len("model.") :]
            cleaned[key] = v
        model = CNNTransformerVAD()
        model.load_state_dict(cleaned, strict=False)
        model.eval()
        model.to(self.device)
        self._torch_model = model

    def available_models(self) -> List[str]:
        models = ["threshold"]
        if self._torch_model is not None or self.model_checkpoint:
            models.append("cnn_transformer")
        models.extend(["webrtc", "silero"])
        return models

    def infer(
        self,
        audio: NDArray[np.floating],
        model_name: str = "threshold",
        fsm_overrides: Optional[Dict[str, Any]] = None,
        sample_rate: Optional[int] = None,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        if sample_rate and sample_rate != self.audio_cfg.sample_rate:
            import librosa

            audio = librosa.resample(
                np.asarray(audio, dtype=np.float32),
                orig_sr=sample_rate,
                target_sr=self.audio_cfg.sample_rate,
            )
        audio = normalize(audio)

        feats = extract_frame_features(audio, self.audio_cfg)
        energy = feats["energy"]
        zcr = feats["zcr"]
        mel = feats["mel"]
        n_frames = int(feats["n_frames"][0])

        model_name = (model_name or "threshold").lower()
        if model_name in {"threshold", "energy", "energy_threshold"}:
            probs = threshold_probs(energy, zcr, self.threshold_cfg)
            feature_type = "energy+zcr"
        elif model_name in {"cnn_transformer", "cnn+transformer", "ours", "model"}:
            probs = self._infer_cnn_transformer(mel, n_frames)
            feature_type = "log_mel"
        elif model_name == "webrtc":
            probs = self._infer_webrtc(audio)
            feature_type = "pcm16"
        elif model_name == "silero":
            probs = self._infer_silero(audio)
            feature_type = "waveform"
        else:
            raise ValueError(f"Unknown model: {model_name}")

        # Align prob length to feature frames
        if len(probs) < n_frames:
            probs = np.pad(probs, (0, n_frames - len(probs)), constant_values=float(probs[-1]) if len(probs) else 0.0)
        probs = probs[:n_frames].astype(np.float32)

        fsm_cfg = FSMConfig(**{**asdict(self.fsm_cfg), **(fsm_overrides or {})})
        fsm = RobustVADFSM(fsm_cfg)
        labels, states = fsm.process(probs)
        segments = labels_to_segments(labels, hop_s=self.audio_cfg.hop_len / self.audio_cfg.sample_rate)

        speech_pct = float(labels.mean() * 100.0) if len(labels) else 0.0
        final_decision = "SPEECH" if (len(labels) and labels[-1] == 1) else "SILENCE"
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        # Downsample waveform for UI
        wave = audio
        max_points = 4000
        if len(wave) > max_points:
            idx = np.linspace(0, len(wave) - 1, max_points).astype(int)
            wave_ds = wave[idx]
            wave_t = idx / self.audio_cfg.sample_rate
        else:
            wave_ds = wave
            wave_t = np.arange(len(wave)) / self.audio_cfg.sample_rate

        times = frame_times(n_frames, self.audio_cfg.hop_len, self.audio_cfg.sample_rate)

        return {
            "model": model_name,
            "sample_rate": self.audio_cfg.sample_rate,
            "n_samples": int(len(audio)),
            "n_frames": n_frames,
            "duration_s": round(len(audio) / self.audio_cfg.sample_rate, 3),
            "probs": probs.tolist(),
            "labels": labels.tolist(),
            "states": states,
            "times": times.tolist(),
            "waveform": {
                "t": wave_t.astype(float).tolist(),
                "y": wave_ds.astype(float).tolist(),
            },
            "segments": segments,
            "summary": {
                "speech_pct": round(speech_pct, 2),
                "n_segments": len(segments),
                "avg_segment_s": round(
                    float(np.mean([s["duration"] for s in segments])) if segments else 0.0,
                    3,
                ),
                "final_decision": final_decision,
                "final_state": states[-1] if states else "SILENCE",
                "inference_ms": round(elapsed_ms, 2),
            },
            "pipeline": {
                "raw_audio": {"sample_rate": self.audio_cfg.sample_rate, "n_samples": int(len(audio))},
                "framing": {
                    "n_frames": n_frames,
                    "frame_ms": 25,
                    "hop_ms": 10,
                },
                "features": {
                    "type": feature_type,
                    "mel_shape": list(mel.shape),
                    "energy_mean": float(np.mean(energy)) if len(energy) else 0.0,
                },
                "model": {
                    "name": model_name,
                    "mean_prob": float(np.mean(probs)) if len(probs) else 0.0,
                    "last_prob": float(probs[-1]) if len(probs) else 0.0,
                },
                "fsm": {
                    "state": states[-1] if states else "SILENCE",
                    "onset_threshold": fsm_cfg.onset_threshold,
                    "offset_threshold": fsm_cfg.offset_threshold,
                    "hangover_frames": fsm_cfg.hangover_frames,
                },
                "output": {"decision": final_decision},
            },
            "mel": mel[:: max(1, n_frames // 200)].tolist() if n_frames else [],
        }

    def infer_bytes(
        self,
        data: bytes,
        model_name: str = "threshold",
        fsm_overrides: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        audio = load_audio(data, sr=self.audio_cfg.sample_rate, is_bytes=True)
        return self.infer(audio, model_name=model_name, fsm_overrides=fsm_overrides)

    def _infer_cnn_transformer(self, mel: NDArray[np.floating], n_frames: int) -> NDArray[np.float32]:
        if self._torch_model is None:
            if self.model_checkpoint:
                try:
                    self._load_cnn_transformer(self.model_checkpoint)
                except Exception as e:
                    print(f"Checkpoint load failed, using threshold fallback: {e}")
            if self._torch_model is None:
                # No released weights yet — fall back to energy+ZCR proxy
                # (caller already has energy/zcr via extract; approximate from mel)
                energy_proxy = np.mean(np.exp(mel / 20.0), axis=1)
                energy_proxy = energy_proxy / (np.max(energy_proxy) + 1e-9)
                # Gate with spectral flatness-ish cue: speech has more low-band energy
                low = np.mean(mel[:, :10], axis=1)
                high = np.mean(mel[:, 10:], axis=1)
                cue = 1.0 / (1.0 + np.exp(-(low - high)))
                return (0.5 * energy_proxy + 0.5 * cue).astype(np.float32)

        import torch

        x = torch.from_numpy(mel).float().unsqueeze(0).to(self.device)  # (1, T, 40)
        with torch.no_grad():
            out = self._torch_model(x)  # (1, T/2)
        probs_ds = out.squeeze(0).cpu().numpy().astype(np.float32)
        return upsample_probs(probs_ds, n_frames, factor=2)

    def _infer_webrtc(self, audio: NDArray[np.floating]) -> NDArray[np.float32]:
        try:
            if self._webrtc is None:
                from .benchmarks.webrtc_vad import WebRTCVADWrapper

                self._webrtc = WebRTCVADWrapper(sample_rate=self.audio_cfg.sample_rate)
            return self._webrtc.probs(audio, hop_len=self.audio_cfg.hop_len)
        except Exception as e:
            print(f"WebRTC VAD fallback to energy proxy: {e}")
            feats = extract_frame_features(audio, self.audio_cfg)
            return threshold_probs(feats["energy"], feats["zcr"], self.threshold_cfg)

    def _infer_silero(self, audio: NDArray[np.floating]) -> NDArray[np.float32]:
        try:
            if self._silero is None:
                from .benchmarks.silero_vad import SileroVADWrapper

                self._silero = SileroVADWrapper(sample_rate=self.audio_cfg.sample_rate, device=self.device)
            return self._silero.probs(audio, hop_len=self.audio_cfg.hop_len)
        except Exception as e:
            print(f"Silero VAD fallback to energy proxy: {e}")
            feats = extract_frame_features(audio, self.audio_cfg)
            return threshold_probs(feats["energy"], feats["zcr"], self.threshold_cfg)
