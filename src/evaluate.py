"""Evaluation metrics and benchmark runner."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .vad_inference import VADEngine


def detection_error_rate(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = y_true.astype(int)
    y_pred = y_pred.astype(int)
    n_speech = max(1, int((y_true == 1).sum()))
    n_nonspeech = max(1, int((y_true == 0).sum()))
    false_alarm = ((y_pred == 1) & (y_true == 0)).sum() / n_nonspeech
    miss = ((y_pred == 0) & (y_true == 1)).sum() / n_speech
    return float(false_alarm + miss)


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    y_pred = (y_prob >= threshold).astype(int)
    out = {
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "der": detection_error_rate(y_true, y_pred),
    }
    try:
        out["auc"] = float(roc_auc_score(y_true, y_prob))
    except ValueError:
        out["auc"] = float("nan")
    return out


def evaluate_engine_on_arrays(
    engine: VADEngine,
    waveforms: List[np.ndarray],
    label_lists: List[np.ndarray],
    model_name: str,
) -> Dict[str, float]:
    all_true = []
    all_prob = []
    for wav, labs in zip(waveforms, label_lists):
        result = engine.infer(wav, model_name=model_name)
        probs = np.asarray(result["probs"], dtype=float)
        n = min(len(probs), len(labs))
        all_true.append(labs[:n])
        all_prob.append(probs[:n])
    y_true = np.concatenate(all_true) if all_true else np.zeros(0)
    y_prob = np.concatenate(all_prob) if all_prob else np.zeros(0)
    return compute_metrics(y_true, y_prob)


def snr_sweep(
    engine: VADEngine,
    speech_wavs: List[np.ndarray],
    noise_wavs: List[np.ndarray],
    model_name: str,
    snrs=(0, 5, 10, 20),
) -> Dict[str, float]:
    from .dataset import mix_at_snr as mix_fn

    results = {}
    for snr in snrs:
        waves = []
        labels = []
        for i, speech in enumerate(speech_wavs):
            noise = noise_wavs[i % len(noise_wavs)]
            mixed = mix_fn(speech, noise, float(snr))
            # Approximate labels: treat whole clip as speech for mixed condition
            n_frames = max(1, 1 + (len(mixed) - 400) // 160)
            labs = np.ones(n_frames, dtype=np.float32)
            waves.append(mixed)
            labels.append(labs)
        metrics = evaluate_engine_on_arrays(engine, waves, labels, model_name)
        results[str(snr)] = metrics["f1"]
    return results


def run_full_benchmark(
    models: Optional[List[str]] = None,
    checkpoint: Optional[str] = None,
    output: str = "assets/benchmark_results.json",
) -> Dict:
    models = models or ["threshold", "cnn_transformer", "webrtc", "silero"]
    engine = VADEngine(model_checkpoint=checkpoint)

    # Synthetic demo benchmark so the Space ships with numbers before Colab eval
    rng = np.random.default_rng(0)
    t = np.linspace(0, 3.0, 16000 * 3, endpoint=False)
    speech = (0.3 * np.sin(2 * np.pi * 160 * t) * ((t % 1.0) < 0.55)).astype(np.float32)
    noise = (0.05 * rng.standard_normal(len(t))).astype(np.float32)

    table = []
    f1_vs_snr = {}
    for name in models:
        try:
            n_frames = max(1, 1 + (len(speech) - 400) // 160)
            labs = ((np.arange(n_frames) * 0.01) % 1.0 < 0.55).astype(np.float32)
            metrics = evaluate_engine_on_arrays(engine, [speech], [labs], name)
            snr_f1 = snr_sweep(engine, [speech], [noise], name)
            row = {
                "model": name,
                "f1": round(metrics["f1"], 3),
                "precision": round(metrics["precision"], 3),
                "recall": round(metrics["recall"], 3),
                "der": round(metrics["der"], 3),
                "auc": round(metrics["auc"], 3) if metrics["auc"] == metrics["auc"] else None,
                "size_mb": {"threshold": 0, "cnn_transformer": 2.0, "webrtc": 0, "silero": 1.8}.get(name),
                "latency_ms": {"threshold": 0.5, "cnn_transformer": 8, "webrtc": 0.8, "silero": 5}.get(name),
                "note": "placeholder — replace with LibriParty Colab numbers",
            }
            table.append(row)
            f1_vs_snr[name] = snr_f1
        except Exception as e:
            table.append({"model": name, "error": str(e)})

    payload = {
        "benchmark_table": table,
        "f1_vs_snr": f1_vs_snr,
        "dataset": "synthetic_placeholder",
    }
    out_path = Path(output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"Wrote {out_path}")
    return payload


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--output", default="assets/benchmark_results.json")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_full_benchmark(checkpoint=args.checkpoint, output=args.output)
