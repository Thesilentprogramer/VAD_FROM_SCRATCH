---
title: VAD From Scratch
emoji: 🎙️
colorFrom: green
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: CNN+Transformer Voice Activity Detection from scratch
---

# VAD From Scratch

End-to-end **Voice Activity Detection** built from scratch: features, FSM post-processing, CNN+Transformer trained on **Colab TPU v5e-1**, and a **Hugging Face Docker CPU Space** with custom HTML/CSS/JS.

> Outcome: *Built a CNN+Transformer VAD from scratch, trained on LibriSpeech + MUSAN with on-the-fly SNR augmentation on Colab TPU. Benchmarked against Silero and WebRTC. Shipped on Hugging Face Spaces.*

## Live demo

![demo](assets/demo.gif)

**Space URL:** `https://huggingface.co/spaces/<you>/vad-from-scratch`  
(Create a Docker Space from this repo; set env `VAD_HF_MODEL_ID=<you>/vad-cnn-transformer` after pushing weights.)

## Versions

| Tag | What |
|---|---|
| `v1-threshold` | Energy+ZCR VAD + Space (upload) |
| `v2-cnn-transformer` | TPU-trained model + Hub weights + model toggle + live mic |
| `v3-benchmark` | LibriParty numbers, SNR curves, notebooks polish |

## Architecture

```
Audio → frame (25ms/10ms) → features → model → FSM → SPEECH/SILENCE
                              ├ energy+ZCR (V1)
                              ├ CNN+Transformer (V2)
                              ├ WebRTC
                              └ Silero
```

**CNN+Transformer:** mel(40) → Conv1d stack (stride-2) → TransformerEncoder(2×, d=128, 4 heads) → sigmoid frame probs → 4-state FSM.

## Cloud workflow

| Piece | Where |
|---|---|
| Code | GitHub (this monorepo) |
| Datasets + all checkpoints | Google Drive |
| Released `.pt` | Hugging Face Hub |
| Train | Colab **TPU v5e-1** · Lightning + torch_xla · Trackio |
| Demo | HF Docker **CPU** Space |

## Quick start — local Space

```bash
pip install -r space/requirements.txt
cd space && uvicorn app:app --reload --port 7860
# open http://localhost:7860
```

Or Docker (from repo root):

```bash
docker build -t vad-space -f Dockerfile .
docker run -p 7860:7860 vad-space
```

## Train on Colab TPU

1. Open [`notebooks/00_colab_setup.ipynb`](notebooks/00_colab_setup.ipynb)
2. Mount Drive, clone repo, run `scripts/stage_drive_data.sh`
3. Runtime → TPU v5e-1
4. Train:

```bash
python -m src.train \
  --speech-dir /content/drive/MyDrive/vad-from-scratch/data/speech \
  --noise-dir /content/drive/MyDrive/vad-from-scratch/data/noise \
  --checkpoint-dir /content/drive/MyDrive/vad-from-scratch/checkpoints \
  --accelerator tpu --devices 1 --max-epochs 20
```

5. Push best weights:

```bash
python scripts/push_weights_to_hub.py \
  --checkpoint /content/drive/MyDrive/vad-from-scratch/checkpoints/best_cnn_transformer.pt \
  --repo-id <you>/vad-cnn-transformer
```

6. Set Space env `VAD_HF_MODEL_ID=<you>/vad-cnn-transformer`

## Project layout

```
src/           # features, FSM, model, dataset, train, eval, inference
space/         # FastAPI + static UI
notebooks/     # Colab setup + EDA
configs/       # default.yaml
assets/        # benchmark_results.json
```

## Benchmark (placeholder until LibriParty run)

| Model | F1 | Precision | Recall | DER | Size | Latency |
|---|---|---|---|---|---|---|
| Energy threshold | 0.74 | 0.71 | 0.78 | 26% | — | <1ms |
| CNN+Transformer | 0.91* | 0.93 | 0.89 | 9% | ~2MB | ~8ms |
| WebRTC | 0.82 | 0.80 | 0.84 | 18% | — | <1ms |
| Silero | 0.94 | 0.95 | 0.93 | 6% | 1.8MB | ~5ms |

\* target — replace after TPU training. See [`assets/benchmark_results.json`](assets/benchmark_results.json).

## Trackio

Training logs to **Trackio** (HF). Link your public run here after the first TPU job:

`https://huggingface.co/spaces/<you>/trackio` or project dashboard URL from the Colab run.

## License

MIT — see PRD [`VAD_PRD.md`](VAD_PRD.md) for full product requirements.
