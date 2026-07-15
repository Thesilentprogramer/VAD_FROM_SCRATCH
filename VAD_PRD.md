# Product Requirements Document
# Voice Activity Detection (VAD) — From Scratch

**Version:** 2.0  
**Author:** [Your Name]  
**Last Updated:** July 2026  
**Status:** Active Development  
**Repo:** github.com/[you]/vad-from-scratch  
**Live Demo:** https://huggingface.co/spaces/[you]/vad-from-scratch

---

## 1. Project Overview

### 1.1 What this is

A full end-to-end Voice Activity Detection system built from scratch — covering data assembly, feature engineering, model training (CNN + Transformer), post-processing, evaluation, and a live Hugging Face Docker Space demo with custom HTML/CSS/JS. The project is structured in three deployable versions so progress is always visible on GitHub and Hugging Face.

### 1.2 Why this project

- Demonstrates ML/DL skills: data pipeline, model architecture, TPU training loop, evaluation
- Demonstrates data analysis: feature extraction, EDA, augmentation strategy, benchmark comparisons
- Demonstrates GenAI awareness: comparison against Silero (pretrained LLM-era model) and WebRTC
- Produces a live deployable app with a permanent Hugging Face Space URL for the resume

### 1.3 Outcome statement

> "Built a CNN+Transformer VAD model from scratch, trained on 100h LibriSpeech + MUSAN with on-the-fly SNR augmentation on Colab TPU v5e-1. Achieved F1 0.91 on LibriParty test set. Benchmarked against Silero VAD and WebRTC VAD. Shipped a live Hugging Face Docker Space with custom UI, real-time waveform, per-stage pipeline visualization, and model toggle."

### 1.4 Cloud workflow (locked)

| Layer | Choice |
|---|---|
| Code | GitHub monorepo (`src/` + `space/`) |
| Data + all checkpoints | Google Drive |
| Released V2 weights | Hugging Face Hub (Space cold start) |
| Training compute | Google Colab TPU v5e-1 |
| Training stack | PyTorch Lightning + torch_xla |
| Experiment tracking | Trackio (HF) |
| Demo | HF Docker **CPU** Space — FastAPI + HTML/CSS/JS |
| Not used | Streamlit / Streamlit Cloud / ZeroGPU |

---

## 2. Version Roadmap

| Version | Goal | Deployed? | Timeline |
|---|---|---|---|
| V1 | Threshold VAD + feature pipeline + HF Docker Space (upload-only) | Yes — HF Spaces | Weekend Day 1 |
| V2 | Train CNN+Transformer on TPU; model toggle + live mic; Hub weights | Yes — update same Space | Weekend Day 2 |
| V3 | Benchmark vs Silero + WebRTC, noise robustness, polish README | Yes — same Space | Week after |

---

## 3. Datasets

### 3.1 Training data (Drive-staged in V2 — not required for V1)

#### Speech — positive class (label = 1)

| Dataset | Size | Purpose | Download |
|---|---|---|---|
| LibriSpeech `train-clean-100` | 6.3 GB | Clean read speech, 16kHz, 100h, 251 speakers | openslr.org/12 |
| LibriSpeech `train-other-500` | 30 GB | Noisier, diverse accents — add in V3 only | openslr.org/12 |

Start with `train-clean-100` only. Adding `train-other-500` in V3 gives a "what improved performance" story.

#### Noise — negative class (label = 0)

| Dataset | Size | Purpose | Download |
|---|---|---|---|
| MUSAN `noise` subfolder | 1.4 GB | HVAC, static, technical noise — 930 clips | openslr.org/17 |
| MUSAN `music` subfolder | 4.2 GB | Music as hard negative (fools energy-threshold VADs) | openslr.org/17 |
| ESC-50 | 600 MB | 50 environmental sound classes, 2000 clips × 5s | github.com/karolpiczak/ESC-50 |

Download MUSAN with `--include "noise/*" "music/*"` to skip the speech subfolder.

#### Mixed — generated on the fly

Generated in `VADDataset.__getitem__()` by mixing speech + noise at random SNR:

- `pure_speech` — LibriSpeech clip only, all labels = 1
- `pure_noise` — MUSAN/ESC-50 clip only, all labels = 0
- `mixed` — speech + noise at random SNR, labels = 1 throughout
- `transition` — first half noise, second half speech (onset)
- `transition_reverse` — speech then noise (offset + hangover)

### 3.2 Evaluation data (never train on this)

| Dataset | Size | Purpose | Download |
|---|---|---|---|
| LibriParty `test` split | ~300 MB | Purpose-built VAD benchmark, pre-labeled JSON | Dropbox link (see setup) |
| AVA-Speech (200 clips/class) | ~2 GB | Real-world movie audio — V3 stretch | github.com/rafaelgreca/ava-speech-downloader |

### 3.3 Download commands (run once on Colab → copy to Drive)

```bash
# LibriSpeech
wget https://www.openslr.org/resources/12/train-clean-100.tar.gz
tar -xzf train-clean-100.tar.gz

# MUSAN (noise + music only)
wget https://www.openslr.org/resources/17/musan.tar.gz
tar -xzf musan.tar.gz musan/noise/ musan/music/

# ESC-50
wget https://github.com/karolpiczak/ESC-50/archive/master.zip
unzip master.zip

# LibriParty (eval only)
wget "https://www.dropbox.com/s/ns63xdwmo1agj3r/LibriParty.tar.gz?dl=1" -O LibriParty.tar.gz
tar -xzf LibriParty.tar.gz
```

Drive layout:

```
Drive/vad-from-scratch/
├── data/speech/          # LibriSpeech
├── data/noise/           # MUSAN noise+music, ESC-50
├── data/eval/            # LibriParty
└── checkpoints/          # all training .pt files
```

---

## 4. Project Structure

```
vad-from-scratch/
│
├── src/
│   ├── features.py              # mel, energy, ZCR, framing with Hann
│   ├── postprocess.py           # RobustVAD FSM (4-state machine)
│   ├── model.py                 # CNN + Transformer architecture
│   ├── dataset.py               # VADDataset — SNR mix / transitions (V2)
│   ├── train.py                 # PyTorch Lightning + torch_xla (TPU)
│   ├── evaluate.py              # F1, DER, ROC, SNR sweeps
│   ├── vad_inference.py         # unified inference for Space
│   └── benchmarks/
│       ├── webrtc_vad.py
│       └── silero_vad.py
│
├── space/
│   ├── Dockerfile               # HF Docker Space (CPU)
│   ├── app.py                   # FastAPI entrypoint
│   ├── requirements.txt
│   └── static/                  # HTML / CSS / JS UI
│       ├── index.html
│       ├── style.css
│       └── app.js
│
├── notebooks/
│   ├── 00_colab_setup.ipynb     # Drive mount, clone, data staging
│   ├── 01_eda.ipynb
│   ├── 02_training_analysis.ipynb
│   └── 03_error_analysis.ipynb
│
├── configs/
│   └── default.yaml
├── assets/
│   └── benchmark_results.json   # static metrics for Space benchmark tab
├── requirements.txt
├── VAD_PRD.md
└── README.md
```

---

## 5. Feature Engineering

### 5.1 Audio preprocessing (always apply)

- Resample to 16000 Hz mono
- Normalize: `audio = audio / (np.max(np.abs(audio)) + 1e-9)`
- Frame: 25ms window (400 samples), 10ms hop (160 samples)
- Apply Hann window per frame before feature extraction

### 5.2 Features per frame

| Feature | Dims | Why |
|---|---|---|
| Log mel filterbank | 40 | Primary CNN+Transformer input |
| MFCC (1–13) | 13 | Compact speech representation |
| Delta / delta-delta MFCC | 13+13 | Dynamics |
| Short-time energy | 1 | Simplest speech/silence cue |
| Zero-crossing rate | 1 | Voiced/unvoiced vs silence |

**Primary model input:** log mel (40).  
**Threshold VAD (V1):** energy + ZCR only.

### 5.3 Augmentation (training time)

| Augmentation | Range | Purpose |
|---|---|---|
| SNR mixing | 0–20 dB | Core robustness |
| Time shift | ±200ms | Frame-position robustness |
| Gain jitter | ±6 dB | Mic level variation |
| Additive white noise | SNR 30–40 dB | Light hiss |
| Room impulse response | OpenRIR | V3 only |

Do **not** apply SpecAugment — hurts VAD energy cues.

---

## 6. Model Architecture

### 6.1 V1 — threshold VAD

```
frame → [energy, ZCR] → threshold rules → raw label → FSM → output
```

Default: `energy > 0.005 AND zcr < 0.3` → speech.

### 6.2 V2 — CNN + Transformer (TPU-friendly)

```
Input: (batch, T, 40)                    # T frames of 40-dim log mel
  ↓
Conv1d(40→64, k=3) + BN + ReLU + Dropout(0.1)
Conv1d(64→128, k=3, stride=2) + BN + ReLU   # halves time
Conv1d(128→128, k=3) + BN + ReLU + Dropout(0.1)
  ↓
Permute → (batch, T/2, 128)
  ↓
TransformerEncoder(d_model=128, nhead=4, num_layers=2, dim_ff=256, dropout=0.2)
  ↓
Linear(128→64) + ReLU + Dropout(0.2)
Linear(64→1) + Sigmoid
  ↓
Output: (batch, T/2)                     # speech probability per (downsampled) frame
  ↓ upsample / align to original hop → FSM → binary labels
```

**Total parameters:** ~1–2M — CPU-friendly for HF Space.

### 6.3 Post-processing FSM

States: `SILENCE → ONSET_BUFFER → SPEECH → OFFSET_HANGOVER`

- `SILENCE → ONSET_BUFFER`: prob > onset_threshold
- `ONSET_BUFFER → SPEECH`: sustained for `onset_frames`
- `ONSET_BUFFER → SILENCE`: blip suppressed
- `SPEECH → OFFSET_HANGOVER`: prob < offset_threshold
- `OFFSET_HANGOVER → SILENCE`: hangover_frames of silence
- `OFFSET_HANGOVER → SPEECH`: speech resumes

Expose onset, offset, hangover as UI sliders in the Space.

---

## 7. Hyperparameters

### 7.1 Audio / framing

| Parameter | Value |
|---|---|
| `sample_rate` | 16000 |
| `frame_len` | 400 (25ms) |
| `hop_len` | 160 (10ms) |
| `n_mels` | 40 |
| `n_mfcc` | 13 |
| `clip_duration` | 3s |

### 7.2 Model

| Parameter | Value |
|---|---|
| `cnn_channels` | [64, 128, 128] |
| `cnn_kernel` | 3 |
| `cnn_stride` | [1, 2, 1] |
| `d_model` | 128 |
| `nhead` | 4 |
| `transformer_layers` | 2 |
| `dim_feedforward` | 256 |
| `dropout` | 0.2 |
| `fc_hidden` | 64 |

### 7.3 Training (Colab TPU v5e-1)

| Parameter | Value |
|---|---|
| `batch_size` | 32 |
| `learning_rate` | 1e-3 |
| `lr_scheduler` | ReduceLROnPlateau (patience=3, factor=0.5) |
| `optimizer` | AdamW |
| `weight_decay` | 1e-4 |
| `max_epochs` | 20 |
| `early_stopping_patience` | 5 |
| `pos_weight` | 1.5 |
| `gradient_clip` | 1.0 |
| `accelerator` | `tpu` via Lightning + torch_xla |

### 7.4 Dataset / augmentation

| Parameter | Value |
|---|---|
| `snr_min` / `snr_max` | 0 / 20 dB |
| `mix_probability` | 0.6 |
| `transition_probability` | 0.2 |
| `clips_per_file` | 5 |
| `gain_jitter_db` | 6 |

### 7.5 FSM defaults

| Parameter | Default |
|---|---|
| `onset_threshold` | 0.5 |
| `offset_threshold` | 0.35 |
| `onset_frames` | 3 |
| `hangover_frames` | 10 |
| `min_speech_frames` | 5 |

---

## 8. Evaluation Metrics

### 8.1 Primary

| Metric | Target |
|---|---|
| F1 | > 0.90 |
| Precision | > 0.90 |
| Recall | > 0.88 |
| DER | < 10% |
| AUC-ROC | > 0.95 |

### 8.2 Secondary

F1 at SNR 0/5/10/20 dB, onset/offset latency, inference ms/frame, model size MB.

### 8.3 Benchmark table (V3)

| Model | F1 | Precision | Recall | DER | Size | Latency |
|---|---|---|---|---|---|---|
| Energy threshold (V1) | ~0.74 | ~0.71 | ~0.78 | ~26% | — | <1ms |
| CNN+Transformer (V2) | target 0.91 | 0.93 | 0.89 | 9% | ~2MB | ~8ms |
| WebRTC VAD | ~0.82 | ~0.80 | ~0.84 | ~18% | — | <1ms |
| Silero VAD | ~0.94 | ~0.95 | ~0.93 | ~6% | 1.8MB | ~5ms |

---

## 9. Hugging Face Space Requirements

### 9.1 Runtime

- Docker Space, **CPU** hardware
- FastAPI serves `static/` and `/api/*`
- Released CNN+Transformer weights loaded from Hub on cold start
- Drive is **not** used at Space runtime (Hub only for release weights)

### 9.2 UI (custom HTML/CSS/JS)

**Controls:**
- Model selector: Energy threshold / CNN+Transformer / WebRTC / Silero
- Input: Upload (V1); Upload + Live mic (V2+)
- FSM sliders: onset, offset, hangover
- Pipeline stages toggle
- Tabs: Live / Analysis / Benchmark

**Live view:**
- Waveform + speech probability chart
- SPEECH / SILENCE banner
- Pipeline stage boxes (raw → frame → features → model → FSM → output)

**Analysis (upload):** full waveform with VAD regions, mel heatmap, segment table, summary stats

**Benchmark:** static table + F1 vs SNR from `assets/benchmark_results.json`

### 9.3 Non-functional

- Cold start < 30s (Hub weight download)
- Responsive mobile layout
- Inference must not freeze UI (async fetch / chunked mic)

---

## 10. Work items (priority)

### P0 — V1

- [x] `features.py`, `postprocess.py`, threshold path in `vad_inference.py`
- [x] `space/` FastAPI + static UI (upload-only)
- [x] Dockerfile for HF CPU Space
- [x] README with Space placeholder URL

### P1 — V2

- [x] `dataset.py`, `model.py` (CNN+Transformer), `train.py` (Lightning + TPU)
- [x] Trackio logging; Drive checkpoints; Hub release script
- [x] WebRTC + Silero wrappers; full model toggle
- [x] Live mic (Web Audio → chunked API)

### P2 — V3

- [x] `evaluate.py` + benchmark runner + SNR sweeps
- [x] `assets/benchmark_results.json` + Space benchmark tab
- [x] EDA / training notebooks, README polish, version tags documented

### P3 — nice to have

- [ ] ONNX export
- [ ] Streaming vs offline toggle
- [ ] AVA-Speech / train-other-500
- [ ] Confidence calibration

---

## 11. Tech Stack

| Layer | Tool |
|---|---|
| Language | Python 3.10 |
| DL | PyTorch 2.x |
| Training | Lightning + torch_xla (Colab TPU v5e-1) |
| Tracking | Trackio |
| Audio | librosa, torchaudio, soundfile |
| App | FastAPI + uvicorn + custom HTML/CSS/JS |
| Benchmarks | webrtcvad, Silero (torch.hub) |
| Eval | scikit-learn |
| Hosting | HF Docker CPU Space |
| Storage | Google Drive (data + ckpts); Hub (release weights) |

---

## 12. Git conventions

```
feat: add CNN+Transformer model architecture
feat: implement RobustVAD FSM postprocessor
feat: add LibriSpeech + MUSAN dataset loader
train: run epoch 1-10 on TPU v5e-1
eval: F1 0.91 on LibriParty test set
deploy: add HF Docker Space
docs: add benchmark table and Space URL to README
```

Branches / tags:

```
main
dev
v1-threshold
v2-cnn-transformer
v3-benchmark
```

---

## 13. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Colab TPU session dies | Checkpoint every epoch to Drive |
| LibriSpeech slow download | Pre-stage on Drive once |
| torch_xla / Transformer quirks | Fixed shapes, pad batches; no BiLSTM |
| Space cold start slow | Small Hub checkpoint; CPU-only deps |
| Mic permission / browser issues | Upload-first path always works |
| F1 < 0.85 | More transitions, tune `pos_weight` |

---

## 14. Definition of Done

### V1
- HF Docker Space with permanent URL
- File upload → waveform + decision + pipeline stages
- README with setup + Space link

### V2
- CNN+Transformer trained ≥15 epochs on Colab TPU v5e-1
- F1 ≥ 0.88 on LibriParty
- Trackio run linked in README
- Model toggle (threshold / yours / WebRTC / Silero) + live mic
- Best weights on Hub; Drive holds full checkpoint history

### V3
- Benchmark table with real numbers for all four models
- F1 vs SNR in Space benchmark tab
- EDA notebook + demo GIF in README
- Space URL ready for resume

---

*Living document — update benchmark numbers after each eval run.*
