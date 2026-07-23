#!/usr/bin/env bash
# Stage datasets onto Google Drive from a Colab/Linux shell.
# Usage (after Drive mount at /content/drive):
#   bash scripts/stage_drive_data.sh /content/drive/MyDrive/vad-from-scratch

set -euo pipefail
ROOT="${1:-/content/drive/MyDrive/vad-from-scratch}"
mkdir -p "$ROOT/data/speech" "$ROOT/data/noise" "$ROOT/data/eval" "$ROOT/checkpoints"
TMP="${TMPDIR:-/tmp}/vad_stage"
mkdir -p "$TMP"
cd "$TMP"

download() {
  local url="$1" out="$2"
  if command -v wget >/dev/null 2>&1; then
    wget -c "$url" -O "$out"
  else
    curl -L --retry 3 -C - -o "$out" "$url"
  fi
}

if [[ ! -d "$ROOT/data/speech/LibriSpeech" ]]; then
  echo "Downloading LibriSpeech train-clean-100…"
  download https://www.openslr.org/resources/12/train-clean-100.tar.gz train-clean-100.tar.gz
  tar -xzf train-clean-100.tar.gz -C "$ROOT/data/speech"
fi

if [[ ! -d "$ROOT/data/noise/musan" ]]; then
  echo "Downloading MUSAN…"
  download https://www.openslr.org/resources/17/musan.tar.gz musan.tar.gz
  tar -xzf musan.tar.gz -C "$ROOT/data/noise" musan/noise/ musan/music/
fi

if [[ ! -d "$ROOT/data/noise/ESC-50-master" ]]; then
  echo "Downloading ESC-50…"
  download https://github.com/karolpiczak/ESC-50/archive/master.zip esc50.zip
  unzip -q esc50.zip -d "$ROOT/data/noise"
fi

# LibriParty is optional (V3 eval); skip quietly if Dropbox link fails
if [[ ! -d "$ROOT/data/eval/LibriParty" ]]; then
  echo "Downloading LibriParty (optional)…"
  download "https://www.dropbox.com/s/ns63xdwmo1agj3r/LibriParty.tar.gz?dl=1" LibriParty.tar.gz || true
  if [[ -f LibriParty.tar.gz ]]; then
    mkdir -p "$ROOT/data/eval"
    tar -xzf LibriParty.tar.gz -C "$ROOT/data/eval" || true
  fi
fi

echo "Done. Drive tree:"
find "$ROOT" -maxdepth 3 -type d | head -n 50
