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

if [[ ! -d "$ROOT/data/speech/LibriSpeech" ]]; then
  echo "Downloading LibriSpeech train-clean-100…"
  wget -c https://www.openslr.org/resources/12/train-clean-100.tar.gz
  tar -xzf train-clean-100.tar.gz -C "$ROOT/data/speech"
fi

if [[ ! -d "$ROOT/data/noise/musan" ]]; then
  echo "Downloading MUSAN…"
  wget -c https://www.openslr.org/resources/17/musan.tar.gz
  tar -xzf musan.tar.gz -C "$ROOT/data/noise" musan/noise/ musan/music/
fi

if [[ ! -d "$ROOT/data/noise/ESC-50-master" ]]; then
  echo "Downloading ESC-50…"
  wget -c https://github.com/karolpiczak/ESC-50/archive/master.zip -O esc50.zip
  unzip -q esc50.zip -d "$ROOT/data/noise"
fi

if [[ ! -d "$ROOT/data/eval/LibriParty" ]] && [[ ! -d "$ROOT/data/eval" ]]; then
  echo "Downloading LibriParty…"
  wget -c "https://www.dropbox.com/s/ns63xdwmo1agj3r/LibriParty.tar.gz?dl=1" -O LibriParty.tar.gz || true
  if [[ -f LibriParty.tar.gz ]]; then
    tar -xzf LibriParty.tar.gz -C "$ROOT/data/eval" || true
  fi
fi

echo "Done. Drive tree:"
find "$ROOT" -maxdepth 3 -type d | head -n 50
