#!/usr/bin/env python3
"""Push best V2 checkpoint from Drive/local path to Hugging Face Hub."""

from __future__ import annotations

import argparse
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True, help="Path to best_cnn_transformer.pt")
    p.add_argument("--repo-id", required=True, help="e.g. username/vad-cnn-transformer")
    p.add_argument("--private", action="store_true")
    args = p.parse_args()

    from huggingface_hub import HfApi, create_repo

    path = Path(args.checkpoint)
    if not path.exists():
        raise SystemExit(f"Missing checkpoint: {path}")

    create_repo(args.repo_id, repo_type="model", private=args.private, exist_ok=True)
    api = HfApi()
    api.upload_file(
        path_or_fileobj=str(path),
        path_in_repo="best_cnn_transformer.pt",
        repo_id=args.repo_id,
        repo_type="model",
    )
    # Minimal model card
    card = f"""---
license: mit
tags:
  - audio
  - vad
  - voice-activity-detection
---

# VAD CNN+Transformer

Released weights for **vad-from-scratch**.

Load with:

```python
from huggingface_hub import hf_hub_download
path = hf_hub_download("{args.repo_id}", "best_cnn_transformer.pt")
```

Set Render env `VAD_HF_MODEL_ID={args.repo_id}` (or local Docker `-e`).
"""
    api.upload_file(
        path_or_fileobj=card.encode(),
        path_in_repo="README.md",
        repo_id=args.repo_id,
        repo_type="model",
    )
    print(f"Uploaded to https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
