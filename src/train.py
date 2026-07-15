"""PyTorch Lightning training for CNN+Transformer VAD on Colab TPU v5e-1."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split

try:
    import pytorch_lightning as pl
    from pytorch_lightning.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
except ImportError:  # pragma: no cover
    import lightning as pl
    from lightning.pytorch.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint

from .dataset import DatasetConfig, VADDataset, collate_vad
from .features import AudioConfig, downsample_labels
from .model import CNNTransformerVAD


class VADLitModule(pl.LightningModule):
    def __init__(
        self,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        pos_weight: float = 1.5,
        model_kwargs: Optional[Dict[str, Any]] = None,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.model = CNNTransformerVAD(**(model_kwargs or {}))
        self.lr = lr
        self.weight_decay = weight_decay
        self.pos_weight = pos_weight

    def forward(self, mel: torch.Tensor, return_logits: bool = False):
        return self.model(mel, return_logits=return_logits)

    def _shared_step(self, batch, stage: str):
        mel = batch["mel"]
        labels = batch["labels"]
        lengths = batch["lengths"]

        logits = self.model(mel, return_logits=True)  # (B, T/2)
        # Downsample labels to T/2
        target = []
        for i in range(mel.size(0)):
            t = int(lengths[i].item())
            lab = labels[i, :t].detach().cpu().numpy()
            ds = downsample_labels(lab, factor=2)
            target.append(torch.from_numpy(ds))
        max_t = logits.size(1)
        target_t = torch.zeros(mel.size(0), max_t, device=logits.device)
        mask = torch.zeros(mel.size(0), max_t, device=logits.device)
        for i, ds in enumerate(target):
            n = min(len(ds), max_t)
            target_t[i, :n] = ds[:n].to(logits.device)
            mask[i, :n] = 1.0

        pos_w = torch.tensor([self.pos_weight], device=logits.device)
        loss_elem = F.binary_cross_entropy_with_logits(
            logits, target_t, pos_weight=pos_w, reduction="none"
        )
        loss = (loss_elem * mask).sum() / mask.sum().clamp_min(1.0)

        with torch.no_grad():
            preds = (torch.sigmoid(logits) > 0.5).float() * mask
            tp = (preds * target_t * mask).sum()
            fp = (preds * (1 - target_t) * mask).sum()
            fn = ((1 - preds) * target_t * mask).sum()
            precision = tp / (tp + fp + 1e-9)
            recall = tp / (tp + fn + 1e-9)
            f1 = 2 * precision * recall / (precision + recall + 1e-9)

        self.log(f"{stage}_loss", loss, prog_bar=True, sync_dist=True)
        self.log(f"{stage}_f1", f1, prog_bar=True, sync_dist=True)
        self.log(f"{stage}_precision", precision, sync_dist=True)
        self.log(f"{stage}_recall", recall, sync_dist=True)
        return loss

    def training_step(self, batch, batch_idx):
        return self._shared_step(batch, "train")

    def validation_step(self, batch, batch_idx):
        return self._shared_step(batch, "val")

    def configure_optimizers(self):
        opt = torch.optim.AdamW(self.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode="min", factor=0.5, patience=3
        )
        return {
            "optimizer": opt,
            "lr_scheduler": {
                "scheduler": sched,
                "monitor": "val_loss",
            },
        }


def build_dataloaders(
    data_cfg: DatasetConfig,
    batch_size: int = 32,
    num_workers: int = 2,
    val_fraction: float = 0.1,
):
    ds = VADDataset(data_cfg)
    n_val = max(1, int(len(ds) * val_fraction))
    n_train = len(ds) - n_val
    train_ds, val_ds = random_split(ds, [n_train, n_val], generator=torch.Generator().manual_seed(42))
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_vad,
        drop_last=len(train_ds) >= batch_size,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_vad,
    )
    return train_loader, val_loader


def maybe_trackio_logger(project: str = "vad-from-scratch", name: Optional[str] = None):
    """Return a Trackio / logger-compatible object if available."""
    try:
        import trackio

        # Trackio integrates as a lightweight experiment logger; fall back to CSV if API differs.
        if hasattr(trackio, "init"):
            trackio.init(project=project, name=name)
        return None  # Lightning CSV + manual trackio.log in callbacks if needed
    except Exception:
        return None


def train_main(args: argparse.Namespace) -> str:
    data_cfg = DatasetConfig(
        speech_dir=args.speech_dir,
        noise_dir=args.noise_dir,
        clip_duration=args.clip_duration,
        max_speech_files=args.max_speech_files,
        max_noise_files=args.max_noise_files,
    )
    train_loader, val_loader = build_dataloaders(
        data_cfg, batch_size=args.batch_size, num_workers=args.num_workers
    )

    module = VADLitModule(
        lr=args.lr,
        weight_decay=args.weight_decay,
        pos_weight=args.pos_weight,
    )

    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    callbacks = [
        ModelCheckpoint(
            dirpath=str(ckpt_dir),
            filename="vad-{epoch:02d}-{val_f1:.3f}",
            monitor="val_f1",
            mode="max",
            save_top_k=3,
            save_last=True,
            every_n_epochs=1,
        ),
        EarlyStopping(monitor="val_loss", patience=args.early_stopping_patience, mode="min"),
        LearningRateMonitor(logging_interval="epoch"),
    ]

    maybe_trackio_logger(project=args.trackio_project, name=args.run_name)

    accelerator = args.accelerator
    devices = args.devices
    trainer = pl.Trainer(
        max_epochs=args.max_epochs,
        accelerator=accelerator,
        devices=devices,
        callbacks=callbacks,
        gradient_clip_val=args.gradient_clip,
        log_every_n_steps=10,
        default_root_dir=str(ckpt_dir / "lightning_logs"),
        precision=args.precision,
    )
    trainer.fit(module, train_loader, val_loader)

    best = callbacks[0].best_model_path or str(ckpt_dir / "last.ckpt")
    # Also export raw state_dict for Space loading
    export_path = ckpt_dir / "best_cnn_transformer.pt"
    try:
        ckpt = torch.load(best, map_location="cpu", weights_only=False)
        state = ckpt.get("state_dict", ckpt)
        cleaned = {k.replace("model.", "", 1) if k.startswith("model.") else k: v for k, v in state.items()}
        # Keep only model weights
        model_state = {k: v for k, v in cleaned.items() if not k.startswith("criterion")}
        torch.save({"state_dict": model_state}, export_path)
    except Exception:
        torch.save({"state_dict": module.model.state_dict()}, export_path)

    try:
        import trackio

        if hasattr(trackio, "log"):
            trackio.log({"best_checkpoint": str(export_path)})
        if hasattr(trackio, "finish"):
            trackio.finish()
    except Exception:
        pass

    print(f"Exported: {export_path}")
    return str(export_path)


def parse_args():
    p = argparse.ArgumentParser(description="Train CNN+Transformer VAD")
    p.add_argument("--speech-dir", default="/content/drive/MyDrive/vad-from-scratch/data/speech")
    p.add_argument("--noise-dir", default="/content/drive/MyDrive/vad-from-scratch/data/noise")
    p.add_argument("--checkpoint-dir", default="/content/drive/MyDrive/vad-from-scratch/checkpoints")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--pos-weight", type=float, default=1.5)
    p.add_argument("--gradient-clip", type=float, default=1.0)
    p.add_argument("--early-stopping-patience", type=int, default=5)
    p.add_argument("--clip-duration", type=float, default=3.0)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--max-speech-files", type=int, default=None)
    p.add_argument("--max-noise-files", type=int, default=None)
    p.add_argument("--accelerator", default="tpu", help="tpu | gpu | cpu")
    p.add_argument("--devices", default=1)
    p.add_argument("--precision", default="32-true")
    p.add_argument("--trackio-project", default="vad-from-scratch")
    p.add_argument("--run-name", default=None)
    return p.parse_args()


if __name__ == "__main__":
    train_main(parse_args())
