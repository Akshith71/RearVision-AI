"""Checkpoint saving/loading and config-driven RearVisionNet training loop."""

from __future__ import annotations

import argparse
import copy
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from core.config import load_yaml
from data_pipeline.converters import load_manifest
from data_pipeline.dataset import RearVisionDataset, rearvision_collate_fn
from models.rearvision_net import RearVisionNet
from training.losses import RearVisionLoss


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    total_epochs: int,
    warmup_epochs: int = 3,
    min_lr_ratio: float = 0.02,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear LR warmup followed by cosine decay down to `min_lr_ratio`."""
    warmup = max(0, min(warmup_epochs, total_epochs - 1))

    def lr_lambda(epoch: int) -> float:
        if warmup > 0 and epoch < warmup:
            return float(epoch + 1) / float(warmup)
        progress = (epoch - warmup) / float(max(total_epochs - warmup, 1))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


@torch.no_grad()
def update_batchnorm_stats(
    model: RearVisionNet,
    loader: DataLoader,
    device: torch.device,
) -> None:
    """Recompute exact cumulative BatchNorm2d running stats over `loader`."""
    saved_momenta: list[tuple[torch.nn.BatchNorm2d, float | None]] = []
    for module in model.modules():
        if isinstance(module, torch.nn.BatchNorm2d):
            saved_momenta.append((module, module.momentum))
            module.reset_running_stats()
            module.momentum = None

    was_training = model.training
    model.train()
    for batch in loader:
        images = batch["images"].to(device, non_blocking=True)
        _ = model(images)

    for module, orig_m in saved_momenta:
        module.momentum = orig_m
    model.train(was_training)


def save_checkpoint(
    path: str | Path,
    model: RearVisionNet,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    config: dict[str, Any],
    best_loss: float,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "epoch": epoch,
        "best_loss": best_loss,
        "config": config,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
    }
    if scheduler is not None:
        payload["scheduler_state_dict"] = scheduler.state_dict()
    torch.save(payload, out)
    return out


def load_checkpoint(
    path: str | Path,
    model: RearVisionNet,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    ckpt = torch.load(Path(path), map_location=map_location, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if scheduler is not None and "scheduler_state_dict" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    return ckpt


def train_one_epoch(
    model: RearVisionNet,
    loader: DataLoader,
    criterion: RearVisionLoss,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    use_amp: bool = False,
    max_grad_norm: float = 10.0,
    img_size: tuple[int, int] = (320, 320),
    scaler: torch.amp.GradScaler | None = None,
) -> dict[str, float]:
    model.train()
    totals = {"loss": 0.0, "box_loss": 0.0, "obj_loss": 0.0, "cls_loss": 0.0}
    steps = 0

    for batch in loader:
        images = batch["images"].to(device, non_blocking=True)
        class_masks = batch["class_masks"].to(device, non_blocking=True)
        boxes = batch["boxes"]
        labels = batch["labels"]

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            outputs = model(images)
            losses = criterion(outputs, boxes, labels, class_masks, img_size=img_size)
            loss = losses["loss"]

        if scaler is not None and use_amp:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()

        for k in totals:
            totals[k] += float(losses[k].item())
        steps += 1

    denom = max(steps, 1)
    return {k: v / denom for k, v in totals.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train RearVisionNet-S from scratch.")
    parser.add_argument("--config", type=str, default="configs/train_baseline.yaml")
    parser.add_argument("--resume", type=str, default=None)
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    set_seed(int(cfg.get("seed", 42)))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(cfg.get("amp", True)) and device.type == "cuda"
    img_sz = int(cfg.get("img_size", 320))
    num_classes = int(cfg.get("num_classes", 11))

    train_records = load_manifest(cfg["train_manifest"])
    train_ds = RearVisionDataset(
        train_records,
        num_classes=num_classes,
        image_size=(img_sz, img_sz),
        augment=bool(cfg.get("augment", True)),
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=int(cfg.get("batch_size", 64)),
        shuffle=True,
        num_workers=int(cfg.get("num_workers", 2)),
        collate_fn=rearvision_collate_fn,
        pin_memory=device.type == "cuda",
    )

    model = RearVisionNet(num_classes=num_classes, fpn_channels=int(cfg.get("fpn_channels", 96))).to(device)
    criterion = RearVisionLoss(num_classes=num_classes)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg.get("lr", 1e-3)),
        weight_decay=float(cfg.get("weight_decay", 5e-4)),
    )
    epochs = int(cfg.get("epochs", 100))
    scheduler = build_warmup_cosine_scheduler(
        optimizer,
        total_epochs=epochs,
        warmup_epochs=int(cfg.get("warmup_epochs", 3)),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None

    start_epoch = 0
    best_loss = float("inf")
    if args.resume:
        ckpt = load_checkpoint(args.resume, model, optimizer, scheduler, map_location=device)
        start_epoch = int(ckpt["epoch"]) + 1
        best_loss = float(ckpt.get("best_loss", best_loss))

    ckpt_dir = Path(cfg.get("checkpoint_dir", "checkpoints"))
    for epoch in range(start_epoch, epochs):
        stats = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            use_amp=use_amp,
            max_grad_norm=float(cfg.get("max_grad_norm", 10.0)),
            img_size=(img_sz, img_sz),
            scaler=scaler,
        )
        scheduler.step()
        print(
            f"Epoch {epoch + 1:03d}/{epochs} | "
            f"loss={stats['loss']:.4f} box={stats['box_loss']:.4f} "
            f"obj={stats['obj_loss']:.4f} cls={stats['cls_loss']:.4f}"
        )
        save_checkpoint(ckpt_dir / "last.pt", model, optimizer, epoch, copy.deepcopy(cfg), best_loss, scheduler)
        if stats["loss"] < best_loss:
            best_loss = stats["loss"]
            save_checkpoint(ckpt_dir / "best.pt", model, optimizer, epoch, copy.deepcopy(cfg), best_loss, scheduler)

    update_batchnorm_stats(model, train_loader, device)
    save_checkpoint(ckpt_dir / "last_bn_updated.pt", model, optimizer, epochs - 1, copy.deepcopy(cfg), best_loss, scheduler)


if __name__ == "__main__":
    main()
