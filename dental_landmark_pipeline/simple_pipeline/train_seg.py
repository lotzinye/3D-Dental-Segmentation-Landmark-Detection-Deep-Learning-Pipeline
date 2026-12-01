"""
train_seg.py  (Lean Edition)
----------------------------
Stage-1 segmentation training with AMP, torch.compile, and early stopping.

Key differences from the original train_seg.py
-----------------------------------------------
  • AMP FP16 (GradScaler + autocast)    → ~1.8× throughput for free
  • torch.compile()                     → +15–20% on PyTorch 2.0+
  • Early stopping (default patience=15)→ avoids wasted epochs
  • Cosine Annealing with Warm Restarts → better convergence
  • Default npoints: 10 000 → 6 000
  • Default batch:   2      → 4  (fits RTX 3050 with AMP; 12 on V100)

Usage (RTX 3050, 4 GB):
    python train_seg.py \
        --data-root   data/teeth3ds \
        --train-split splits/train.txt \
        --val-split   splits/val.txt \
        --epochs 100  --batch-size 4  --npoints 6000

Usage (TC1 V100) — see slurm/train_seg.sh

Resume:
    python train_seg.py [same args] --resume
"""

import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from datasets.seg_dataset import TeethSegDataset
from models.seg_model import PointNet2SegModel
from utils.losses import SegLoss
from utils.metrics import SegMetrics


# ---------------------------------------------------------------------------
# Args
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Train lean Stage-1 segmentation")
    p.add_argument("--data-root",    required=True)
    p.add_argument("--train-split",  default=None)
    p.add_argument("--val-split",    default=None)
    p.add_argument("--ckpt-dir",     default="checkpoints/seg")
    p.add_argument("--epochs",       type=int,   default=100)
    p.add_argument("--batch-size",   type=int,   default=4,
                   help="4 for RTX 3050 w/ AMP; 12 for V100")
    p.add_argument("--npoints",      type=int,   default=6_000)
    p.add_argument("--lr",           type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--num-workers",  type=int,   default=4)
    p.add_argument("--ce-weight",    type=float, default=1.0)
    p.add_argument("--dice-weight",  type=float, default=1.0)
    p.add_argument("--patience",     type=int,   default=15,
                   help="Early-stopping patience in epochs (0 = disabled)")
    p.add_argument("--t0",           type=int,   default=20,
                   help="CosineAnnealingWarmRestarts T_0")
    p.add_argument("--resume",       action="store_true")
    p.add_argument("--no-augment",   action="store_true")
    p.add_argument("--no-compile",   action="store_true",
                   help="Disable torch.compile (required for PyTorch < 2.0)")
    p.add_argument("--no-amp",       action="store_true",
                   help="Disable AMP FP16 (fallback to FP32)")
    p.add_argument("--sampling",     default="random", choices=["random", "fps"],
                   help="Point sampling: 'random' (fast, default) or 'fps' (slow, eval quality)")
    p.add_argument("--no-preload",   action="store_true",
                   help="Disable in-memory scan cache (use for low-RAM machines)")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def save_checkpoint(state, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)


def load_latest_checkpoint(ckpt_dir: Path):
    ckpts = sorted(ckpt_dir.glob("epoch_*.pt"))
    return ckpts[-1] if ckpts else None


class EarlyStopper:
    def __init__(self, patience: int, mode: str = "max"):
        self.patience = patience
        self.mode     = mode
        self.best     = float("-inf") if mode == "max" else float("inf")
        self.counter  = 0

    def step(self, value: float) -> bool:
        """Returns True if training should stop."""
        if self.patience == 0:
            return False
        improved = (value > self.best) if self.mode == "max" else (value < self.best)
        if improved:
            self.best    = value
            self.counter = 0
        else:
            self.counter += 1
        return self.counter >= self.patience


# ---------------------------------------------------------------------------
# Train / val epoch
# ---------------------------------------------------------------------------

def run_epoch(model, loader, criterion, optimizer, scaler, device, train: bool, use_amp: bool):
    model.train() if train else model.eval()
    metrics    = SegMetrics(num_classes=17)
    total_loss = 0.0

    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for xyz, normals, labels in loader:
            xyz     = xyz.to(device, non_blocking=True)
            normals = normals.to(device, non_blocking=True)
            labels  = labels.to(device, non_blocking=True)

            with torch.cuda.amp.autocast(enabled=use_amp):
                logits = model(xyz, normals)          # (B, 17, N)
                loss   = criterion(logits, labels)

            if train:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
                scaler.step(optimizer)
                scaler.update()

            total_loss += loss.item()
            preds = logits.detach().argmax(dim=1)
            metrics.update(preds, labels)

    avg_loss = total_loss / len(loader)
    m        = metrics.compute()
    return avg_loss, m


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args   = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (not args.no_amp) and device.type == "cuda"
    print(f"Device: {device}  |  AMP: {use_amp}")

    # ----------------------------------------------------------------
    # Datasets & loaders
    # ----------------------------------------------------------------
    train_ds = TeethSegDataset(
        root=args.data_root,
        split_file=args.train_split,
        npoints=args.npoints,
        augment=not args.no_augment,
        preload=not args.no_preload,
        sampling=args.sampling,
    )
    val_ds = TeethSegDataset(
        root=args.data_root,
        split_file=args.val_split,
        npoints=args.npoints,
        augment=False,
        preload=not args.no_preload,
        sampling=args.sampling,
    ) if args.val_split else None

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True, drop_last=True,
        persistent_workers=args.num_workers > 0,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
        persistent_workers=args.num_workers > 0,
    ) if val_ds else None

    print(f"Train: {len(train_ds)} scans  |  Val: {len(val_ds) if val_ds else 0} scans")

    # ----------------------------------------------------------------
    # Model
    # ----------------------------------------------------------------
    model = PointNet2SegModel(num_classes=17, in_channels=3, dropout=0.5).to(device)

    if not args.no_compile:
        try:
            model = torch.compile(model)
            print("torch.compile: enabled")
        except Exception as e:
            print(f"torch.compile: skipped ({e})")

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parameters: {n_params:,}")

    # ----------------------------------------------------------------
    # Loss / optimiser / scheduler / AMP scaler
    # ----------------------------------------------------------------
    criterion = SegLoss(
        num_classes=17, ce_weight=args.ce_weight, dice_weight=args.dice_weight
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=args.t0, T_mult=2, eta_min=1e-5
    )
    scaler    = torch.cuda.amp.GradScaler(enabled=use_amp)
    stopper   = EarlyStopper(patience=args.patience, mode="max")

    # ----------------------------------------------------------------
    # Resume
    # ----------------------------------------------------------------
    ckpt_dir    = Path(args.ckpt_dir)
    start_epoch = 1
    best_mIoU   = 0.0

    if args.resume:
        latest = load_latest_checkpoint(ckpt_dir)
        if latest:
            print(f"Resuming from {latest}")
            ckpt = torch.load(latest, map_location=device)
            # Handle compiled model state dict prefix
            state = ckpt["model"]
            try:
                model.load_state_dict(state)
            except RuntimeError:
                # Compiled model stores keys with "_orig_mod." prefix
                state = {k.replace("_orig_mod.", ""): v for k, v in state.items()}
                model.load_state_dict(state, strict=False)
            optimizer.load_state_dict(ckpt["optimizer"])
            scheduler.load_state_dict(ckpt["scheduler"])
            scaler.load_state_dict(ckpt.get("scaler", scaler.state_dict()))
            start_epoch          = ckpt["epoch"] + 1
            best_mIoU            = ckpt.get("best_mIoU", 0.0)
            stopper.best         = ckpt.get("stopper_best", stopper.best)
            stopper.counter      = ckpt.get("stopper_counter", 0)
        else:
            print("No checkpoint found — starting from scratch.")

    # ----------------------------------------------------------------
    # Training loop
    # ----------------------------------------------------------------
    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        tr_loss, tr_m = run_epoch(
            model, train_loader, criterion, optimizer, scaler, device,
            train=True, use_amp=use_amp,
        )
        scheduler.step(epoch)

        log = (
            f"[{epoch:3d}/{args.epochs}]  "
            f"train  loss={tr_loss:.4f}  mIoU={tr_m['mIoU']:.4f}  OA={tr_m['OA']:.4f}"
        )

        monitor_val = tr_m["mIoU"]
        if val_loader:
            va_loss, va_m = run_epoch(
                model, val_loader, criterion, optimizer, scaler, device,
                train=False, use_amp=use_amp,
            )
            log += (
                f"  |  val  loss={va_loss:.4f}  mIoU={va_m['mIoU']:.4f}  OA={va_m['OA']:.4f}"
            )
            monitor_val = va_m["mIoU"]

        elapsed = time.time() - t0
        lr_now  = optimizer.param_groups[0]["lr"]
        log += f"  lr={lr_now:.2e}  ({elapsed:.1f}s)"
        print(log, flush=True)

        # Save checkpoint
        is_best = monitor_val > best_mIoU
        best_mIoU = max(best_mIoU, monitor_val)

        state = {
            "epoch":          epoch,
            "model":          model.state_dict(),
            "optimizer":      optimizer.state_dict(),
            "scheduler":      scheduler.state_dict(),
            "scaler":         scaler.state_dict(),
            "best_mIoU":      best_mIoU,
            "stopper_best":   stopper.best,
            "stopper_counter":stopper.counter,
        }
        save_checkpoint(state, ckpt_dir / f"epoch_{epoch:04d}.pt")
        if is_best:
            save_checkpoint(state, ckpt_dir / "best.pt")
            print(f"  -> New best mIoU: {best_mIoU:.4f}")

        # Early stopping
        if stopper.step(monitor_val):
            print(f"Early stopping triggered after {args.patience} epochs without improvement.")
            break

    print(f"\nTraining complete.  Best mIoU: {best_mIoU:.4f}")
    print(f"Best checkpoint: {ckpt_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
