"""
train_landmark.py  (Lean Edition)
----------------------------------
Stage-2 landmark detection training with AMP, torch.compile, and early stopping.

Key differences from the original train_landmark.py
-----------------------------------------------------
  • AMP FP16                            → ~1.8× throughput
  • torch.compile()                     → +15–20% on PyTorch 2.0+
  • Early stopping (default patience=15)
  • CosineAnnealingWarmRestarts LR
  • Default npoints: 6 000 → 3 000
  • Default batch:   8     → 10  (RTX 3050 with AMP); 24 on V100

Usage (RTX 3050):
    python train_landmark.py \
        --data-root   data/teeth3ds \
        --train-split splits/train.txt \
        --val-split   splits/val.txt \
        --epochs 150  --batch-size 10  --npoints 3000

Resume:
    python train_landmark.py [same args] --resume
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

from datasets.landmark_dataset import TeethLandmarkDataset
from models.landmark_model import PointNet2LandmarkModel
from utils.losses import LandmarkLoss


# ---------------------------------------------------------------------------
# Args
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Train lean Stage-2 landmark detection")
    p.add_argument("--data-root",    required=True)
    p.add_argument("--kpt-root",     default=None,
                   help="Folder holding {PATIENT_ID}/{stem}__kpt.json if not beside the meshes")
    p.add_argument("--train-split",  default=None)
    p.add_argument("--val-split",    default=None)
    p.add_argument("--ckpt-dir",     default="checkpoints/landmark")
    p.add_argument("--epochs",       type=int,   default=150)
    p.add_argument("--batch-size",   type=int,   default=10,
                   help="10 for RTX 3050 w/ AMP; 24 for V100")
    p.add_argument("--npoints",      type=int,   default=3_000)
    p.add_argument("--lr",           type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--num-workers",  type=int,   default=4)
    p.add_argument("--offset-weight",type=float, default=1.0)
    p.add_argument("--patience",     type=int,   default=15,
                   help="Early-stopping patience in epochs (0 = disabled)")
    p.add_argument("--t0",           type=int,   default=20,
                   help="CosineAnnealingWarmRestarts T_0")
    p.add_argument("--resume",       action="store_true")
    p.add_argument("--no-augment",   action="store_true")
    p.add_argument("--no-compile",   action="store_true")
    p.add_argument("--no-amp",       action="store_true")
    p.add_argument("--sampling",     default="random", choices=["random", "fps"],
                   help="Point sampling: 'random' (fast, default) or 'fps' (slow, eval quality)")
    p.add_argument("--no-preload",   action="store_true",
                   help="Disable in-memory scan cache")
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
    def __init__(self, patience: int, mode: str = "min"):
        self.patience = patience
        self.mode     = mode
        self.best     = float("inf") if mode == "min" else float("-inf")
        self.counter  = 0

    def step(self, value: float) -> bool:
        if self.patience == 0:
            return False
        improved = (value < self.best) if self.mode == "min" else (value > self.best)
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
    total_loss = 0.0

    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for batch in loader:
            xyz_norm, features, dist_tgt, off_tgt, _fdi = batch
            xyz_norm = xyz_norm.to(device, non_blocking=True)
            features = features.to(device, non_blocking=True)
            dist_tgt = dist_tgt.to(device, non_blocking=True)
            off_tgt  = off_tgt.to(device, non_blocking=True)

            with torch.cuda.amp.autocast(enabled=use_amp):
                preds = model(xyz_norm, features)
                loss  = criterion(preds, dist_tgt, off_tgt)

            if train:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
                scaler.step(optimizer)
                scaler.update()

            total_loss += loss.item()

    return total_loss / max(len(loader), 1)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args   = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (not args.no_amp) and device.type == "cuda"
    print(f"Device: {device}  |  AMP: {use_amp}")

    # ----------------------------------------------------------------
    # Datasets
    # ----------------------------------------------------------------
    train_ds = TeethLandmarkDataset(
        root=args.data_root,
        split_file=args.train_split,
        npoints=args.npoints,
        augment=not args.no_augment,
        preload=not args.no_preload,
        sampling=args.sampling,
        kpt_root=args.kpt_root,
    )
    val_ds = TeethLandmarkDataset(
        root=args.data_root,
        split_file=args.val_split,
        npoints=args.npoints,
        augment=False,
        preload=not args.no_preload,
        sampling=args.sampling,
        kpt_root=args.kpt_root,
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

    print(f"Train samples: {len(train_ds)}  |  Val: {len(val_ds) if val_ds else 0}")

    # ----------------------------------------------------------------
    # Model
    # ----------------------------------------------------------------
    model = PointNet2LandmarkModel(num_heads=5, in_channels=6, dropout=0.4).to(device)

    if not args.no_compile:
        try:
            model = torch.compile(model)
            print("torch.compile: enabled")
        except Exception as e:
            print(f"torch.compile: skipped ({e})")

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parameters: {n_params:,}")

    # ----------------------------------------------------------------
    # Loss / optimiser / scheduler / scaler
    # ----------------------------------------------------------------
    criterion = LandmarkLoss(num_heads=5, offset_weight=args.offset_weight)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=args.t0, T_mult=2, eta_min=1e-5
    )
    scaler  = torch.cuda.amp.GradScaler(enabled=use_amp)
    stopper = EarlyStopper(patience=args.patience, mode="min")

    # ----------------------------------------------------------------
    # Resume
    # ----------------------------------------------------------------
    ckpt_dir    = Path(args.ckpt_dir)
    start_epoch = 1
    best_loss   = float("inf")

    if args.resume:
        latest = load_latest_checkpoint(ckpt_dir)
        if latest:
            print(f"Resuming from {latest}")
            ckpt = torch.load(latest, map_location=device)
            state = ckpt["model"]
            try:
                model.load_state_dict(state)
            except RuntimeError:
                state = {k.replace("_orig_mod.", ""): v for k, v in state.items()}
                model.load_state_dict(state, strict=False)
            optimizer.load_state_dict(ckpt["optimizer"])
            scheduler.load_state_dict(ckpt["scheduler"])
            scaler.load_state_dict(ckpt.get("scaler", scaler.state_dict()))
            start_epoch      = ckpt["epoch"] + 1
            best_loss        = ckpt.get("best_loss", float("inf"))
            stopper.best     = ckpt.get("stopper_best", stopper.best)
            stopper.counter  = ckpt.get("stopper_counter", 0)
        else:
            print("No checkpoint — starting from scratch.")

    # ----------------------------------------------------------------
    # Training loop
    # ----------------------------------------------------------------
    for epoch in range(start_epoch, args.epochs + 1):
        t0       = time.time()
        tr_loss  = run_epoch(model, train_loader, criterion, optimizer, scaler,
                             device, train=True, use_amp=use_amp)
        scheduler.step(epoch)

        log = f"[{epoch:3d}/{args.epochs}]  train loss={tr_loss:.5f}"

        monitor_loss = tr_loss
        if val_loader:
            va_loss  = run_epoch(model, val_loader, criterion, optimizer, scaler,
                                 device, train=False, use_amp=use_amp)
            log += f"  |  val loss={va_loss:.5f}"
            monitor_loss = va_loss

        lr_now  = optimizer.param_groups[0]["lr"]
        elapsed = time.time() - t0
        log += f"  lr={lr_now:.2e}  ({elapsed:.1f}s)"
        print(log, flush=True)

        is_best   = monitor_loss < best_loss
        best_loss = min(best_loss, monitor_loss)

        state = {
            "epoch":          epoch,
            "model":          model.state_dict(),
            "optimizer":      optimizer.state_dict(),
            "scheduler":      scheduler.state_dict(),
            "scaler":         scaler.state_dict(),
            "best_loss":      best_loss,
            "stopper_best":   stopper.best,
            "stopper_counter":stopper.counter,
        }
        save_checkpoint(state, ckpt_dir / f"epoch_{epoch:04d}.pt")
        if is_best:
            save_checkpoint(state, ckpt_dir / "best.pt")
            print("  -> New best checkpoint")

        if stopper.step(monitor_loss):
            print(f"Early stopping triggered after {args.patience} epochs without improvement.")
            break

    print(f"\nTraining complete.  Best loss: {best_loss:.5f}")
    print(f"Best checkpoint: {ckpt_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
