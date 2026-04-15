"""
Training script for FusionYOLOv11 — dual-stream RGB-Thermal object detection.

Usage:
    python scripts/train_fusion.py \\
        --data data/full_combined_yolo11.yaml \\
        --epochs 100 \\
        --batch 4 \\
        --imgsz 640 \\
        --drive_dir /content/drive/MyDrive/sggf_checkpoints/fusion \\
        --name fusion_v1

Checkpoints are saved to:
    <drive_dir>/<name>/  (if --drive_dir is specified)
    checkpoints/<name>/  (always saved locally as a fallback)
"""

import os
import sys
import argparse
import math
import json
import time
import shutil

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR

import numpy as np
from tqdm import tqdm

# ── Path setup ──────────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR   = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, ROOT_DIR)

from models.fusion_yolov11 import FusionYOLOv11
from utils.paired_dataset import PairedRGBThermalDataset, collate_fn_paired, build_datasets_from_yaml
from utils.metrics import calculate_ap50, calculate_map


# ────────────────────────────────────────────────────────────────────────────
# Argument parsing
# ────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description='Train FusionYOLOv11 dual-stream RGB-Thermal detector')

    # Data
    p.add_argument('--data',    type=str, default='data/full_combined_yolo11.yaml',
                   help='Path to YAML dataset config (relative to sggf_net/ or absolute)')
    p.add_argument('--imgsz',  type=int, default=640,  help='Input image size (square)')

    # Training
    p.add_argument('--epochs',  type=int, default=100, help='Number of training epochs')
    p.add_argument('--batch',   type=int, default=4,   help='Batch size per GPU')
    p.add_argument('--workers', type=int, default=4,   help='DataLoader worker threads')
    p.add_argument('--lr',      type=float, default=1e-4, help='Base learning rate')
    p.add_argument('--wd',      type=float, default=1e-4, help='AdamW weight decay')
    p.add_argument('--grad_clip', type=float, default=1.0, help='Gradient clipping max norm (0=off)')
    p.add_argument('--amp',     action='store_true', help='Enable AMP (float16) on CUDA')

    # Model
    p.add_argument('--nc',      type=int, default=2,   help='Number of classes')
    p.add_argument('--backbone', type=str, default='resnet50', choices=['resnet50', 'resnet101'],
                   help='Backbone architecture')
    p.add_argument('--pretrained', action='store_true', default=True,
                   help='Use ImageNet-pretrained backbone (default: True)')
    p.add_argument('--no_pretrained', dest='pretrained', action='store_false')

    # Checkpointing
    p.add_argument('--drive_dir', type=str, default='',
                   help='Google Drive directory for checkpoint saving')
    p.add_argument('--name',    type=str, default='fusion_run',
                   help='Experiment name (subdirectory under drive_dir/checkpoints)')
    p.add_argument('--resume',  type=str, default='',
                   help='Path to checkpoint to resume from')
    p.add_argument('--save_period', type=int, default=5,
                   help='Save checkpoint every N epochs (in addition to best/last)')

    # Evaluation
    p.add_argument('--val_period', type=int, default=5,
                   help='Run validation every N epochs')
    p.add_argument('--conf',    type=float, default=0.25, help='Confidence threshold for mAP eval')
    p.add_argument('--nms',     type=float, default=0.5,  help='NMS IoU threshold for mAP eval')

    return p.parse_args()


# ────────────────────────────────────────────────────────────────────────────
# Utilities
# ────────────────────────────────────────────────────────────────────────────

def get_device():
    if torch.cuda.is_available():
        dev = torch.device('cuda')
        print(f'[device] CUDA — {torch.cuda.get_device_name(0)}')
    elif torch.backends.mps.is_available():
        dev = torch.device('mps')
        print('[device] Apple MPS')
    else:
        dev = torch.device('cpu')
        print('[device] CPU')
    return dev


def resolve_path(path, base=ROOT_DIR):
    """Make an absolute path from a possibly relative one."""
    if os.path.isabs(path):
        return path
    return os.path.abspath(os.path.join(base, path))


def make_checkpoint_dirs(args):
    """Return (local_dir, drive_dir_or_None)."""
    local_dir = os.path.join(ROOT_DIR, 'checkpoints', args.name)
    os.makedirs(local_dir, exist_ok=True)

    drive_dir = None
    if args.drive_dir:
        drive_dir = os.path.join(args.drive_dir, args.name)
        try:
            os.makedirs(drive_dir, exist_ok=True)
        except OSError as e:
            print(f'[warn] Could not create drive dir {drive_dir}: {e}')
            drive_dir = None

    return local_dir, drive_dir


def save_checkpoint(state, local_dir, drive_dir, filename):
    local_path = os.path.join(local_dir, filename)
    torch.save(state, local_path)
    if drive_dir:
        drive_path = os.path.join(drive_dir, filename)
        try:
            shutil.copy2(local_path, drive_path)
        except Exception as e:
            print(f'[warn] Drive copy failed: {e}')
    return local_path


def load_checkpoint(path, model, optimizer=None, scheduler=None):
    """Load checkpoint. Returns (start_epoch, best_map)."""
    print(f'[resume] Loading checkpoint: {path}')
    ckpt = torch.load(path, map_location='cpu', weights_only=False)

    # Support both bare state_dicts and full checkpoint dicts
    if 'model_state_dict' in ckpt:
        missing, unexpected = model.load_state_dict(ckpt['model_state_dict'], strict=False)
    else:
        missing, unexpected = model.load_state_dict(ckpt, strict=False)

    if missing:
        print(f'  [warn] Missing keys ({len(missing)}): {missing[:5]}...')
    if unexpected:
        print(f'  [warn] Unexpected keys ({len(unexpected)}): {unexpected[:5]}...')

    start_epoch = ckpt.get('epoch', 0) + 1
    best_map    = ckpt.get('best_map', 0.0)

    if optimizer is not None and 'optimizer_state_dict' in ckpt:
        try:
            optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        except Exception as e:
            print(f'  [warn] Could not restore optimizer state: {e}')

    if scheduler is not None and 'scheduler_state_dict' in ckpt:
        try:
            scheduler.load_state_dict(ckpt['scheduler_state_dict'])
        except Exception as e:
            print(f'  [warn] Could not restore scheduler state: {e}')

    print(f'  Resuming from epoch {start_epoch}, best_map={best_map:.4f}')
    return start_epoch, best_map


# ────────────────────────────────────────────────────────────────────────────
# Parameter groups (differential LR)
# ────────────────────────────────────────────────────────────────────────────

def get_param_groups(model, base_lr):
    """backbone: 1x, fusion/GFEM: 5x, PANet+head: 10x"""
    backbone, fusion, head = [], [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if 'backbone' in name and 'fusion_conv' not in name:
            backbone.append(param)
        elif 'detection_head' in name or 'panet' in name:
            head.append(param)
        else:
            fusion.append(param)

    groups = [
        {'params': backbone, 'lr': base_lr,       'name': 'backbone'},
        {'params': fusion,   'lr': base_lr * 5,   'name': 'fusion/gfem'},
        {'params': head,     'lr': base_lr * 10,  'name': 'head/panet'},
    ]
    print(f'  Param groups: backbone({len(backbone)}@{base_lr:.0e})  '
          f'fusion({len(fusion)}@{base_lr*5:.0e})  head({len(head)}@{base_lr*10:.0e})')
    return groups


# ────────────────────────────────────────────────────────────────────────────
# EMA
# ────────────────────────────────────────────────────────────────────────────

class ModelEMA:
    """Exponential Moving Average of model weights."""

    def __init__(self, model, decay=0.9999):
        self.ema = {k: v.clone().detach() for k, v in model.state_dict().items()}
        self.decay = decay
        self.updates = 0

    def update(self, model):
        self.updates += 1
        d = min(self.decay, (1 + self.updates) / (10 + self.updates))
        with torch.no_grad():
            for k, v in model.state_dict().items():
                if v.is_floating_point():
                    self.ema[k].mul_(d).add_(v.detach(), alpha=1 - d)
                else:
                    self.ema[k].copy_(v)

    def state_dict(self):
        return self.ema


# ────────────────────────────────────────────────────────────────────────────
# One-epoch training
# ────────────────────────────────────────────────────────────────────────────

def train_one_epoch(model, loader, optimizer, scheduler, device,
                    epoch, scaler=None, grad_clip=1.0, ema=None):
    model.train()
    total_loss = 0.0
    n_batches  = 0

    pbar = tqdm(loader, desc=f'Epoch {epoch} [train]', mininterval=1.0)
    for batch in pbar:
        rgb_imgs, thm_imgs, targets = batch

        rgb_imgs = [x.to(device, non_blocking=True) for x in rgb_imgs]
        thm_imgs = [x.to(device, non_blocking=True) for x in thm_imgs]
        targets  = [{k: v.to(device, non_blocking=True) for k, v in t.items()} for t in targets]

        optimizer.zero_grad()

        if scaler is not None:
            with torch.autocast(device_type='cuda', dtype=torch.float16):
                loss_dict = model(rgb_imgs, thm_imgs, targets)
            loss = loss_dict['total_loss']
            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss_dict = model(rgb_imgs, thm_imgs, targets)
            loss = loss_dict['total_loss']
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        # Step OneCycleLR per batch
        scheduler.step()

        if ema is not None:
            ema.update(model)

        lv = loss.item()
        if not (math.isnan(lv) or math.isinf(lv)):
            total_loss += lv
            n_batches  += 1

        postfix = {'loss': f'{lv:.4f}'}
        for k, v in loss_dict.items():
            if k != 'total_loss' and isinstance(v, torch.Tensor):
                postfix[k[:6]] = f'{v.item():.4f}'
        pbar.set_postfix(postfix)

    return total_loss / n_batches if n_batches > 0 else 0.0


# ────────────────────────────────────────────────────────────────────────────
# Validation / mAP evaluation
# ────────────────────────────────────────────────────────────────────────────

def evaluate(model, loader, device, nc, conf=0.25, nms_thresh=0.5, ema=None):
    """
    Run predict() on the val set, collect predictions and GTs, compute mAP@0.5.

    Returns:
        map50: float
        map50_95: float
    """
    was_training = model.training
    model.eval()

    # If EMA weights available, temporarily load them
    if ema is not None:
        original_state = {k: v.clone() for k, v in model.state_dict().items()}
        model.load_state_dict(ema.state_dict(), strict=False)

    all_preds   = []
    all_targets = []

    with torch.no_grad():
        pbar = tqdm(loader, desc='  [val]', mininterval=2.0, leave=False)
        for batch in pbar:
            rgb_imgs, thm_imgs, targets = batch

            rgb_t = torch.stack([x.to(device) for x in rgb_imgs])
            thm_t = torch.stack([x.to(device) for x in thm_imgs])

            results = model.predict(rgb_t, thm_t,
                                    conf_threshold=conf,
                                    nms_threshold=nms_thresh)

            # Move results to CPU
            for r in results:
                all_preds.append({
                    'boxes':  r['boxes'].cpu(),
                    'scores': r['scores'].cpu(),
                    'labels': r['labels'].cpu(),
                })
            for t in targets:
                all_targets.append({
                    'boxes':  t['boxes'].cpu(),
                    'labels': t['labels'].cpu(),
                })

    # Restore model state if EMA was applied
    if ema is not None:
        model.load_state_dict(original_state, strict=False)

    if was_training:
        model.train()

    # Compute metrics
    num_classes = nc + 1   # background + nc classes
    map50    = calculate_ap50(all_preds, all_targets, num_classes=num_classes)
    map50_95 = calculate_map(all_preds, all_targets, num_classes=num_classes)

    return float(map50), float(map50_95)


# ────────────────────────────────────────────────────────────────────────────
# Main training loop
# ────────────────────────────────────────────────────────────────────────────

def main():
    args   = parse_args()
    device = get_device()

    # ── Resolve data YAML ────────────────────────────────────────────────────
    data_yaml = resolve_path(args.data)
    if not os.path.exists(data_yaml):
        raise FileNotFoundError(f'Data YAML not found: {data_yaml}')
    print(f'[data] {data_yaml}')

    # ── Build datasets ────────────────────────────────────────────────────────
    print('[data] Building datasets ...')
    train_dataset, val_dataset = build_datasets_from_yaml(
        data_yaml, img_size=args.imgsz, augment_train=True
    )
    print(f'  train: {len(train_dataset)} samples  |  val: {len(val_dataset)} samples')

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch,
        shuffle=True,
        num_workers=args.workers,
        collate_fn=collate_fn_paired,
        pin_memory=(device.type == 'cuda'),
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=max(1, args.batch // 2),
        shuffle=False,
        num_workers=args.workers,
        collate_fn=collate_fn_paired,
        pin_memory=(device.type == 'cuda'),
        drop_last=False,
    )

    # ── Model ─────────────────────────────────────────────────────────────────
    print(f'[model] FusionYOLOv11  nc={args.nc}  backbone={args.backbone}  '
          f'pretrained={args.pretrained}')
    model = FusionYOLOv11(
        num_classes=args.nc,
        pretrained=args.pretrained,
        backbone=args.backbone,
    )
    model.to(device)

    # ── Optimizer / Scheduler ─────────────────────────────────────────────────
    param_groups = get_param_groups(model, args.lr)
    optimizer = AdamW(param_groups, lr=args.lr, weight_decay=args.wd)

    total_steps = args.epochs * len(train_loader)
    scheduler = OneCycleLR(
        optimizer,
        max_lr=[g['lr'] for g in param_groups],
        total_steps=total_steps,
        pct_start=0.1,
        anneal_strategy='cos',
        div_factor=25,
        final_div_factor=1e4,
    )

    # ── AMP scaler ────────────────────────────────────────────────────────────
    scaler = None
    if args.amp and device.type == 'cuda':
        scaler = torch.cuda.amp.GradScaler()
        print('[amp] Mixed precision (float16) enabled')

    # ── EMA ───────────────────────────────────────────────────────────────────
    ema = ModelEMA(model, decay=0.9999)

    # ── Checkpoint dirs ───────────────────────────────────────────────────────
    local_dir, drive_dir = make_checkpoint_dirs(args)
    print(f'[ckpt] local → {local_dir}')
    if drive_dir:
        print(f'[ckpt] drive → {drive_dir}')

    # ── Resume ────────────────────────────────────────────────────────────────
    start_epoch = 1
    best_map50  = 0.0
    if args.resume:
        resume_path = resolve_path(args.resume)
        start_epoch, best_map50 = load_checkpoint(
            resume_path, model, optimizer, scheduler
        )

    # ── Log file ──────────────────────────────────────────────────────────────
    log_path = os.path.join(local_dir, 'train_log.json')
    history  = []

    # ── Training loop ─────────────────────────────────────────────────────────
    print(f'\n[train] Starting — epochs {start_epoch}..{args.epochs}')
    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()

        avg_loss = train_one_epoch(
            model, train_loader, optimizer, scheduler, device,
            epoch=epoch, scaler=scaler, grad_clip=args.grad_clip, ema=ema,
        )

        epoch_time = time.time() - t0
        lr_now = scheduler.get_last_lr()[0]

        row = {
            'epoch':      epoch,
            'train_loss': round(avg_loss, 6),
            'lr':         round(lr_now, 8),
            'time_s':     round(epoch_time, 1),
        }

        # ── Validation ────────────────────────────────────────────────────────
        if epoch % args.val_period == 0 or epoch == args.epochs:
            print(f'  [val] epoch {epoch} — running mAP evaluation ...')
            map50, map50_95 = evaluate(
                model, val_loader, device, args.nc,
                conf=args.conf, nms_thresh=args.nms, ema=ema,
            )
            row['map50']    = round(map50,    4)
            row['map50_95'] = round(map50_95, 4)
            print(f'  [val] mAP@0.5={map50:.4f}  mAP@0.5:0.95={map50_95:.4f}')

            # ── Save best ────────────────────────────────────────────────────
            if map50 > best_map50:
                best_map50 = map50
                save_checkpoint(
                    {
                        'epoch':              epoch,
                        'model_state_dict':   model.state_dict(),
                        'ema_state_dict':     ema.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'scheduler_state_dict': scheduler.state_dict(),
                        'best_map':           best_map50,
                        'args':               vars(args),
                    },
                    local_dir, drive_dir, 'best.pt',
                )
                print(f'  [ckpt] New best mAP@0.5 = {best_map50:.4f}  →  saved best.pt')

        # ── Periodic checkpoint ───────────────────────────────────────────────
        if epoch % args.save_period == 0 or epoch == args.epochs:
            save_checkpoint(
                {
                    'epoch':                epoch,
                    'model_state_dict':     model.state_dict(),
                    'ema_state_dict':       ema.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'best_map':             best_map50,
                    'args':                 vars(args),
                },
                local_dir, drive_dir, 'last.pt',
            )
            if epoch % args.save_period == 0:
                save_checkpoint(
                    {'epoch': epoch, 'model_state_dict': model.state_dict(),
                     'best_map': best_map50},
                    local_dir, drive_dir, f'epoch_{epoch:04d}.pt',
                )

        # ── Print and log ─────────────────────────────────────────────────────
        msg = (f'Epoch {epoch:>4}/{args.epochs}  '
               f'loss={avg_loss:.4f}  lr={lr_now:.2e}  '
               f't={epoch_time:.0f}s')
        if 'map50' in row:
            msg += f'  mAP@0.5={row["map50"]:.4f}'
        print(msg)

        history.append(row)
        with open(log_path, 'w') as f:
            json.dump(history, f, indent=2)

    # ── Final summary ─────────────────────────────────────────────────────────
    print(f'\n[done] Training complete.')
    print(f'  Best mAP@0.5 : {best_map50:.4f}')
    print(f'  Checkpoints  : {local_dir}')
    if drive_dir:
        print(f'  Drive dir    : {drive_dir}')


if __name__ == '__main__':
    main()
