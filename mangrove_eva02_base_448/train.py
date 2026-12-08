"""Skrip training Single-Task EVA02-Base-448 + SPM + Active BBox-Guided Spatial Gating."""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from timm.utils import ModelEmaV2
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import (
    Config,
    build_task_run_dir,
    get_device,
    record_latest_task_run,
    seed_everything,
)
from src.dataset import (
    Eva02TaskTransform,
    MangroveSingleTaskDataset,
    build_task_splits,
    compute_class_weights,
    create_class_balanced_sampler,
    summarize_task_splits,
)
from src.loss import build_task_criterion
from src.model import Eva02MangroveModel


def train_one_epoch(
    model: Eva02MangroveModel,
    model_ema: ModelEmaV2,
    criterion: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    grad_accum_steps: int,
    grad_clip_max_norm: float,
    use_amp: bool,
    desc: str,
) -> Dict[str, float]:
    """Menjalankan 1 epoch training dengan gradient accumulation, AMP FP16, grad clipping, dan EMA."""
    model.train()
    amp_enabled = use_amp and device.type == "cuda"

    y_true: List[int] = []
    y_pred: List[int] = []
    loss_totals = {"total_loss": 0.0, "cls_loss": 0.0, "spatial_loss": 0.0}
    num_batches = len(loader)

    optimizer.zero_grad(set_to_none=True)
    pbar = tqdm(loader, desc=desc, leave=False)

    for step, (images, labels, masks, has_mask) in enumerate(pbar, start=1):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        has_mask = has_mask.to(device, non_blocking=True)

        # Hitung ukuran jendela akumulasi aktual (penting untuk batch sisa di akhir epoch)
        is_accum_boundary = (step % grad_accum_steps == 0) or (step == num_batches)
        if step > num_batches - (num_batches % grad_accum_steps) and (num_batches % grad_accum_steps != 0):
            current_accum = num_batches % grad_accum_steps
        else:
            current_accum = grad_accum_steps

        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            outputs = model(images)
            loss, details = criterion(outputs, labels, masks, has_mask)
            scaled_loss = loss / float(current_accum)

        scaler.scale(scaled_loss).backward()

        if is_accum_boundary:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_max_norm)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            model_ema.update(model)

        loss_totals["total_loss"] += details["total_loss"]
        loss_totals["cls_loss"] += details["cls_loss"]
        loss_totals["spatial_loss"] += details["spatial_loss"]

        logits = outputs["logits"]
        assert logits is not None
        y_pred.extend(logits.detach().argmax(dim=1).cpu().tolist())
        y_true.extend(labels.detach().cpu().tolist())

        pbar.set_postfix(loss=f"{details['total_loss']:.4f}")

    n = max(1, num_batches)
    return {
        "total_loss": loss_totals["total_loss"] / n,
        "cls_loss": loss_totals["cls_loss"] / n,
        "spatial_loss": loss_totals["spatial_loss"] / n,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


@torch.no_grad()
def validate_one_epoch(
    model: torch.nn.Module,
    criterion: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    desc: str,
) -> Dict[str, float]:
    """Mengevaluasi model (umumnya bobot EMA) pada DataLoader validasi."""
    model.eval()
    amp_enabled = use_amp and device.type == "cuda"

    y_true: List[int] = []
    y_pred: List[int] = []
    loss_totals = {"total_loss": 0.0, "cls_loss": 0.0, "spatial_loss": 0.0}
    num_batches = len(loader)

    for images, labels, masks, has_mask in tqdm(loader, desc=desc, leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        has_mask = has_mask.to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            outputs = model(images)
            _, details = criterion(outputs, labels, masks, has_mask)

        loss_totals["total_loss"] += details["total_loss"]
        loss_totals["cls_loss"] += details["cls_loss"]
        loss_totals["spatial_loss"] += details["spatial_loss"]

        logits = outputs["logits"]
        assert logits is not None
        y_pred.extend(logits.detach().argmax(dim=1).cpu().tolist())
        y_true.extend(labels.detach().cpu().tolist())

    n = max(1, num_batches)
    return {
        "total_loss": loss_totals["total_loss"] / n,
        "cls_loss": loss_totals["cls_loss"] / n,
        "spatial_loss": loss_totals["spatial_loss"] / n,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def train_single_task(cfg: Config, task_name: str, args: argparse.Namespace) -> Path:
    """Melatih satu model EVA02-Base-448 untuk task tertentu dan menyimpan checkpoint EMA terbaik."""
    seed_everything(cfg.seed)
    device = get_device()

    base_output_dir = cfg.output_dir
    if args.output_dir is not None and args.task != "all":
        run_dir = args.output_dir
    else:
        run_dir = build_task_run_dir(base_output_dir, task_name, exp_name=args.exp_name)
    run_dir.mkdir(parents=True, exist_ok=True)
    record_latest_task_run(base_output_dir, task_name, run_dir)

    checkpoint_path = run_dir / "best_model.pth"
    history_path = run_dir / "training_history.json"
    run_config_path = run_dir / "run_config.json"

    print(f"\n{'=' * 72}")
    print(f"TRAINING TASK: {task_name.upper()} | Run Dir: {run_dir}")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    print(
        f"Backbone: {cfg.backbone_name} | Img: {cfg.image_size}x{cfg.image_size} | "
        f"BS: {cfg.batch_size} x Accum {cfg.grad_accum_steps} (eff={cfg.batch_size * cfg.grad_accum_steps})"
    )
    print(f"{'=' * 72}")

    # 1. Bangun split dataset dan DataLoader sesuai karakteristik task
    train_samples, val_samples, test_samples = build_task_splits(cfg, task_name)
    print(summarize_task_splits(task_name, train_samples, val_samples, test_samples))

    train_ds = MangroveSingleTaskDataset(
        train_samples, Eva02TaskTransform(cfg, task_name=task_name, is_train=True)
    )
    val_ds = MangroveSingleTaskDataset(
        val_samples, Eva02TaskTransform(cfg, task_name=task_name, is_train=False)
    )

    pin_mem = cfg.pin_memory and device.type == "cuda"
    persistent = cfg.num_workers > 0

    if task_name == "fruit":
        sampler = create_class_balanced_sampler(train_samples)
        train_loader = DataLoader(
            train_ds,
            batch_size=cfg.batch_size,
            sampler=sampler,
            num_workers=cfg.num_workers,
            pin_memory=pin_mem,
            persistent_workers=persistent,
        )
    else:
        train_loader = DataLoader(
            train_ds,
            batch_size=cfg.batch_size,
            shuffle=True,
            num_workers=cfg.num_workers,
            pin_memory=pin_mem,
            persistent_workers=persistent,
        )

    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=pin_mem,
        persistent_workers=persistent,
    )

    # 2. Inisialisasi model, EMA, loss, optimizer AdamW diferensial, dan scheduler Warmup + Cosine
    num_classes = cfg.get_num_classes(task_name)
    model = Eva02MangroveModel(
        task_name=task_name,
        num_classes=num_classes,
        backbone_name=cfg.backbone_name,
        pretrained=cfg.pretrained,
        dropout_rate=cfg.dropout_rate,
    ).to(device)

    model_ema = ModelEmaV2(model, decay=cfg.ema_decay, device=device)

    class_weights = (
        compute_class_weights(train_samples, num_classes).to(device)
        if task_name == "ripeness"
        else None
    )
    criterion = build_task_criterion(
        task_name=task_name,
        label_smoothing=cfg.label_smoothing,
        focal_gamma=cfg.focal_gamma,
        aux_spatial_weight=cfg.aux_spatial_weight,
        class_weights=class_weights,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.get_param_groups(
            backbone_lr=cfg.backbone_lr,
            head_lr=cfg.head_lr,
            weight_decay=cfg.weight_decay,
        )
    )

    warmup_epochs = min(cfg.warmup_epochs, max(1, cfg.num_epochs - 1))
    cosine_epochs = max(1, cfg.num_epochs - warmup_epochs)
    warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=cfg.warmup_start_factor,
        end_factor=1.0,
        total_iters=warmup_epochs,
    )
    cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=cosine_epochs,
        eta_min=cfg.eta_min,
    )
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, cosine_scheduler],
        milestones=[warmup_epochs],
    )

    scaler = torch.amp.GradScaler(device.type, enabled=(cfg.use_amp and device.type == "cuda"))

    # Simpan konfigurasi run agar evaluasi dapat merekonstruksi pengaturan model
    serializable_cfg = {
        k: str(v) if isinstance(v, Path) else v
        for k, v in asdict(cfg).items()
    }
    serializable_cfg["task_name"] = task_name
    serializable_cfg["num_classes"] = num_classes
    serializable_cfg["run_dir"] = str(run_dir)
    serializable_cfg["effective_batch_size"] = cfg.batch_size * cfg.grad_accum_steps
    serializable_cfg["scheduler_name"] = "SequentialLR(LinearLR_Warmup + CosineAnnealingLR)"
    if class_weights is not None:
        serializable_cfg["ripeness_class_weights"] = [round(float(w), 4) for w in class_weights.cpu()]
    with open(run_config_path, "w", encoding="utf-8") as fh:
        json.dump(serializable_cfg, fh, indent=2)

    # 3. Loop training dengan Early Stopping berbasis Val Macro-F1 (tie-breaker: Val Loss)
    history: Dict[str, List[float]] = {
        "epoch": [],
        "backbone_lr": [],
        "head_lr": [],
        "train_loss": [],
        "val_loss": [],
        "train_cls_loss": [],
        "val_cls_loss": [],
        "train_spatial_loss": [],
        "val_spatial_loss": [],
        "train_acc": [],
        "val_acc": [],
        "train_f1": [],
        "val_f1": [],
    }

    best_val_f1 = -1.0
    best_val_loss = math.inf
    epochs_no_improve = 0

    for epoch in range(1, cfg.num_epochs + 1):
        t0 = time.time()
        bb_lr = optimizer.param_groups[0]["lr"]
        hd_lr = optimizer.param_groups[1]["lr"]

        train_metrics = train_one_epoch(
            model=model,
            model_ema=model_ema,
            criterion=criterion,
            loader=train_loader,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            grad_accum_steps=cfg.grad_accum_steps,
            grad_clip_max_norm=cfg.grad_clip_max_norm,
            use_amp=cfg.use_amp,
            desc=f"[{task_name}] Ep {epoch:02d}/{cfg.num_epochs} Train",
        )

        # Validasi menggunakan bobot EMA untuk generalisasi yang lebih stabil
        val_metrics = validate_one_epoch(
            model=model_ema.module,
            criterion=criterion,
            loader=val_loader,
            device=device,
            use_amp=cfg.use_amp,
            desc=f"[{task_name}] Ep {epoch:02d}/{cfg.num_epochs} Val  ",
        )

        scheduler.step()
        elapsed = time.time() - t0

        history["epoch"].append(epoch)
        history["backbone_lr"].append(float(bb_lr))
        history["head_lr"].append(float(hd_lr))
        history["train_loss"].append(train_metrics["total_loss"])
        history["val_loss"].append(val_metrics["total_loss"])
        history["train_cls_loss"].append(train_metrics["cls_loss"])
        history["val_cls_loss"].append(val_metrics["cls_loss"])
        history["train_spatial_loss"].append(train_metrics["spatial_loss"])
        history["val_spatial_loss"].append(val_metrics["spatial_loss"])
        history["train_acc"].append(train_metrics["accuracy"])
        history["val_acc"].append(val_metrics["accuracy"])
        history["train_f1"].append(train_metrics["macro_f1"])
        history["val_f1"].append(val_metrics["macro_f1"])

        with open(history_path, "w", encoding="utf-8") as fh:
            json.dump(history, fh, indent=2)

        spat_str = (
            f" (Spat: tr={train_metrics['spatial_loss']:.4f}, va={val_metrics['spatial_loss']:.4f})"
            if task_name == "ripeness"
            else ""
        )
        print(
            f"Epoch {epoch:02d}/{cfg.num_epochs} ({elapsed:.1f}s) | "
            f"LR bb={bb_lr:.2e}, hd={hd_lr:.2e} | "
            f"Train Loss={train_metrics['total_loss']:.4f}, Acc={train_metrics['accuracy']:.4f}, F1={train_metrics['macro_f1']:.4f} | "
            f"Val(EMA) Loss={val_metrics['total_loss']:.4f}, Acc={val_metrics['accuracy']:.4f}, F1={val_metrics['macro_f1']:.4f}{spat_str}"
        )

        # Kriteria checkpoint terbaik: Val Macro-F1 lebih tinggi, atau setara dengan Val Loss lebih kecil
        val_f1 = val_metrics["macro_f1"]
        val_loss = val_metrics["total_loss"]
        improved = (val_f1 > best_val_f1 + 1e-6) or (
            abs(val_f1 - best_val_f1) <= 1e-6 and val_loss < best_val_loss
        )

        if improved:
            best_val_f1 = val_f1
            best_val_loss = val_loss
            epochs_no_improve = 0
            torch.save(
                {
                    "task_name": task_name,
                    "epoch": epoch,
                    "best_val_f1": best_val_f1,
                    "best_val_loss": best_val_loss,
                    "model_state_dict": model.state_dict(),
                    "ema_state_dict": model_ema.module.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_metrics": val_metrics,
                    "config": serializable_cfg,
                },
                checkpoint_path,
            )
            print(
                f"  >>> Saved best [{task_name}] checkpoint -> {checkpoint_path} "
                f"(Val F1={best_val_f1:.4f}, Val Loss={best_val_loss:.4f})"
            )
        else:
            epochs_no_improve += 1
            print(f"  No improvement ({epochs_no_improve}/{cfg.early_stopping_patience})")
            if epochs_no_improve >= cfg.early_stopping_patience:
                print(
                    f"Early stopping [{task_name}] at epoch {epoch}. "
                    f"Best Val F1={best_val_f1:.4f} (Val Loss={best_val_loss:.4f})"
                )
                break

    print(f"Finished [{task_name}] -> Evaluate: python evaluate.py --task {task_name} --output-dir \"{run_dir}\"")
    return run_dir


def parse_args() -> argparse.Namespace:
    """Mengurai argumen baris perintah untuk training single-task."""
    defaults = Config()
    parser = argparse.ArgumentParser(
        description="Train EVA02-Base-448 Single-Task Mangrove Models"
    )
    parser.add_argument(
        "--task",
        type=str,
        choices=("fruit", "leaf", "ripeness", "all"),
        default="all",
        help="Which single-task model(s) to train.",
    )
    parser.add_argument("--data-root", type=Path, default=defaults.data_root)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--exp-name", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=defaults.num_epochs)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--grad-accum", type=int, default=defaults.grad_accum_steps)
    parser.add_argument("--patience", type=int, default=defaults.early_stopping_patience)
    parser.add_argument("--backbone-lr", type=float, default=defaults.backbone_lr)
    parser.add_argument("--head-lr", type=float, default=defaults.head_lr)
    parser.add_argument("--weight-decay", type=float, default=defaults.weight_decay)
    parser.add_argument("--ema-decay", type=float, default=defaults.ema_decay)
    parser.add_argument("--num-workers", type=int, default=defaults.num_workers)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = Config(
        data_root=args.data_root,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum,
        early_stopping_patience=args.patience,
        backbone_lr=args.backbone_lr,
        head_lr=args.head_lr,
        weight_decay=args.weight_decay,
        ema_decay=args.ema_decay,
        num_workers=args.num_workers,
        seed=args.seed,
        pretrained=not args.no_pretrained,
        use_amp=not args.no_amp,
    )

    tasks_to_run = list(cfg.task_names) if args.task == "all" else [args.task]
    trained_dirs: Dict[str, Path] = {}
    for task_name in tasks_to_run:
        trained_dirs[task_name] = train_single_task(cfg, task_name, args)

    print(f"\n{'=' * 72}")
    print("ALL REQUESTED TRAINING RUNS COMPLETE:")
    for tname, rdir in trained_dirs.items():
        print(f"  [{tname:8s}] -> {rdir}")
    print(f"{'=' * 72}")


if __name__ == "__main__":
    main()
