"""Skrip training Multi-Task Learning Mangrove (Swin-Tiny 224 + SPM + Aux Spatial)."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import Config, build_run_dir, get_device, seed_everything
from src.dataset import (
    MangroveMTLDataset,
    build_dataset_splits,
    create_balanced_multitask_sampler,
    summarize_splits,
)
from src.loss import HomoscedasticMultiTaskLoss
from src.model import SwinMangroveMTL
from src.transforms import MangroveTaskTransform
from timm.scheduler import CosineLRScheduler

def compute_task_metrics(
    y_true_by_task: Dict[int, List[int]],
    y_pred_by_task: Dict[int, List[int]],
    task_names: Tuple[str, str, str],
) -> Dict[str, float]:
    """Hitung Accuracy dan Macro-F1 per task beserta rata-rata Mean Macro-F1."""
    metrics: Dict[str, float] = {}
    f1_list: List[float] = []

    for tid, tname in enumerate(task_names):
        y_t = y_true_by_task[tid]
        y_p = y_pred_by_task[tid]
        if len(y_t) == 0:
            acc = 0.0
            macro_f1 = 0.0
        else:
            acc = float(accuracy_score(y_t, y_p))
            macro_f1 = float(f1_score(y_t, y_p, average="macro", zero_division=0))
        metrics[f"acc_{tname}"] = acc
        metrics[f"f1_{tname}"] = macro_f1
        f1_list.append(macro_f1)

    metrics["mean_macro_f1"] = float(np.mean(f1_list))
    return metrics


def run_epoch(
    model: SwinMangroveMTL,
    criterion: HomoscedasticMultiTaskLoss,
    loader: DataLoader,
    device: torch.device,
    task_names: Tuple[str, str, str],
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
    use_amp: bool = True,
    grad_clip_max_norm: float = 1.0,
    desc: str = "Train",
) -> Dict[str, float]:
    """Jalankan satu epoch train atau validasi (train aktif jika optimizer != None)."""
    is_train = optimizer is not None
    model.train(is_train)
    criterion.train(is_train)

    amp_enabled = use_amp and device.type == "cuda"
    y_true: Dict[int, List[int]] = {0: [], 1: [], 2: []}
    y_pred: Dict[int, List[int]] = {0: [], 1: [], 2: []}

    loss_accum = {
        "total_loss": 0.0,
        "loss_fruit": 0.0,
        "loss_leaf": 0.0,
        "loss_ripeness": 0.0,
        "loss_spatial": 0.0,
    }
    loss_counts = {k: 0 for k in loss_accum}

    all_params = list(model.parameters()) + list(criterion.parameters())

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        pbar = tqdm(loader, desc=desc, leave=False)
        for images, labels, task_ids, masks, has_mask in pbar:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            task_ids = task_ids.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            has_mask = has_mask.to(device, non_blocking=True)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                outputs = model(images)
                loss, details = criterion(outputs, labels, task_ids, masks, has_mask)

            if is_train:
                assert scaler is not None
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(all_params, max_norm=grad_clip_max_norm)
                scaler.step(optimizer)
                scaler.update()

            # Catat loss dan prediksi per task berdasarkan mask task_id dalam batch
            loss_accum["total_loss"] += details["total_loss"]
            loss_counts["total_loss"] += 1
            for tid, tname in enumerate(task_names):
                sel = task_ids == tid
                if sel.any():
                    key = f"loss_{tname}"
                    loss_accum[key] += details[key]
                    loss_counts[key] += 1

                    preds = outputs[tname][sel].detach().argmax(dim=1).cpu().tolist()
                    targets = labels[sel].detach().cpu().tolist()
                    y_pred[tid].extend(preds)
                    y_true[tid].extend(targets)

            if has_mask.any():
                loss_accum["loss_spatial"] += details["loss_spatial"]
                loss_counts["loss_spatial"] += 1

            pbar.set_postfix(loss=f"{details['total_loss']:.4f}")

    epoch_metrics = compute_task_metrics(y_true, y_pred, task_names)
    for k, total_val in loss_accum.items():
        cnt = loss_counts[k]
        epoch_metrics[k] = total_val / cnt if cnt > 0 else 0.0

    # Simpan nilai log-variance (s_i) terbaru dari Homoscedastic Loss
    with torch.no_grad():
        lv = criterion.log_vars.detach().cpu().tolist()
    for idx, name in enumerate(("fruit", "leaf", "ripeness", "spatial")):
        epoch_metrics[f"log_var_{name}"] = float(lv[idx])

    return epoch_metrics


def parse_args() -> argparse.Namespace:
    defaults = Config()
    parser = argparse.ArgumentParser(description="Train Swin-Tiny Multi-Task Mangrove Model")
    parser.add_argument("--data-root", type=Path, default=defaults.data_root)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Explicit output directory. If omitted, auto-creates a unique subfolder inside outputs/.",
    )
    parser.add_argument(
        "--exp-name",
        type=str,
        default=None,
        help="Optional custom tag added to the auto-generated run folder name.",
    )
    parser.add_argument("--epochs", type=int, default=defaults.num_epochs)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--lr", type=float, default=defaults.lr)
    parser.add_argument("--weight-decay", type=float, default=defaults.weight_decay)
    parser.add_argument("--patience", type=int, default=defaults.early_stopping_patience)
    parser.add_argument("--num-workers", type=int, default=defaults.num_workers)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--no-pretrained", action="store_true", help="Disable ImageNet pretraining")
    parser.add_argument("--no-amp", action="store_true", help="Disable mixed precision (AMP)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    cfg = Config(
        data_root=args.data_root,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        early_stopping_patience=args.patience,
        num_workers=args.num_workers,
        seed=args.seed,
        pretrained=not args.no_pretrained,
        use_amp=not args.no_amp,
    )
    base_output_dir = cfg.output_dir
    if args.output_dir is not None:
        run_dir = args.output_dir
    else:
        run_dir = build_run_dir(base_output_dir, cfg, exp_name=args.exp_name)

    cfg.output_dir = run_dir
    cfg.checkpoint_path = cfg.output_dir / "best_model.pth"
    cfg.history_path = cfg.output_dir / "training_history.json"
    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    # Simpan pointer run terakhir agar evaluate.py otomatis menemukan checkpoint terbaru
    base_output_dir.mkdir(parents=True, exist_ok=True)
    if args.output_dir is None:
        (base_output_dir / "latest_run.txt").write_text(str(run_dir.resolve()), encoding="utf-8")

    seed_everything(cfg.seed)
    device = get_device()
    print(f"Run output directory: {cfg.output_dir}")
    print(f"Using device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    # 1. Susun split dataset stratified dan DataLoader seimbang antar-task & kelas
    train_samples, val_samples, test_by_task = build_dataset_splits(cfg)
    print(summarize_splits(cfg, train_samples, val_samples, test_by_task))

    train_dataset = MangroveMTLDataset(train_samples, MangroveTaskTransform(cfg, is_train=True))
    val_dataset = MangroveMTLDataset(val_samples, MangroveTaskTransform(cfg, is_train=False))

    train_sampler = create_balanced_multitask_sampler(train_samples)

    pin_mem = cfg.pin_memory and device.type == "cuda"
    persistent = cfg.num_workers > 0

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        sampler=train_sampler,
        num_workers=cfg.num_workers,
        pin_memory=pin_mem,
        persistent_workers=persistent,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=pin_mem,
        persistent_workers=persistent,
        drop_last=False,
    )

    # 2. Inisialisasi model, Homoscedastic Loss, optimizer RAdam, dan scheduler warm restarts
    model = SwinMangroveMTL(
        backbone_name=cfg.backbone_name,
        pretrained=cfg.pretrained,
        dropout_rate=cfg.dropout_rate,
        num_fruit_classes=len(cfg.task_classes[0]),
        num_leaf_classes=len(cfg.task_classes[1]),
        num_ripeness_classes=len(cfg.task_classes[2]),
    ).to(device)

    criterion = HomoscedasticMultiTaskLoss().to(device)

    optimizer = torch.optim.RAdam(
        list(model.parameters()) + list(criterion.parameters()),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer,
        T_0=cfg.scheduler_t0,
        T_mult=cfg.scheduler_t_mult,
    )
    # scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    #     optimizer,
    #     T_max=cfg.num_epochs,
    #     eta_min=1e-6,
    # )

    # scheduler = CosineLRScheduler(
    #     optimizer,
    #     t_initial=10,        # Panjang siklus 1 = 10 epoch
    #     lr_min=1e-6,         # LR terendah di ujung tiap siklus
    #     cycle_mul=1.0,       # Siklus 2 juga 10 epoch (selesai pas di Epoch 20)
    #     cycle_decay=0.5,     # Tiap restart, puncak LR dipotong 50% (1e-4 -> 5e-5)
    #     cycle_limit=2,       # Maksimal 2 siklus
    #     warmup_t=2,          # Warmup halus di 2 epoch awal
    #     warmup_lr_init=1e-5, # Mulai pelan dari 1e-5
    # )
    scaler = torch.amp.GradScaler(device.type, enabled=(cfg.use_amp and device.type == "cuda"))

    # 3. Loop training dengan Early Stopping berbasis Val Mean Macro-F1
    history: Dict[str, List[float]] = {
        "epoch": [],
        "lr": [],
        "train_loss": [],
        "val_loss": [],
        "train_mean_f1": [],
        "val_mean_f1": [],
        "train_acc_fruit": [],
        "train_f1_fruit": [],
        "train_acc_leaf": [],
        "train_f1_leaf": [],
        "train_acc_ripeness": [],
        "train_f1_ripeness": [],
        "val_acc_fruit": [],
        "val_f1_fruit": [],
        "val_acc_leaf": [],
        "val_f1_leaf": [],
        "val_acc_ripeness": [],
        "val_f1_ripeness": [],
        "train_loss_spatial": [],
        "val_loss_spatial": [],
    }

    best_mean_f1 = -1.0
    epochs_without_improvement = 0
    serializable_cfg = {
        k: str(v) if isinstance(v, Path) else v
        for k, v in asdict(cfg).items()
    }
    serializable_cfg["scheduler_name"] = scheduler.__class__.__name__
    serializable_cfg["exp_name"] = args.exp_name

    run_config_path = cfg.output_dir / "run_config.json"
    with open(run_config_path, "w", encoding="utf-8") as fh:
        json.dump(serializable_cfg, fh, indent=2)

    print(f"\nStarting training for up to {cfg.num_epochs} epochs (patience={cfg.early_stopping_patience})...")
    for epoch in range(1, cfg.num_epochs + 1):
        t0 = time.time()
        current_lr = optimizer.param_groups[0]["lr"]

        train_metrics = run_epoch(
            model=model,
            criterion=criterion,
            loader=train_loader,
            device=device,
            task_names=cfg.task_names,
            optimizer=optimizer,
            scaler=scaler,
            use_amp=cfg.use_amp,
            grad_clip_max_norm=cfg.grad_clip_max_norm,
            desc=f"Epoch {epoch:02d}/{cfg.num_epochs} [Train]",
        )

        val_metrics = run_epoch(
            model=model,
            criterion=criterion,
            loader=val_loader,
            device=device,
            task_names=cfg.task_names,
            optimizer=None,
            scaler=None,
            use_amp=cfg.use_amp,
            desc=f"Epoch {epoch:02d}/{cfg.num_epochs} [Val]  ",
        )

        scheduler.step(epoch)
        elapsed = time.time() - t0

        # Catat riwayat metrik ke training_history.json tiap epoch
        history["epoch"].append(epoch)
        history["lr"].append(float(current_lr))
        history["train_loss"].append(train_metrics["total_loss"])
        history["val_loss"].append(val_metrics["total_loss"])
        history["train_mean_f1"].append(train_metrics["mean_macro_f1"])
        history["val_mean_f1"].append(val_metrics["mean_macro_f1"])
        history["train_loss_spatial"].append(train_metrics["loss_spatial"])
        history["val_loss_spatial"].append(val_metrics["loss_spatial"])
        for tname in cfg.task_names:
            history[f"train_acc_{tname}"].append(train_metrics[f"acc_{tname}"])
            history[f"train_f1_{tname}"].append(train_metrics[f"f1_{tname}"])
            history[f"val_acc_{tname}"].append(val_metrics[f"acc_{tname}"])
            history[f"val_f1_{tname}"].append(val_metrics[f"f1_{tname}"])

        with open(cfg.history_path, "w", encoding="utf-8") as fh:
            json.dump(history, fh, indent=2)

        # Tampilkan ringkasan metrik train, val, dan bobot uncertainty (s_i)
        print(
            f"\nEpoch {epoch:02d}/{cfg.num_epochs} ({elapsed:.1f}s) | LR: {current_lr:.2e}\n"
            f"  Train | Loss: {train_metrics['total_loss']:.4f} (Spat: {train_metrics['loss_spatial']:.4f}) | "
            f"Mean F1: {train_metrics['mean_macro_f1']:.4f} | "
            f"Fruit Acc/F1: {train_metrics['acc_fruit']:.4f}/{train_metrics['f1_fruit']:.4f} | "
            f"Leaf Acc/F1: {train_metrics['acc_leaf']:.4f}/{train_metrics['f1_leaf']:.4f} | "
            f"Ripeness Acc/F1: {train_metrics['acc_ripeness']:.4f}/{train_metrics['f1_ripeness']:.4f}\n"
            f"  Val   | Loss: {val_metrics['total_loss']:.4f} (Spat: {val_metrics['loss_spatial']:.4f}) | "
            f"Mean F1: {val_metrics['mean_macro_f1']:.4f} | "
            f"Fruit Acc/F1: {val_metrics['acc_fruit']:.4f}/{val_metrics['f1_fruit']:.4f} | "
            f"Leaf Acc/F1: {val_metrics['acc_leaf']:.4f}/{val_metrics['f1_leaf']:.4f} | "
            f"Ripeness Acc/F1: {val_metrics['acc_ripeness']:.4f}/{val_metrics['f1_ripeness']:.4f}\n"
            f"  LogVars (s_i): fruit={val_metrics['log_var_fruit']:.3f}, "
            f"leaf={val_metrics['log_var_leaf']:.3f}, "
            f"ripeness={val_metrics['log_var_ripeness']:.3f}, "
            f"spatial={val_metrics['log_var_spatial']:.3f}"
        )

        # Simpan checkpoint terbaik jika Val Mean Macro-F1 meningkat
        val_mean_f1 = val_metrics["mean_macro_f1"]
        if val_mean_f1 > best_mean_f1:
            best_mean_f1 = val_mean_f1
            epochs_without_improvement = 0
            torch.save(
                {
                    "epoch": epoch,
                    "best_mean_f1": best_mean_f1,
                    "model_state_dict": model.state_dict(),
                    "criterion_state_dict": criterion.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_metrics": val_metrics,
                    "config": serializable_cfg,
                },
                cfg.checkpoint_path,
            )
            print(f"  >>> Saved new best model to {cfg.checkpoint_path} (Val Mean Macro-F1: {best_mean_f1:.4f})")
        else:
            epochs_without_improvement += 1
            print(
                f"  No improvement in Val Mean Macro-F1 "
                f"({epochs_without_improvement}/{cfg.early_stopping_patience})"
            )
            if epochs_without_improvement >= cfg.early_stopping_patience:
                print(f"\nEarly stopping triggered at epoch {epoch}. Best Val Mean Macro-F1: {best_mean_f1:.4f}")
                break

    print(f"\nTraining complete.")
    print(f"  Run directory   : {cfg.output_dir}")
    print(f"  Best checkpoint : {cfg.checkpoint_path}")
    print(f"  History         : {cfg.history_path}")
    print(f"  Run config      : {run_config_path}")
    print(f'  Evaluate cmd    : python evaluate.py --output-dir "{cfg.output_dir}"')


if __name__ == "__main__":
    main()
