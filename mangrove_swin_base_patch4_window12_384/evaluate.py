"""Skrip evaluasi dan visualisasi model Swin-Base 384 MTL Mangrove pada test set."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib
import numpy as np
import seaborn as sns
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader
from tqdm import tqdm

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from config import Config, find_latest_run_dir, get_device, seed_everything
from src.dataset import MangroveMTLDataset, build_dataset_splits
from src.model import SwinMangroveMTL
from src.transforms import MangroveTaskTransform, denormalize_image


def build_4view_tta(images: torch.Tensor, crop_margin: float = 0.04) -> List[torch.Tensor]:
    """Bentuk 4 tampilan TTA: asli, horizontal flip, 92% center-crop, dan flip-nya."""
    _, _, h, w = images.shape
    dy = int(round(h * crop_margin))
    dx = int(round(w * crop_margin))

    view_orig = images
    view_hflip = torch.flip(images, dims=[3])

    cropped = images[:, :, dy : h - dy, dx : w - dx]
    view_crop = F.interpolate(
        cropped,
        size=(h, w),
        mode="bilinear",
        align_corners=False,
    )
    view_crop_hflip = torch.flip(view_crop, dims=[3])

    return [view_orig, view_hflip, view_crop, view_crop_hflip]


@torch.no_grad()
def evaluate_single_task(
    model: SwinMangroveMTL,
    loader: DataLoader,
    task_id: int,
    task_name: str,
    device: torch.device,
    use_tta: bool = False,
    use_amp: bool = True,
    max_vis_samples: int = 4,
) -> Tuple[List[int], List[int], List[Dict[str, object]]]:
    """Jalankan inferensi pada test set satu task (mendukung opsi 4-View TTA)."""
    model.eval()
    amp_enabled = use_amp and device.type == "cuda"
    y_true: List[int] = []
    y_pred: List[int] = []
    vis_pool: List[Dict[str, object]] = []

    desc = f"Eval [{task_name}{' + 4-View TTA' if use_tta else ''}]"
    for images, labels, _, _, _ in tqdm(loader, desc=desc, leave=False):
        images_dev = images.to(device, non_blocking=True)

        if use_tta:
            views = build_4view_tta(images_dev)
            probs_sum: torch.Tensor | None = None
            spatial_logits_orig: torch.Tensor | None = None

            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                for view_idx, view in enumerate(views):
                    outputs = model(view)
                    view_probs = F.softmax(outputs[task_name].float(), dim=1)
                    probs_sum = view_probs if probs_sum is None else (probs_sum + view_probs)
                    if view_idx == 0:
                        spatial_logits_orig = outputs["spatial_mask"].float()

            assert probs_sum is not None and spatial_logits_orig is not None
            probs = probs_sum / float(len(views))
            spatial_maps = torch.sigmoid(spatial_logits_orig).squeeze(1).cpu().numpy()
        else:
            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                outputs = model(images_dev)
            logits = outputs[task_name].float()
            probs = F.softmax(logits, dim=1)
            # Peta atensi spasial dari Auxiliary Spatial Head: (B, 12, 12) pada 384x384
            spatial_maps = torch.sigmoid(outputs["spatial_mask"].float()).squeeze(1).cpu().numpy()

        confs, preds = probs.max(dim=1)

        preds_list = preds.cpu().tolist()
        confs_list = confs.cpu().tolist()
        labels_list = labels.tolist()

        y_true.extend(labels_list)
        y_pred.extend(preds_list)

        for i in range(len(labels_list)):
            vis_pool.append(
                {
                    "image": images[i].cpu(),
                    "true_label": labels_list[i],
                    "pred_label": preds_list[i],
                    "confidence": confs_list[i],
                    "attention": spatial_maps[i],
                }
            )

    # Ambil beberapa sampel merata untuk visualisasi overlay atensi spasial
    selected: List[Dict[str, object]] = []
    if vis_pool:
        indices = np.linspace(0, len(vis_pool) - 1, num=min(max_vis_samples, len(vis_pool)), dtype=int)
        selected = [vis_pool[int(idx)] for idx in indices]

    return y_true, y_pred, selected


def plot_training_curves(history_path: Path, save_path: Path) -> None:
    """Plot grafik Train vs Val Loss, Mean Macro-F1, dan Val Macro-F1 tiap task."""
    if not history_path.is_file():
        print(f"[Warn] Training history not found at {history_path}; skipping training curves plot.")
        return

    with open(history_path, "r", encoding="utf-8") as fh:
        hist = json.load(fh)

    epochs = hist.get("epoch", [])
    if not epochs:
        return

    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Panel 1: Total Homoscedastic Loss
    axes[0].plot(epochs, hist["train_loss"], label="Train Loss", marker="o", markersize=3, linewidth=2)
    axes[0].plot(epochs, hist["val_loss"], label="Val Loss", marker="s", markersize=3, linewidth=2)
    axes[0].set_title("Multi-Task Homoscedastic Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    # Panel 2: Rata-rata Macro-F1 ketiga task
    axes[1].plot(epochs, hist["train_mean_f1"], label="Train Mean Macro-F1", marker="o", markersize=3, linewidth=2)
    axes[1].plot(epochs, hist["val_mean_f1"], label="Val Mean Macro-F1", marker="s", markersize=3, linewidth=2)
    axes[1].set_title("Average Macro-F1 (3 Tasks)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Macro-F1")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].legend()

    # Panel 3: Val Macro-F1 per task
    for tname, label in (("fruit", "Fruit"), ("leaf", "Leaf"), ("ripeness", "Ripeness")):
        key = f"val_f1_{tname}"
        if key in hist:
            axes[2].plot(epochs, hist[key], label=f"Val {label} F1", marker="o", markersize=3, linewidth=2)
    axes[2].set_title("Validation Macro-F1 per Task")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Macro-F1")
    axes[2].set_ylim(0.0, 1.05)
    axes[2].legend()

    fig.suptitle("Swin-Base (384) + SPM + Aux Spatial MTL Training Progress", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved training curves -> {save_path}")


def plot_confusion_matrix(
    y_true: List[int],
    y_pred: List[int],
    class_names: Tuple[str, ...],
    title: str,
    save_path: Path,
) -> None:
    """Simpan heatmap confusion matrix berisi jumlah sampel dan persentase per baris."""
    labels_idx = list(range(len(class_names)))
    cm = confusion_matrix(y_true, y_pred, labels=labels_idx)
    cm_sum = cm.sum(axis=1, keepdims=True)
    cm_pct = np.divide(cm.astype(np.float64), cm_sum, out=np.zeros_like(cm, dtype=np.float64), where=cm_sum > 0) * 100.0

    annot = np.empty_like(cm, dtype=object)
    for r in range(cm.shape[0]):
        for c in range(cm.shape[1]):
            annot[r, c] = f"{cm[r, c]}\n({cm_pct[r, c]:.1f}%)"

    sns.set_theme(style="white", context="notebook")
    fig_size = (6.5, 5.5) if len(class_names) <= 2 else (8.5, 7.0)
    fig, ax = plt.subplots(figsize=fig_size)
    sns.heatmap(
        cm,
        annot=annot,
        fmt="",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar=True,
        square=True,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_xlabel("Predicted Label", fontweight="bold")
    ax.set_ylabel("True Label", fontweight="bold")
    ax.set_title(title, fontweight="bold", pad=12)
    plt.xticks(rotation=20, ha="right")
    plt.yticks(rotation=0)
    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved confusion matrix -> {save_path}")


def overlay_spatial_attention(
    image_rgb: np.ndarray,
    attn_map: np.ndarray,
    alpha: float = 0.45,
) -> np.ndarray:
    """Perbesar peta atensi 12x12 ke ukuran citra (384x384) lalu gabungkan dengan heatmap JET."""
    h, w = image_rgb.shape[:2]
    attn_up = cv2.resize(attn_map.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    a_min, a_max = float(attn_up.min()), float(attn_up.max())
    if a_max - a_min > 1e-6:
        attn_norm = (attn_up - a_min) / (a_max - a_min)
    else:
        attn_norm = np.clip(attn_up, 0.0, 1.0)

    heat_uint8 = np.clip(np.round(attn_norm * 255.0), 0, 255).astype(np.uint8)
    heat_bgr = cv2.applyColorMap(heat_uint8, cv2.COLORMAP_JET)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)

    blended = (1.0 - alpha) * image_rgb.astype(np.float32) + alpha * heat_rgb.astype(np.float32)
    return np.clip(np.round(blended), 0, 255).astype(np.uint8)


def plot_spatial_attention_grid(
    vis_by_task: Dict[int, List[Dict[str, object]]],
    cfg: Config,
    save_path: Path,
) -> None:
    """Simpan grid visual 3 baris (Fruit, Leaf, Ripeness) dengan overlay atensi spasial."""
    n_cols = max((len(v) for v in vis_by_task.values()), default=0)
    if n_cols == 0:
        return

    task_titles = {
        0: "Task 0: Fruit",
        1: "Task 1: Leaf",
        2: "Task 2: Ripeness",
    }

    fig, axes = plt.subplots(3, n_cols, figsize=(4.0 * n_cols, 12.2))
    if n_cols == 1:
        axes = np.expand_dims(axes, axis=1)

    for row, tid in enumerate((0, 1, 2)):
        samples = vis_by_task.get(tid, [])
        class_names = cfg.task_classes[tid]
        for col in range(n_cols):
            ax = axes[row, col]
            if col >= len(samples):
                ax.axis("off")
                continue

            item = samples[col]
            img_rgb = denormalize_image(item["image"], cfg.imagenet_mean, cfg.imagenet_std)
            overlay = overlay_spatial_attention(img_rgb, item["attention"], alpha=0.45)

            true_name = class_names[int(item["true_label"])]
            pred_name = class_names[int(item["pred_label"])]
            conf = float(item["confidence"])
            is_correct = int(item["true_label"]) == int(item["pred_label"])
            color = "#1b7837" if is_correct else "#c51b7d"

            ax.imshow(overlay)
            ax.set_title(
                f"T: {true_name}\nP: {pred_name} ({conf * 100:.1f}%)",
                fontsize=9.5,
                color=color,
                fontweight="bold",
            )
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor(color)
                spine.set_linewidth(2.0)

            if col == 0:
                ax.set_ylabel(task_titles[tid], fontsize=11, fontweight="bold")

    fig.suptitle(
        "Sample Test Predictions + Auxiliary Spatial Attention Overlay (12x12 -> 384x384)",
        fontsize=14,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved spatial attention visualization -> {save_path}")


def parse_args() -> argparse.Namespace:
    defaults = Config()
    parser = argparse.ArgumentParser(
        description="Evaluate Swin-Base (384, Window12) Multi-Task Mangrove Model"
    )
    parser.add_argument("--data-root", type=Path, default=defaults.data_root)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Run directory to evaluate. If omitted, automatically selects the latest run in outputs/.",
    )
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--history", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--num-workers", type=int, default=defaults.num_workers)
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Dataset split seed. If omitted, automatically inherits the seed saved in the checkpoint.",
    )
    parser.add_argument(
        "--tta",
        action="store_true",
        help="Enable 4-View Test-Time Augmentation (orig, hflip, 92%% center crop, hflip crop).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    defaults = Config()

    # Tentukan folder run yang dievaluasi (otomatis pilih run terbaru jika tidak diisi)
    if args.output_dir is not None:
        run_dir = args.output_dir
    elif args.checkpoint is not None:
        run_dir = args.checkpoint.parent
    else:
        latest = find_latest_run_dir(defaults.output_dir)
        if latest is None:
            raise FileNotFoundError(
                f"No trained run with best_model.pth found under {defaults.output_dir}. "
                "Please run `python train.py` first or pass `--output-dir <run_folder>`."
            )
        run_dir = latest
        print(f"Auto-selected latest run directory: {run_dir}")

    checkpoint_path = args.checkpoint if args.checkpoint is not None else (run_dir / "best_model.pth")
    history_path = args.history if args.history is not None else (run_dir / "training_history.json")
    run_dir.mkdir(parents=True, exist_ok=True)

    device = get_device()
    print(f"Evaluating on device: {device}")

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}. Please run `python train.py` first."
        )

    # 1. Muat checkpoint dan warisi konfigurasi penting (seed, backbone, dropout, image_size)
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    ckpt_cfg = ckpt.get("config", {}) or {}
    resolved_seed = args.seed if args.seed is not None else int(ckpt_cfg.get("seed", defaults.seed))
    resolved_backbone = str(ckpt_cfg.get("backbone_name", defaults.backbone_name))
    resolved_dropout = float(ckpt_cfg.get("dropout_rate", defaults.dropout_rate))
    resolved_img_size = int(ckpt_cfg.get("image_size", defaults.image_size))

    cfg = Config(
        data_root=args.data_root,
        image_size=resolved_img_size,
        backbone_name=resolved_backbone,
        dropout_rate=resolved_dropout,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=resolved_seed,
        pretrained=False,  # Bobot dimuat dari checkpoint, tidak perlu unduh pretrained
    )
    cfg.output_dir = run_dir
    cfg.checkpoint_path = checkpoint_path
    cfg.history_path = history_path

    seed_everything(cfg.seed)
    print(
        f"Output directory: {cfg.output_dir} | Seed: {cfg.seed} | "
        f"Image Size: {cfg.image_size} | TTA: {'4-View' if args.tta else 'Off'}"
    )

    model = SwinMangroveMTL(
        backbone_name=cfg.backbone_name,
        pretrained=False,
        dropout_rate=cfg.dropout_rate,
        num_fruit_classes=len(cfg.task_classes[0]),
        num_leaf_classes=len(cfg.task_classes[1]),
        num_ripeness_classes=len(cfg.task_classes[2]),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(
        f"Loaded checkpoint from epoch {ckpt.get('epoch', '?')} "
        f"(Val Mean Macro-F1: {ckpt.get('best_mean_f1', 0.0):.4f})"
    )

    # 2. Bangun ulang split test yang persis sama secara deterministik (seed sama)
    _, _, test_by_task = build_dataset_splits(cfg)
    eval_transform = MangroveTaskTransform(cfg, is_train=False)

    # 3. Evaluasi tiap task secara terpisah lalu simpan metrik & confusion matrix
    results_summary: Dict[str, object] = {"tta": bool(args.tta)}
    vis_by_task: Dict[int, List[Dict[str, object]]] = {}
    macro_f1_scores: List[float] = []

    cm_filenames = {
        0: "cm_fruit.png",
        1: "cm_leaf.png",
        2: "cm_ripeness.png",
    }
    pretty_names = {
        0: "Task 0 — Spesies Buah Mangrove",
        1: "Task 1 — Jenis Daun Mangrove",
        2: "Task 2 — Tingkat Kematangan Mangrove",
    }

    for tid, tname in enumerate(cfg.task_names):
        test_ds = MangroveMTLDataset(test_by_task[tid], eval_transform)
        test_loader = DataLoader(
            test_ds,
            batch_size=cfg.batch_size,
            shuffle=False,
            num_workers=cfg.num_workers,
            pin_memory=(cfg.pin_memory and device.type == "cuda"),
        )

        y_true, y_pred, vis_samples = evaluate_single_task(
            model=model,
            loader=test_loader,
            task_id=tid,
            task_name=tname,
            device=device,
            use_tta=args.tta,
            use_amp=cfg.use_amp,
            max_vis_samples=4,
        )
        vis_by_task[tid] = vis_samples

        class_names = cfg.task_classes[tid]
        acc = float(accuracy_score(y_true, y_pred))
        prec = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
        rec = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
        mf1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        macro_f1_scores.append(mf1)

        results_summary[tname] = {
            "num_samples": len(y_true),
            "accuracy": acc,
            "macro_precision": prec,
            "macro_recall": rec,
            "macro_f1": mf1,
        }

        print(f"\n{'=' * 65}")
        print(f"{pretty_names[tid]} (n={len(y_true)})")
        print(f"{'=' * 65}")
        print(
            classification_report(
                y_true,
                y_pred,
                labels=list(range(len(class_names))),
                target_names=list(class_names),
                digits=4,
                zero_division=0,
            )
        )
        print(
            f"Summary -> Accuracy: {acc:.4f} | Macro Precision: {prec:.4f} | "
            f"Macro Recall: {rec:.4f} | Macro-F1: {mf1:.4f}"
        )

        plot_confusion_matrix(
            y_true=y_true,
            y_pred=y_pred,
            class_names=class_names,
            title=f"{pretty_names[tid]}\nAcc: {acc:.4f} | Macro-F1: {mf1:.4f}",
            save_path=cfg.output_dir / cm_filenames[tid],
        )

    mean_test_f1 = float(np.mean(macro_f1_scores))
    results_summary["overall"] = {"mean_macro_f1": mean_test_f1}

    print(f"\n{'=' * 65}")
    print(f"OVERALL TEST MEAN MACRO-F1 (3 TASKS): {mean_test_f1:.4f}")
    print(f"{'=' * 65}")

    metrics_path = cfg.output_dir / "test_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as fh:
        json.dump(results_summary, fh, indent=2)
    print(f"Saved test metrics -> {metrics_path}")

    # 4. Buat grafik kurva training dan visualisasi overlay atensi spasial
    plot_training_curves(cfg.history_path, cfg.output_dir / "training_curves.png")
    plot_spatial_attention_grid(vis_by_task, cfg, cfg.output_dir / "spatial_attention_samples.png")


if __name__ == "__main__":
    main()
