"""Skrip evaluasi dan TTA spesifik task untuk model Single-Task EVA02-Base-448."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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
    roc_auc_score,
)
from torch.utils.data import DataLoader
from tqdm import tqdm

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from config import Config, find_latest_task_run_dir, get_device, seed_everything
from src.dataset import (
    Eva02TaskTransform,
    MangroveSingleTaskDataset,
    build_task_splits,
    denormalize_image,
)
from src.model import Eva02MangroveModel


def build_tta_views(
    images: torch.Tensor, task_name: str, crop_margin: float = 0.04
) -> List[torch.Tensor]:
    """Membentuk view TTA sesuai task:
    - `fruit` & `leaf`: 2-View TTA (Original, H-Flip)
    - `ripeness`: 4-View TTA (Original, H-Flip, 92% Center Crop -> Resize 448, Crop + H-Flip)
    """
    view_orig = images
    view_hflip = torch.flip(images, dims=[3])
    if task_name in ("fruit", "leaf"):
        return [view_orig, view_hflip]

    _, _, h, w = images.shape
    dy = int(round(h * crop_margin))
    dx = int(round(w * crop_margin))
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
def run_task_inference(
    model: Eva02MangroveModel,
    loader: DataLoader,
    task_name: str,
    device: torch.device,
    use_tta: bool = False,
    use_amp: bool = True,
    max_vis_samples: int = 8,
) -> Tuple[List[int], List[int], np.ndarray, List[Dict[str, object]]]:
    """Menjalankan inferensi pada test DataLoader satu task dengan opsi TTA."""
    model.eval()
    amp_enabled = use_amp and device.type == "cuda"

    y_true: List[int] = []
    y_pred: List[int] = []
    prob_chunks: List[np.ndarray] = []
    vis_pool: List[Dict[str, object]] = []

    tta_label = (
        f" + {'4-View' if task_name == 'ripeness' else '2-View'} TTA" if use_tta else ""
    )
    desc = f"Eval [{task_name}{tta_label}]"

    for images, labels, _, _ in tqdm(loader, desc=desc, leave=False):
        images_dev = images.to(device, non_blocking=True)

        if use_tta:
            views = build_tta_views(images_dev, task_name=task_name)
            probs_sum: Optional[torch.Tensor] = None
            spatial_orig: Optional[torch.Tensor] = None

            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                for idx, view in enumerate(views):
                    outputs = model(view)
                    logits = outputs["logits"]
                    assert logits is not None
                    v_probs = F.softmax(logits.float(), dim=1)
                    probs_sum = v_probs if probs_sum is None else (probs_sum + v_probs)
                    if idx == 0 and outputs["spatial_mask"] is not None:
                        spatial_orig = outputs["spatial_mask"].float()

            assert probs_sum is not None
            probs = probs_sum / float(len(views))
            spatial_maps = (
                torch.sigmoid(spatial_orig).squeeze(1).cpu().numpy()
                if spatial_orig is not None
                else None
            )
        else:
            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                outputs = model(images_dev)
            logits = outputs["logits"]
            assert logits is not None
            probs = F.softmax(logits.float(), dim=1)
            spatial_maps = (
                torch.sigmoid(outputs["spatial_mask"].float()).squeeze(1).cpu().numpy()
                if outputs["spatial_mask"] is not None
                else None
            )

        confs, preds = probs.max(dim=1)
        preds_list = preds.cpu().tolist()
        confs_list = confs.cpu().tolist()
        labels_list = labels.tolist()

        y_true.extend(labels_list)
        y_pred.extend(preds_list)
        prob_chunks.append(probs.cpu().numpy())

        if spatial_maps is not None:
            for i in range(len(labels_list)):
                vis_pool.append(
                    {
                        "image": images[i].cpu(),
                        "true_label": labels_list[i],
                        "pred_label": preds_list[i],
                        "confidence": confs_list[i],
                        "attention": spatial_maps[i],  # Peta perhatian (32, 32)
                    }
                )

    y_prob = np.concatenate(prob_chunks, axis=0)
    selected_vis: List[Dict[str, object]] = []
    if vis_pool:
        indices = np.linspace(
            0, len(vis_pool) - 1, num=min(max_vis_samples, len(vis_pool)), dtype=int
        )
        selected_vis = [vis_pool[int(idx)] for idx in indices]

    return y_true, y_pred, y_prob, selected_vis


def plot_training_curves(history_path: Path, task_name: str, save_path: Path) -> None:
    """Memplot kurva Loss dan Macro-F1 (Train vs Val EMA) untuk satu task."""
    if not history_path.is_file():
        print(f"[Warn] History not found at {history_path}; skipping training curves.")
        return

    with open(history_path, "r", encoding="utf-8") as fh:
        hist = json.load(fh)
    epochs = hist.get("epoch", [])
    if not epochs:
        return

    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].plot(epochs, hist["train_loss"], label="Train Loss", marker="o", markersize=3, linewidth=2)
    axes[0].plot(epochs, hist["val_loss"], label="Val (EMA) Loss", marker="s", markersize=3, linewidth=2)
    axes[0].set_title(f"[{task_name.upper()}] Loss Curve")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    axes[1].plot(epochs, hist["train_f1"], label="Train Macro-F1", marker="o", markersize=3, linewidth=2)
    axes[1].plot(epochs, hist["val_f1"], label="Val (EMA) Macro-F1", marker="s", markersize=3, linewidth=2)
    axes[1].set_title(f"[{task_name.upper()}] Macro-F1 Curve")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Macro-F1")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].legend()

    fig.suptitle(f"EVA02-Base-448 Training Progress — {task_name.upper()}", fontsize=13, fontweight="bold")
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
) -> np.ndarray:
    """Memplot dan menyimpan confusion matrix dengan jumlah sampel dan persentase per baris."""
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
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
    return cm


def overlay_spatial_attention(
    image_rgb: np.ndarray,
    attn_map: np.ndarray,
    alpha: float = 0.45,
) -> np.ndarray:
    """Memperbesar peta perhatian 32x32 ke 448x448 lalu menumpuknya sebagai heatmap JET."""
    h, w = image_rgb.shape[:2]
    attn_up = cv2.resize(attn_map.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    a_min, a_max = float(attn_up.min()), float(attn_up.max())
    attn_norm = (attn_up - a_min) / (a_max - a_min) if (a_max - a_min) > 1e-6 else np.clip(attn_up, 0.0, 1.0)

    heat_uint8 = np.clip(np.round(attn_norm * 255.0), 0, 255).astype(np.uint8)
    heat_rgb = cv2.cvtColor(cv2.applyColorMap(heat_uint8, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    blended = (1.0 - alpha) * image_rgb.astype(np.float32) + alpha * heat_rgb.astype(np.float32)
    return np.clip(np.round(blended), 0, 255).astype(np.uint8)


def plot_ripeness_spatial_attention(
    vis_samples: List[Dict[str, object]],
    cfg: Config,
    save_path: Path,
) -> None:
    """Menyimpan grid visualisasi overlay perhatian spasial 32x32 -> 448x448 untuk task `ripeness`."""
    if not vis_samples:
        return

    n = len(vis_samples)
    n_cols = min(4, n)
    n_rows = int(np.ceil(n / n_cols))
    class_names = cfg.task_classes["ripeness"]

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.2 * n_cols, 4.4 * n_rows))
    axes_arr = np.atleast_2d(axes)

    for idx in range(n_rows * n_cols):
        r, c = divmod(idx, n_cols)
        ax = axes_arr[r, c]
        if idx >= n:
            ax.axis("off")
            continue

        item = vis_samples[idx]
        img_rgb = denormalize_image(item["image"], cfg.norm_mean, cfg.norm_std)
        overlay = overlay_spatial_attention(img_rgb, item["attention"], alpha=0.45)

        t_name = class_names[int(item["true_label"])]
        p_name = class_names[int(item["pred_label"])]
        conf = float(item["confidence"])
        correct = int(item["true_label"]) == int(item["pred_label"])
        color = "#1b7837" if correct else "#c51b7d"

        ax.imshow(overlay)
        ax.set_title(f"T: {t_name}\nP: {p_name} ({conf * 100:.1f}%)", fontsize=9.5, color=color, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor(color)
            spine.set_linewidth(2.0)

    fig.suptitle(
        "Ripeness Test Predictions + Active Spatial Gating Attention (32x32 -> 448x448)",
        fontsize=13,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved spatial attention visualization -> {save_path}")


def evaluate_task(
    task_name: str,
    args: argparse.Namespace,
    defaults: Config,
) -> Dict[str, object]:
    """Mengevaluasi satu model EVA02-Base-448 terlatih lalu menyimpan metrik dan plot."""
    if args.output_dir is not None and args.task != "all":
        run_dir = args.output_dir
    elif args.checkpoint is not None and args.task != "all":
        run_dir = args.checkpoint.parent
    else:
        latest = find_latest_task_run_dir(defaults.output_dir, task_name)
        if latest is None:
            raise FileNotFoundError(
                f"No trained run found for task '{task_name}' under {defaults.output_dir}. "
                f"Run `python train.py --task {task_name}` first."
            )
        run_dir = latest

    checkpoint_path = (
        args.checkpoint if (args.checkpoint is not None and args.task != "all") else (run_dir / "best_model.pth")
    )
    history_path = run_dir / "training_history.json"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    device = get_device()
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
        pretrained=False,
    )
    seed_everything(cfg.seed)

    num_classes = cfg.get_num_classes(task_name)
    model = Eva02MangroveModel(
        task_name=task_name,
        num_classes=num_classes,
        backbone_name=cfg.backbone_name,
        pretrained=False,
        dropout_rate=cfg.dropout_rate,
    ).to(device)

    # Prioritaskan bobot EMA untuk inferensi kecuali flag --use-raw diaktifkan
    use_ema = (not args.use_raw) and ("ema_state_dict" in ckpt)
    state_dict = ckpt["ema_state_dict"] if use_ema else ckpt["model_state_dict"]
    model.load_state_dict(state_dict)
    model.eval()

    tta_views = (4 if task_name == "ripeness" else 2) if args.tta else 1
    print(f"\n{'=' * 70}")
    print(
        f"EVALUATING [{task_name.upper()}] | Dir: {run_dir.name} | "
        f"Weights: {'EMA' if use_ema else 'Raw'} (Ep {ckpt.get('epoch', '?')}) | "
        f"TTA: {f'{tta_views}-View' if args.tta else 'Off'}"
    )
    print(f"{'=' * 70}")

    _, _, test_samples = build_task_splits(cfg, task_name)
    test_ds = MangroveSingleTaskDataset(
        test_samples, Eva02TaskTransform(cfg, task_name=task_name, is_train=False)
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=(cfg.pin_memory and device.type == "cuda"),
    )

    y_true, y_pred, y_prob, vis_samples = run_task_inference(
        model=model,
        loader=test_loader,
        task_name=task_name,
        device=device,
        use_tta=args.tta,
        use_amp=cfg.use_amp,
        max_vis_samples=8,
    )

    class_names = cfg.task_classes[task_name]
    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    rec = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    mf1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    if num_classes == 2:
        roc_auc = float(roc_auc_score(y_true, y_prob[:, 1]))
    else:
        roc_auc = float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro"))

    print(
        classification_report(
            y_true,
            y_pred,
            labels=list(range(num_classes)),
            target_names=list(class_names),
            digits=4,
            zero_division=0,
        )
    )
    print(
        f"Summary [{task_name}] -> Acc: {acc:.4f} | Macro-F1: {mf1:.4f} | "
        f"Prec: {prec:.4f} | Rec: {rec:.4f} | ROC-AUC: {roc_auc:.4f}"
    )

    cm = plot_confusion_matrix(
        y_true=y_true,
        y_pred=y_pred,
        class_names=class_names,
        title=f"EVA02-Base-448 — {task_name.upper()}\nAcc: {acc:.4f} | Macro-F1: {mf1:.4f}",
        save_path=run_dir / f"cm_{task_name}.png",
    )
    plot_training_curves(history_path, task_name, run_dir / "training_curves.png")
    if task_name == "ripeness":
        plot_ripeness_spatial_attention(vis_samples, cfg, run_dir / "spatial_attention_samples.png")

    metrics: Dict[str, object] = {
        "task": task_name,
        "tta": bool(args.tta),
        "tta_views": tta_views,
        "weights": "ema" if use_ema else "raw",
        "best_epoch": ckpt.get("epoch"),
        "num_samples": len(y_true),
        "accuracy": acc,
        "macro_precision": prec,
        "macro_recall": rec,
        "macro_f1": mf1,
        "roc_auc": roc_auc,
        "confusion_matrix": cm.tolist(),
    }

    metrics_path = run_dir / "test_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)
    print(f"Saved test metrics -> {metrics_path}")

    return metrics


def parse_args() -> argparse.Namespace:
    """Mengurai argumen baris perintah untuk evaluasi single-task."""
    defaults = Config()
    parser = argparse.ArgumentParser(
        description="Evaluate EVA02-Base-448 Single-Task Mangrove Models"
    )
    parser.add_argument(
        "--task",
        type=str,
        choices=("fruit", "leaf", "ripeness", "all"),
        default="all",
        help="Evaluate a single task or all three tasks.",
    )
    parser.add_argument("--data-root", type=Path, default=defaults.data_root)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--num-workers", type=int, default=defaults.num_workers)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--tta",
        action="store_true",
        help="Enable TTA (2-View for fruit/leaf, 4-View for ripeness).",
    )
    parser.add_argument(
        "--use-raw",
        action="store_true",
        help="Evaluate raw model weights instead of EMA weights.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    defaults = Config()
    tasks = list(defaults.task_names) if args.task == "all" else [args.task]

    all_results: Dict[str, object] = {"tta": bool(args.tta)}
    accs: List[float] = []
    f1s: List[float] = []

    for tname in tasks:
        res = evaluate_task(tname, args, defaults)
        all_results[tname] = res
        accs.append(float(res["accuracy"]))
        f1s.append(float(res["macro_f1"]))

    if len(tasks) > 1:
        mean_acc = float(np.mean(accs))
        mean_f1 = float(np.mean(f1s))
        all_results["overall"] = {
            "mean_accuracy": mean_acc,
            "mean_macro_f1": mean_f1,
        }
        print(f"\n{'=' * 70}")
        print(f"COMBINED 3-TASK SUMMARY (TTA={'ON' if args.tta else 'OFF'})")
        print(f"  Mean Accuracy : {mean_acc * 100:.2f}% ({mean_acc:.4f})")
        print(f"  Mean Macro-F1 : {mean_f1:.4f}")
        print(f"{'=' * 70}")

        defaults.output_dir.mkdir(parents=True, exist_ok=True)
        combined_path = defaults.output_dir / "combined_test_metrics.json"
        with open(combined_path, "w", encoding="utf-8") as fh:
            json.dump(all_results, fh, indent=2)
        print(f"Saved combined summary -> {combined_path}")


if __name__ == "__main__":
    main()
