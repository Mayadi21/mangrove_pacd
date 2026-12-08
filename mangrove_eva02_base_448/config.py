"""Konfigurasi path dan hyperparameter untuk model Single-Task EVA02-Base-448."""

from __future__ import annotations

import os
import random
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch


@dataclass
class Config:
    # Path direktori proyek dan dataset
    project_root: Path = Path(__file__).resolve().parent
    data_root: Path = Path(r"C:\231402046\tubes_pacd\data_tubes")
    output_dir: Path = field(init=False)

    # Subfolder dataset untuk masing-masing task
    task_dir_names: Dict[str, str] = field(
        default_factory=lambda: {
            "fruit": "data_buah_mangrove",
            "leaf": "data_daun_mangrove",
            "ripeness": "dataset_kematangan_mangrove",
        }
    )

    # Metadata task dan daftar nama kelas
    task_names: Tuple[str, str, str] = ("fruit", "leaf", "ripeness")
    task_classes: Dict[str, Tuple[str, ...]] = field(
        default_factory=lambda: {
            "fruit": ("Mucronata", "Stylosa"),
            "leaf": (
                "Bruguiera gymnorhiza",
                "Lumnitzera racemosa",
                "Rhizopora apiculata",
                "Rhizopora mucronata",
            ),
            "ripeness": ("1 Mentah", "2 Setengah Matang"),
        }
    )

    # Rasio split (seed=42 konsisten, bebas data leakage; leaf hanya pakai citra asli)
    val_ratio_from_train: float = 0.15
    leaf_train_ratio: float = 0.70
    leaf_val_ratio: float = 0.15
    leaf_test_ratio: float = 0.15

    # Preprocessing: input 448x448 & normalisasi OpenAI CLIP sesuai bawaan EVA-02
    image_size: int = 448
    mask_size: int = 32  # Grid patch 448 / 14 = 32x32
    norm_mean: Tuple[float, float, float] = (0.48145466, 0.4578275, 0.40821073)
    norm_std: Tuple[float, float, float] = (0.26862954, 0.26130258, 0.27577711)

    # Augmentasi ROI Zoom berbasis BBox XML (khusus task ripeness)
    roi_zoom_prob: float = 0.4
    roi_zoom_scale_range: Tuple[float, float] = (1.25, 1.60)

    # Konfigurasi backbone dan regularisasi
    backbone_name: str = "eva02_base_patch14_448.mim_in22k_ft_in22k_in1k"
    pretrained: bool = True
    dropout_rate: float = 0.3

    # Hyperparameter loss per task
    label_smoothing: float = 0.05  # Untuk fruit & leaf (CrossEntropy)
    focal_gamma: float = 2.0       # Untuk ripeness (Focal Loss)
    aux_spatial_weight: float = 0.25  # Bobot loss spasial ripeness: 0.25 * (BCE + Dice)

    # Hyperparameter training (effective batch size = batch_size * grad_accum_steps = 16)
    seed: int = 42
    batch_size: int = 8
    grad_accum_steps: int = 2
    num_epochs: int = 30
    backbone_lr: float = 1.5e-5
    head_lr: float = 1.5e-4
    weight_decay: float = 1e-2
    warmup_epochs: int = 2
    warmup_start_factor: float = 0.1
    eta_min: float = 1e-6
    grad_clip_max_norm: float = 1.0
    ema_decay: float = 0.995
    early_stopping_patience: int = 8
    num_workers: int = 4
    pin_memory: bool = True
    use_amp: bool = True

    def __post_init__(self) -> None:
        self.output_dir = self.project_root / "outputs"

    def get_task_dir(self, task_name: str) -> Path:
        """Mengembalikan path folder dataset untuk task tertentu."""
        if task_name not in self.task_dir_names:
            raise ValueError(f"Unknown task '{task_name}'. Expected one of {self.task_names}.")
        return self.data_root / self.task_dir_names[task_name]

    def get_num_classes(self, task_name: str) -> int:
        """Mengembalikan jumlah kelas target pada task tertentu."""
        return len(self.task_classes[task_name])


def seed_everything(seed: int = 42) -> None:
    """Mengunci random seed di Python, NumPy, dan PyTorch demi reprodusibilitas."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def get_device() -> torch.device:
    """Mengembalikan device CUDA jika GPU tersedia, selain itu CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _sanitize_name(name: str) -> str:
    """Membersihkan karakter tidak aman agar nama folder eksperimen valid."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name.strip()).strip("_")
    return cleaned


def build_task_run_dir(
    base_output_dir: Path,
    task_name: str,
    exp_name: Optional[str] = None,
) -> Path:
    """Membuat path folder run unik per task: outputs/<timestamp>[_<exp_name>]_<task>/."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    parts = [timestamp]
    if exp_name:
        safe = _sanitize_name(exp_name)
        if safe:
            parts.append(safe)
    parts.append(task_name)

    base_name = "_".join(parts)
    candidate = base_output_dir / base_name
    suffix = 2
    while candidate.exists():
        candidate = base_output_dir / f"{base_name}_{suffix}"
        suffix += 1
    return candidate


def record_latest_task_run(base_output_dir: Path, task_name: str, run_dir: Path) -> None:
    """Menyimpan penunjuk folder run terbaru untuk `task_name` di outputs/."""
    base_output_dir.mkdir(parents=True, exist_ok=True)
    marker = base_output_dir / f"latest_{task_name}.txt"
    marker.write_text(str(run_dir.resolve()), encoding="utf-8")


def find_latest_task_run_dir(base_output_dir: Path, task_name: str) -> Optional[Path]:
    """Mencari folder run terbaru untuk `task_name` yang berisi `best_model.pth`."""
    marker = base_output_dir / f"latest_{task_name}.txt"
    if marker.is_file():
        recorded = marker.read_text(encoding="utf-8").strip()
        if recorded:
            rec_path = Path(recorded)
            if not rec_path.is_absolute():
                rec_path = (base_output_dir.parent / rec_path).resolve()
            if (rec_path / "best_model.pth").is_file():
                return rec_path

    # Fallback: cari folder berakhiran _<task_name> terbaru berdasarkan mtime checkpoint
    if base_output_dir.is_dir():
        candidates = [
            d
            for d in base_output_dir.iterdir()
            if d.is_dir()
            and d.name.endswith(f"_{task_name}")
            and (d / "best_model.pth").is_file()
        ]
        if candidates:
            candidates.sort(key=lambda d: (d / "best_model.pth").stat().st_mtime, reverse=True)
            return candidates[0]

    return None
