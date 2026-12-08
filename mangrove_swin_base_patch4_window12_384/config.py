"""Konfigurasi hyperparameter dan utilitas direktori untuk Swin-Base 384 MTL Mangrove."""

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
    # Lokasi direktori utama
    project_root: Path = Path(__file__).resolve().parent
    data_root: Path = Path(r"C:\231402046\tubes_pacd\data_tubes")
    output_dir: Path = field(init=False)
    checkpoint_path: Path = field(init=False)
    history_path: Path = field(init=False)

    # Nama subfolder dataset per task
    fruit_dir_name: str = "data_buah_mangrove"
    leaf_dir_name: str = "data_daun_mangrove"
    ripeness_dir_name: str = "dataset_kematangan_mangrove"

    # Metadata task dan daftar kelas (urutan = indeks label)
    task_names: Tuple[str, str, str] = ("fruit", "leaf", "ripeness")
    task_classes: Dict[int, Tuple[str, ...]] = field(
        default_factory=lambda: {
            0: ("Mucronata", "Stylosa"),
            1: (
                "Bruguiera gymnorhiza",
                "Lumnitzera racemosa",
                "Rhizopora apiculata",
                "Rhizopora mucronata",
            ),
            2: ("1 Mentah", "2 Setengah Matang"),
        }
    )

    # Rasio pembagian data (stratified)
    val_ratio_from_train: float = 0.15  # Val 15% diambil dari data_train (Task 0 & 2)
    leaf_train_ratio: float = 0.70      # Split 70/15/15 dari citra asli (Task 1)
    leaf_val_ratio: float = 0.15
    leaf_test_ratio: float = 0.15
    use_leaf_augmented: bool = True     # Sertakan augmented/ khusus induk train (bebas leakage)

    # Parameter pra-pemrosesan citra (384x384 untuk Swin-Base Window12)
    image_size: int = 384
    imagenet_mean: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    imagenet_std: Tuple[float, float, float] = (0.229, 0.224, 0.225)
    gamma_target_luma: float = 0.50
    gamma_min: float = 0.75
    gamma_max: float = 1.35

    # Pengaturan arsitektur model
    backbone_name: str = "swin_base_patch4_window12_384.ms_in22k_ft_in1k"
    pretrained: bool = True
    dropout_rate: float = 0.3

    # Hyperparameter training (dioptimalkan untuk RTX 5080 16GB + AMP pada 384x384)
    seed: int = 42
    batch_size: int = 16
    num_epochs: int = 50
    lr: float = 3e-5
    weight_decay: float = 1e-2
    scheduler_t0: int = 12
    scheduler_t_mult: int = 1
    grad_clip_max_norm: float = 1.0
    early_stopping_patience: int = 12
    num_workers: int = 4
    pin_memory: bool = True
    use_amp: bool = True

    def __post_init__(self) -> None:
        self.output_dir = self.project_root / "outputs"
        self.checkpoint_path = self.output_dir / "best_model.pth"
        self.history_path = self.output_dir / "training_history.json"

    @property
    def num_classes_per_task(self) -> Dict[str, int]:
        return {
            self.task_names[tid]: len(classes)
            for tid, classes in self.task_classes.items()
        }

    def get_task_dir(self, task_id: int) -> Path:
        mapping = {
            0: self.data_root / self.fruit_dir_name,
            1: self.data_root / self.leaf_dir_name,
            2: self.data_root / self.ripeness_dir_name,
        }
        return mapping[task_id]


def seed_everything(seed: int = 42) -> None:
    """Kunci random seed Python, NumPy, dan PyTorch agar hasil eksperimen konsisten."""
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
    """Gunakan GPU CUDA jika tersedia, selain itu fallback ke CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _format_num_tag(value: float) -> str:
    """Format angka hyperparameter secara ringkas untuk nama folder (mis. 3e-5, 0.01)."""
    return f"{value:g}".replace("+", "")


def _sanitize_name(name: str) -> str:
    """Bersihkan karakter non-alfanumerik pada label eksperimen agar aman sebagai nama folder."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name.strip()).strip("_")
    return cleaned


def build_run_dir(
    base_output_dir: Path,
    cfg: Config,
    exp_name: Optional[str] = None,
) -> Path:
    """Buat path folder output unik berisi timestamp dan ringkasan hyperparameter."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    param_tag = (
        f"ep{cfg.num_epochs}_bs{cfg.batch_size}"
        f"_lr{_format_num_tag(cfg.lr)}_wd{_format_num_tag(cfg.weight_decay)}"
        f"_s{cfg.seed}"
    )
    if cfg.use_leaf_augmented:
        param_tag += "_leafaug"
    if not cfg.pretrained:
        param_tag += "_nopre"

    parts = [timestamp]
    if exp_name:
        safe_exp = _sanitize_name(exp_name)
        if safe_exp:
            parts.append(safe_exp)
    parts.append(param_tag)

    base_name = "_".join(parts)
    candidate = base_output_dir / base_name
    suffix = 2
    while candidate.exists():
        candidate = base_output_dir / f"{base_name}_{suffix}"
        suffix += 1
    return candidate


def find_latest_run_dir(base_output_dir: Path) -> Optional[Path]:
    """Cari folder eksperimen terbaru di outputs/ yang sudah memiliki best_model.pth."""
    latest_marker = base_output_dir / "latest_run.txt"
    if latest_marker.is_file():
        recorded = latest_marker.read_text(encoding="utf-8").strip()
        if recorded:
            rec_path = Path(recorded)
            if not rec_path.is_absolute():
                rec_path = (base_output_dir.parent / rec_path).resolve()
            if (rec_path / "best_model.pth").is_file():
                return rec_path

    if base_output_dir.is_dir():
        run_dirs = [
            d
            for d in base_output_dir.iterdir()
            if d.is_dir() and (d / "best_model.pth").is_file()
        ]
        if run_dirs:
            run_dirs.sort(key=lambda d: (d / "best_model.pth").stat().st_mtime, reverse=True)
            return run_dirs[0]

    # Fallback jika struktur outputs/ masih flat (tanpa subfolder run)
    if (base_output_dir / "best_model.pth").is_file():
        return base_output_dir

    return None
