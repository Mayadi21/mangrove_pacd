"""Parsing dataset, preprocessing, dan augmentasi per task untuk EVA02-Base-448."""

from __future__ import annotations

import math
import os
import random
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, WeightedRandomSampler

from config import Config

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass(frozen=True)
class SampleRecord:
    image_path: Path
    label: int
    task_name: str
    xml_path: Optional[Path] = None


def _is_image_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS


def _list_direct_images(directory: Path) -> List[Path]:
    """Mengambil daftar file gambar langsung di dalam folder (tidak rekursif)."""
    if not directory.is_dir():
        raise FileNotFoundError(f"Expected class directory not found: {directory}")
    return [p for p in sorted(directory.iterdir()) if _is_image_file(p)]


def parse_voc_xml(
    xml_path: Path, img_h: int, img_w: int
) -> Tuple[np.ndarray, List[Tuple[int, int, int, int]], bool]:
    """Mengonversi anotasi XML Pascal VOC menjadi mask biner (H, W) dan daftar bbox piksel."""
    mask = np.zeros((img_h, img_w), dtype=np.float32)
    bboxes: List[Tuple[int, int, int, int]] = []
    if not xml_path.is_file():
        return mask, bboxes, False

    try:
        root = ET.parse(xml_path).getroot()
    except (ET.ParseError, OSError):
        return mask, bboxes, False

    scale_x, scale_y = 1.0, 1.0
    size_node = root.find("size")
    if size_node is not None:
        w_node = size_node.find("width")
        h_node = size_node.find("height")
        if w_node is not None and h_node is not None and w_node.text and h_node.text:
            try:
                xml_w = float(w_node.text)
                xml_h = float(h_node.text)
                if xml_w > 0 and xml_h > 0:
                    scale_x = img_w / xml_w
                    scale_y = img_h / xml_h
            except ValueError:
                pass

    for obj in root.findall("object"):
        bbox = obj.find("bndbox")
        if bbox is None:
            continue
        try:
            xmin = float(bbox.findtext("xmin", default="0")) * scale_x
            ymin = float(bbox.findtext("ymin", default="0")) * scale_y
            xmax = float(bbox.findtext("xmax", default="0")) * scale_x
            ymax = float(bbox.findtext("ymax", default="0")) * scale_y
        except ValueError:
            continue

        x1 = int(np.clip(np.floor(min(xmin, xmax)), 0, img_w))
        y1 = int(np.clip(np.floor(min(ymin, ymax)), 0, img_h))
        x2 = int(np.clip(np.ceil(max(xmin, xmax)), 0, img_w))
        y2 = int(np.clip(np.ceil(max(ymin, ymax)), 0, img_h))

        if x2 > x1 and y2 > y1:
            mask[y1:y2, x1:x2] = 1.0
            bboxes.append((x1, y1, x2, y2))

    return mask, bboxes, len(bboxes) > 0


# ---------------------------------------------------------------------------
# Helper Transformasi Geometri & Fotometri Citra + Mask
# ---------------------------------------------------------------------------

def compute_median_edge_color(image_rgb: np.ndarray, border_px: int = 4) -> Tuple[int, int, int]:
    """Menghitung warna RGB median dari 4 strip tepi terluar citra untuk padding daun."""
    h, w = image_rgb.shape[:2]
    b_h = max(1, min(border_px, h // 4 if h >= 4 else 1))
    b_w = max(1, min(border_px, w // 4 if w >= 4 else 1))

    top = image_rgb[:b_h, :, :].reshape(-1, 3)
    bottom = image_rgb[h - b_h :, :, :].reshape(-1, 3)
    left = image_rgb[:, :b_w, :].reshape(-1, 3)
    right = image_rgb[:, w - b_w :, :].reshape(-1, 3)
    edges = np.concatenate([top, bottom, left, right], axis=0)
    med = np.median(edges, axis=0)
    return (int(round(med[0])), int(round(med[1])), int(round(med[2])))


def letterbox_resize(
    image_rgb: np.ndarray,
    target_size: int = 448,
    pad_color: Tuple[int, int, int] = (0, 0, 0),
    mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Resize menjaga rasio aspek lalu menambahkan padding letterbox hingga ukuran persegi."""
    h, w = image_rgb.shape[:2]
    if h == 0 or w == 0:
        raise ValueError(f"Invalid image shape: {(h, w)}")

    scale = target_size / float(max(h, w))
    new_w = max(1, min(target_size, int(round(w * scale))))
    new_h = max(1, min(target_size, int(round(h * scale))))

    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized_img = cv2.resize(image_rgb, (new_w, new_h), interpolation=interp)

    pad_h = target_size - new_h
    pad_w = target_size - new_w
    top = pad_h // 2
    bottom = pad_h - top
    left = pad_w // 2
    right = pad_w - left

    padded_img = cv2.copyMakeBorder(
        resized_img,
        top,
        bottom,
        left,
        right,
        borderType=cv2.BORDER_CONSTANT,
        value=pad_color,
    )

    padded_mask: Optional[np.ndarray] = None
    if mask is not None:
        resized_mask = cv2.resize(mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
        padded_mask = cv2.copyMakeBorder(
            resized_mask,
            top,
            bottom,
            left,
            right,
            borderType=cv2.BORDER_CONSTANT,
            value=0.0,
        )

    return padded_img, padded_mask


def apply_bbox_roi_zoom(
    image_rgb: np.ndarray,
    mask: np.ndarray,
    bboxes: List[Tuple[int, int, int, int]],
    scale_range: Tuple[float, float] = (1.25, 1.60),
) -> Tuple[np.ndarray, np.ndarray]:
    """Memotong area ROI di sekitar gabungan bbox XML dengan skala konteks 1.25–1.60."""
    h, w = image_rgb.shape[:2]
    x1 = min(b[0] for b in bboxes)
    y1 = min(b[1] for b in bboxes)
    x2 = max(b[2] for b in bboxes)
    y2 = max(b[3] for b in bboxes)

    bw = max(1.0, float(x2 - x1))
    bh = max(1.0, float(y2 - y1))
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)

    ctx_scale = random.uniform(scale_range[0], scale_range[1])
    crop_w = bw * ctx_scale
    crop_h = bh * ctx_scale

    nx1 = int(np.clip(math.floor(cx - 0.5 * crop_w), 0, w - 1))
    ny1 = int(np.clip(math.floor(cy - 0.5 * crop_h), 0, h - 1))
    nx2 = int(np.clip(math.ceil(cx + 0.5 * crop_w), nx1 + 1, w))
    ny2 = int(np.clip(math.ceil(cy + 0.5 * crop_h), ny1 + 1, h))

    return image_rgb[ny1:ny2, nx1:nx2].copy(), mask[ny1:ny2, nx1:nx2].copy()


def _brightness_contrast_jitter(
    image_rgb: np.ndarray,
    brightness_limit: float = 0.1,
    contrast_limit: float = 0.1,
) -> np.ndarray:
    """Jitter kecerahan dan kontras ringan pada citra RGB uint8."""
    img_f = image_rgb.astype(np.float32) / 255.0
    if contrast_limit > 0:
        alpha = random.uniform(1.0 - contrast_limit, 1.0 + contrast_limit)
        mean_val = img_f.mean(axis=(0, 1), keepdims=True)
        img_f = (img_f - mean_val) * alpha + mean_val
    if brightness_limit > 0:
        beta = random.uniform(1.0 - brightness_limit, 1.0 + brightness_limit)
        img_f = img_f * beta
    return np.clip(np.round(img_f * 255.0), 0, 255).astype(np.uint8)


def _mild_color_jitter(image_rgb: np.ndarray, strength: float = 0.1) -> np.ndarray:
    """ColorJitter ringan (kecerahan, kontras, saturasi) khusus citra daun."""
    img = _brightness_contrast_jitter(image_rgb, brightness_limit=strength, contrast_limit=strength)
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
    sat_scale = random.uniform(1.0 - strength, 1.0 + strength)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * sat_scale, 0.0, 255.0)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)


def _warp_affine_constant(
    image_rgb: np.ndarray,
    angle_deg: float,
    scale: float = 1.0,
    tx_frac: float = 0.0,
    ty_frac: float = 0.0,
    fill_color: Tuple[int, int, int] = (0, 0, 0),
    mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Menerapkan transformasi affine identik pada citra dan mask dengan padding konstan."""
    h, w = image_rgb.shape[:2]
    mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle_deg, scale)
    mat[0, 2] += tx_frac * w
    mat[1, 2] += ty_frac * h

    warped_img = cv2.warpAffine(
        image_rgb,
        mat,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=fill_color,
    )
    warped_mask: Optional[np.ndarray] = None
    if mask is not None:
        warped_mask = cv2.warpAffine(
            mask,
            mat,
            (w, h),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        )
    return warped_img, warped_mask


# ---------------------------------------------------------------------------
# Pipeline Transformasi per Task (448x448)
# ---------------------------------------------------------------------------

class Eva02TaskTransform:
    """Pipeline preprocessing & augmentasi spesifik per task untuk EVA02-Base-448.

    - `fruit`: Letterbox hitam 448x448; train: H-Flip, V-Flip, Brightness/Contrast (0.1).
    - `leaf`: Letterbox warna tepi median 448x448; train: H/V-Flip, rotasi ±180°, ColorJitter (0.1).
    - `ripeness`: Tanpa Adaptive Gamma & 0% ColorJitter; train: ROI Zoom BBox (p=0.4),
      letterbox hitam (sinkron ke mask XML), H-Flip, dan RandomAffine ringan. Mask -> 32x32.
    """

    def __init__(self, cfg: Config, task_name: str, is_train: bool = True) -> None:
        self.cfg = cfg
        self.task_name = task_name
        self.is_train = is_train
        self.mean = np.array(cfg.norm_mean, dtype=np.float32).reshape(3, 1, 1)
        self.std = np.array(cfg.norm_std, dtype=np.float32).reshape(3, 1, 1)

    def __call__(
        self,
        image_rgb: np.ndarray,
        mask: Optional[np.ndarray] = None,
        bboxes: Optional[List[Tuple[int, int, int, int]]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.task_name == "fruit":
            img, msk = self._process_fruit(image_rgb)
        elif self.task_name == "leaf":
            img, msk = self._process_leaf(image_rgb)
        elif self.task_name == "ripeness":
            img, msk = self._process_ripeness(image_rgb, mask=mask, bboxes=bboxes)
        else:
            raise ValueError(f"Unsupported task_name: {self.task_name}")

        # Normalisasi statistik OpenAI CLIP EVA-02 -> tensor (3, 448, 448)
        img_chw = img.astype(np.float32).transpose(2, 0, 1) / 255.0
        img_chw = (img_chw - self.mean) / self.std
        img_tensor = torch.from_numpy(np.ascontiguousarray(img_chw))

        # Konversi mask ke tensor (1, 32, 32) float32 pada rentang [0.0, 1.0]
        if msk is None:
            mask_tensor = torch.zeros((1, self.cfg.mask_size, self.cfg.mask_size), dtype=torch.float32)
        else:
            msk_32 = cv2.resize(
                msk.astype(np.float32),
                (self.cfg.mask_size, self.cfg.mask_size),
                interpolation=cv2.INTER_AREA,
            )
            msk_32 = np.clip(msk_32, 0.0, 1.0)
            mask_tensor = torch.from_numpy(np.ascontiguousarray(msk_32)).unsqueeze(0)

        return img_tensor, mask_tensor

    def _process_fruit(self, image_rgb: np.ndarray) -> Tuple[np.ndarray, None]:
        img, _ = letterbox_resize(image_rgb, target_size=self.cfg.image_size, pad_color=(0, 0, 0))
        if self.is_train:
            if random.random() < 0.5:
                img = cv2.flip(img, 1)
            if random.random() < 0.5:
                img = cv2.flip(img, 0)
            img = _brightness_contrast_jitter(img, brightness_limit=0.1, contrast_limit=0.1)
        return img, None

    def _process_leaf(self, image_rgb: np.ndarray) -> Tuple[np.ndarray, None]:
        edge_color = compute_median_edge_color(image_rgb)
        img, _ = letterbox_resize(image_rgb, target_size=self.cfg.image_size, pad_color=edge_color)
        if self.is_train:
            if random.random() < 0.5:
                img = cv2.flip(img, 1)
            if random.random() < 0.5:
                img = cv2.flip(img, 0)
            angle = random.uniform(-180.0, 180.0)
            img, _ = _warp_affine_constant(img, angle_deg=angle, fill_color=edge_color)
            img = _mild_color_jitter(img, strength=0.1)
        return img, None

    def _process_ripeness(
        self,
        image_rgb: np.ndarray,
        mask: Optional[np.ndarray],
        bboxes: Optional[List[Tuple[int, int, int, int]]],
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        # Wajib tanpa Adaptive Gamma & 0% ColorJitter agar warna asli kematangan terjaga
        img_in = image_rgb
        msk_in = mask

        if (
            self.is_train
            and msk_in is not None
            and bboxes
            and random.random() < self.cfg.roi_zoom_prob
        ):
            img_in, msk_in = apply_bbox_roi_zoom(
                img_in,
                msk_in,
                bboxes=bboxes,
                scale_range=self.cfg.roi_zoom_scale_range,
            )

        img, msk = letterbox_resize(
            img_in,
            target_size=self.cfg.image_size,
            pad_color=(0, 0, 0),
            mask=msk_in,
        )

        if self.is_train:
            if random.random() < 0.5:
                img = cv2.flip(img, 1)
                if msk is not None:
                    msk = cv2.flip(msk, 1)

            angle = random.uniform(-10.0, 10.0)
            scale = random.uniform(0.95, 1.05)
            tx = random.uniform(-0.05, 0.05)
            ty = random.uniform(-0.05, 0.05)
            img, msk = _warp_affine_constant(
                img,
                angle_deg=angle,
                scale=scale,
                tx_frac=tx,
                ty_frac=ty,
                fill_color=(0, 0, 0),
                mask=msk,
            )

        return img, msk


def denormalize_image(
    tensor: torch.Tensor,
    mean: Tuple[float, float, float] = (0.48145466, 0.4578275, 0.40821073),
    std: Tuple[float, float, float] = (0.26862954, 0.26130258, 0.27577711),
) -> np.ndarray:
    """Mengembalikan tensor ternormalisasi (3, H, W) ke citra RGB uint8 (H, W, 3)."""
    img = tensor.detach().cpu().numpy().transpose(1, 2, 0)
    mean_arr = np.array(mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.array(std, dtype=np.float32).reshape(1, 1, 3)
    img = img * std_arr + mean_arr
    return np.clip(np.round(img * 255.0), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Pembagian Split Deterministik per Task (seed=42, Bebas Data Leakage)
# ---------------------------------------------------------------------------

def build_task_splits(
    cfg: Config, task_name: str
) -> Tuple[List[SampleRecord], List[SampleRecord], List[SampleRecord]]:
    """Membangun split train, val, dan test secara stratified untuk satu task."""
    task_dir = cfg.get_task_dir(task_name)
    classes = cfg.task_classes[task_name]

    if task_name == "fruit":
        train_pool: List[SampleRecord] = []
        for cls_idx, cls_name in enumerate(classes):
            for img_path in _list_direct_images(task_dir / "data_train" / cls_name):
                train_pool.append(SampleRecord(img_path, cls_idx, "fruit"))
        train_s, val_s = train_test_split(
            train_pool,
            test_size=cfg.val_ratio_from_train,
            stratify=[s.label for s in train_pool],
            random_state=cfg.seed,
        )
        test_s: List[SampleRecord] = []
        for cls_idx, cls_name in enumerate(classes):
            for img_path in _list_direct_images(task_dir / "data_test" / cls_name):
                test_s.append(SampleRecord(img_path, cls_idx, "fruit"))
        return list(train_s), list(val_s), test_s

    if task_name == "leaf":
        # Hanya pakai 100% citra asli — abaikan subfolder `augmented/` demi mencegah kebocoran data
        originals: List[SampleRecord] = []
        for cls_idx, cls_name in enumerate(classes):
            cls_dir = task_dir / cls_name
            for entry in sorted(os.scandir(cls_dir), key=lambda e: e.name):
                if entry.is_dir():
                    continue
                img_path = Path(entry.path)
                if not _is_image_file(img_path):
                    continue
                assert "augmented" not in [p.lower() for p in img_path.parts], (
                    f"Forbidden augmented file detected: {img_path}"
                )
                originals.append(SampleRecord(img_path, cls_idx, "leaf"))

        temp_ratio = cfg.leaf_val_ratio + cfg.leaf_test_ratio
        train_s, temp_s = train_test_split(
            originals,
            test_size=temp_ratio,
            stratify=[s.label for s in originals],
            random_state=cfg.seed,
        )
        rel_test_ratio = cfg.leaf_test_ratio / temp_ratio
        val_s, test_s = train_test_split(
            temp_s,
            test_size=rel_test_ratio,
            stratify=[s.label for s in temp_s],
            random_state=cfg.seed,
        )
        return list(train_s), list(val_s), list(test_s)

    if task_name == "ripeness":
        train_pool = []
        for cls_idx, cls_name in enumerate(classes):
            cls_dir = task_dir / "data_train" / cls_name
            for img_path in _list_direct_images(cls_dir):
                cand_xml = img_path.with_suffix(".xml")
                xml_path = cand_xml if cand_xml.is_file() else None
                train_pool.append(SampleRecord(img_path, cls_idx, "ripeness", xml_path=xml_path))
        train_s, val_s = train_test_split(
            train_pool,
            test_size=cfg.val_ratio_from_train,
            stratify=[s.label for s in train_pool],
            random_state=cfg.seed,
        )
        test_s = []
        for cls_idx, cls_name in enumerate(classes):
            cls_dir = task_dir / "data_test" / cls_name
            for img_path in _list_direct_images(cls_dir):
                test_s.append(SampleRecord(img_path, cls_idx, "ripeness", xml_path=None))
        return list(train_s), list(val_s), test_s

    raise ValueError(f"Unknown task_name: {task_name}")


def summarize_task_splits(
    task_name: str,
    train_samples: List[SampleRecord],
    val_samples: List[SampleRecord],
    test_samples: List[SampleRecord],
) -> str:
    tr_c = dict(sorted(Counter(s.label for s in train_samples).items()))
    va_c = dict(sorted(Counter(s.label for s in val_samples).items()))
    te_c = dict(sorted(Counter(s.label for s in test_samples).items()))
    extra = ""
    if task_name == "ripeness":
        tr_m = sum(1 for s in train_samples if s.xml_path is not None)
        va_m = sum(1 for s in val_samples if s.xml_path is not None)
        extra = f" | XML masks: train={tr_m}/{len(train_samples)}, val={va_m}/{len(val_samples)}, test=0/{len(test_samples)}"
    elif task_name == "leaf":
        extra = " | 100% original images only (augmented/ ignored)"
    return (
        f"Task [{task_name}] splits -> "
        f"train={len(train_samples)} {tr_c} | "
        f"val={len(val_samples)} {va_c} | "
        f"test={len(test_samples)} {te_c}{extra}"
    )


class MangroveSingleTaskDataset(Dataset):
    """Dataset single-task mengembalikan (image[3,448,448], label, mask[1,32,32], has_mask)."""

    def __init__(self, samples: List[SampleRecord], transform: Eva02TaskTransform) -> None:
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(
        self, index: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        rec = self.samples[index]

        # Baca lewat np.fromfile + imdecode agar aman pada path Windows/Unicode
        raw_bytes = np.fromfile(str(rec.image_path), dtype=np.uint8)
        img_bgr = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise RuntimeError(f"Failed to read image: {rec.image_path}")
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        raw_mask: Optional[np.ndarray] = None
        bboxes: Optional[List[Tuple[int, int, int, int]]] = None
        has_mask = False

        if rec.task_name == "ripeness" and rec.xml_path is not None:
            h, w = img_rgb.shape[:2]
            parsed_mask, parsed_bboxes, has_mask = parse_voc_xml(rec.xml_path, img_h=h, img_w=w)
            if has_mask:
                raw_mask = parsed_mask
                bboxes = parsed_bboxes

        img_tensor, mask_tensor = self.transform(img_rgb, mask=raw_mask, bboxes=bboxes)
        if has_mask and float(mask_tensor.sum().item()) <= 0.0:
            has_mask = False

        return (
            img_tensor,
            torch.tensor(rec.label, dtype=torch.long),
            mask_tensor,
            torch.tensor(has_mask, dtype=torch.bool),
        )


def create_class_balanced_sampler(samples: List[SampleRecord]) -> WeightedRandomSampler:
    """Membuat WeightedRandomSampler untuk menyeimbangkan kelas (dipakai pada task `fruit`)."""
    counts = Counter(s.label for s in samples)
    weights = np.array([1.0 / counts[s.label] for s in samples], dtype=np.float64)
    weights = weights / weights.sum()
    return WeightedRandomSampler(
        weights=torch.from_numpy(weights),
        num_samples=len(samples),
        replacement=True,
    )


def compute_class_weights(samples: List[SampleRecord], num_classes: int) -> torch.Tensor:
    """Menghitung bobot kelas inverse-frequency ternormalisasi untuk FocalLoss."""
    counts = Counter(s.label for s in samples)
    total = float(len(samples))
    weights = torch.zeros(num_classes, dtype=torch.float32)
    for c in range(num_classes):
        cnt = max(1, counts.get(c, 0))
        weights[c] = total / (num_classes * cnt)
    return weights
