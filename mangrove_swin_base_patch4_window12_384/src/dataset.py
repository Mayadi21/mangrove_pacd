"""Unified Multi-Task Dataset, Pascal VOC XML mask parser, and balanced sampler."""

from __future__ import annotations

import os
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
from src.transforms import MangroveTaskTransform

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass(frozen=True)
class SampleRecord:
    image_path: Path
    label: int
    task_id: int
    xml_path: Optional[Path] = None


def _is_image_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS


def _list_direct_images(directory: Path) -> List[Path]:
    """List image files directly inside `directory` (non-recursive; ignores subfolders)."""
    if not directory.is_dir():
        raise FileNotFoundError(f"Expected class directory not found: {directory}")
    files = [p for p in sorted(directory.iterdir()) if _is_image_file(p)]
    return files


def parse_voc_xml_mask(xml_path: Path, img_h: int, img_w: int) -> Tuple[np.ndarray, bool]:
    """Parse Pascal VOC XML bounding boxes into a binary foreground mask (H, W).

    Returns:
        mask: float32 array of shape (img_h, img_w) with 1.0 inside bbox, 0.0 outside.
        has_mask: True if at least one valid bounding box was parsed, else False.
    """
    mask = np.zeros((img_h, img_w), dtype=np.float32)
    if not xml_path.is_file():
        return mask, False

    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
    except (ET.ParseError, OSError):
        return mask, False

    # Check if XML size differs from actual image size; rescale coordinates if needed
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

    valid_boxes = 0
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
            valid_boxes += 1

    return mask, valid_boxes > 0


def _collect_task0_fruit(cfg: Config) -> Tuple[List[SampleRecord], List[SampleRecord], List[SampleRecord]]:
    """Task 0 — Mangrove Fruit Species (data_train -> 85/15 stratified train/val, data_test -> test)."""
    task_dir = cfg.get_task_dir(0)
    classes = cfg.task_classes[0]

    train_pool: List[SampleRecord] = []
    for cls_idx, cls_name in enumerate(classes):
        for img_path in _list_direct_images(task_dir / "data_train" / cls_name):
            train_pool.append(SampleRecord(image_path=img_path, label=cls_idx, task_id=0))

    labels = [s.label for s in train_pool]
    train_samples, val_samples = train_test_split(
        train_pool,
        test_size=cfg.val_ratio_from_train,
        stratify=labels,
        random_state=cfg.seed,
    )

    test_samples: List[SampleRecord] = []
    for cls_idx, cls_name in enumerate(classes):
        for img_path in _list_direct_images(task_dir / "data_test" / cls_name):
            test_samples.append(SampleRecord(image_path=img_path, label=cls_idx, task_id=0))

    return list(train_samples), list(val_samples), test_samples


def _collect_task1_leaf(cfg: Config) -> Tuple[List[SampleRecord], List[SampleRecord], List[SampleRecord]]:
    """Task 1 — Mangrove Leaf Type with leak-free optional `augmented/` inclusion.

    Always performs the 70/15/15 stratified split strictly on direct original images
    so validation and test sets remain 100% unseen originals. When `cfg.use_leaf_augmented`
    is True, adds augmented variants from `<class>/augmented/` ONLY for parent originals
    that belong to the training split (zero data leakage into val/test).
    """
    task_dir = cfg.get_task_dir(1)
    classes = cfg.task_classes[1]

    all_originals: List[SampleRecord] = []
    for cls_idx, cls_name in enumerate(classes):
        cls_dir = task_dir / cls_name
        # Step 1: Collect ONLY direct original image files
        for entry in sorted(os.scandir(cls_dir), key=lambda e: e.name):
            if entry.is_dir():
                continue
            img_path = Path(entry.path)
            if not _is_image_file(img_path):
                continue
            assert "augmented" not in [p.lower() for p in img_path.parts], (
                f"Unexpected augmented file in original scan: {img_path}"
            )
            all_originals.append(SampleRecord(image_path=img_path, label=cls_idx, task_id=1))

    labels = [s.label for s in all_originals]
    temp_ratio = cfg.leaf_val_ratio + cfg.leaf_test_ratio
    train_orig, temp_samples = train_test_split(
        all_originals,
        test_size=temp_ratio,
        stratify=labels,
        random_state=cfg.seed,
    )

    temp_labels = [s.label for s in temp_samples]
    rel_test_ratio = cfg.leaf_test_ratio / temp_ratio
    val_samples, test_samples = train_test_split(
        temp_samples,
        test_size=rel_test_ratio,
        stratify=temp_labels,
        random_state=cfg.seed,
    )

    train_samples: List[SampleRecord] = list(train_orig)

    # Step 2 (optional): Append pre-generated augmented images ONLY for train parent stems
    if cfg.use_leaf_augmented:
        train_parent_keys = {(s.label, s.image_path.stem) for s in train_orig}
        heldout_parent_keys = {
            (s.label, s.image_path.stem) for s in (list(val_samples) + list(test_samples))
        }
        assert train_parent_keys.isdisjoint(heldout_parent_keys), "Overlap between train and held-out leaf stems!"

        for cls_idx, cls_name in enumerate(classes):
            aug_dir = task_dir / cls_name / "augmented"
            if not aug_dir.is_dir():
                continue
            for aug_path in _list_direct_images(aug_dir):
                # Augmented naming convention: `<orig_stem>-<aug_type>.JPG`
                parent_stem = aug_path.stem.split("-", 1)[0]
                key = (cls_idx, parent_stem)
                if key in train_parent_keys:
                    train_samples.append(
                        SampleRecord(image_path=aug_path, label=cls_idx, task_id=1)
                    )
                else:
                    # Ensure held-out (val/test) augmented variants are strictly excluded
                    assert key in heldout_parent_keys or parent_stem != "", (
                        f"Unmatched augmented leaf file: {aug_path}"
                    )

    return train_samples, list(val_samples), list(test_samples)


def _collect_task2_ripeness(cfg: Config) -> Tuple[List[SampleRecord], List[SampleRecord], List[SampleRecord]]:
    """Task 2 — Ripeness Level (data_train with VOC XML masks -> 85/15 train/val, data_test -> no mask)."""
    task_dir = cfg.get_task_dir(2)
    classes = cfg.task_classes[2]

    train_pool: List[SampleRecord] = []
    for cls_idx, cls_name in enumerate(classes):
        cls_dir = task_dir / "data_train" / cls_name
        for img_path in _list_direct_images(cls_dir):
            candidate_xml = img_path.with_suffix(".xml")
            xml_path = candidate_xml if candidate_xml.is_file() else None
            train_pool.append(
                SampleRecord(image_path=img_path, label=cls_idx, task_id=2, xml_path=xml_path)
            )

    labels = [s.label for s in train_pool]
    train_samples, val_samples = train_test_split(
        train_pool,
        test_size=cfg.val_ratio_from_train,
        stratify=labels,
        random_state=cfg.seed,
    )

    test_samples: List[SampleRecord] = []
    for cls_idx, cls_name in enumerate(classes):
        cls_dir = task_dir / "data_test" / cls_name
        for img_path in _list_direct_images(cls_dir):
            # Test set has no XML masks -> xml_path=None (has_mask=False)
            test_samples.append(
                SampleRecord(image_path=img_path, label=cls_idx, task_id=2, xml_path=None)
            )

    return list(train_samples), list(val_samples), test_samples


def build_dataset_splits(
    cfg: Config,
) -> Tuple[List[SampleRecord], List[SampleRecord], Dict[int, List[SampleRecord]]]:
    """Build deterministic stratified train, val, and per-task test sample lists."""
    t0_train, t0_val, t0_test = _collect_task0_fruit(cfg)
    t1_train, t1_val, t1_test = _collect_task1_leaf(cfg)
    t2_train, t2_val, t2_test = _collect_task2_ripeness(cfg)

    train_samples = t0_train + t1_train + t2_train
    val_samples = t0_val + t1_val + t2_val
    test_by_task = {0: t0_test, 1: t1_test, 2: t2_test}
    return train_samples, val_samples, test_by_task


def summarize_splits(
    cfg: Config,
    train_samples: List[SampleRecord],
    val_samples: List[SampleRecord],
    test_by_task: Dict[int, List[SampleRecord]],
) -> str:
    """Return a clean tabular summary of sample counts across tasks and splits."""
    lines = ["Dataset Split Summary:"]
    for tid, tname in enumerate(cfg.task_names):
        tr = [s for s in train_samples if s.task_id == tid]
        va = [s for s in val_samples if s.task_id == tid]
        te = test_by_task[tid]
        tr_counts = Counter(s.label for s in tr)
        va_counts = Counter(s.label for s in va)
        te_counts = Counter(s.label for s in te)
        mask_info = ""
        if tid == 1:
            n_aug = sum(1 for s in tr if "augmented" in [p.lower() for p in s.image_path.parts])
            n_orig = len(tr) - n_aug
            mask_info = f" | leaf_aug: orig={n_orig}, aug={n_aug} (val/test=100% orig)"
        elif tid == 2:
            tr_masks = sum(1 for s in tr if s.xml_path is not None)
            va_masks = sum(1 for s in va if s.xml_path is not None)
            mask_info = f" | XML masks: train={tr_masks}/{len(tr)}, val={va_masks}/{len(va)}, test=0/{len(te)}"
        lines.append(
            f"  Task {tid} ({tname:8s}): train={len(tr):4d} {dict(sorted(tr_counts.items()))} | "
            f"val={len(va):3d} {dict(sorted(va_counts.items()))} | "
            f"test={len(te):3d} {dict(sorted(te_counts.items()))}{mask_info}"
        )
    lines.append(
        f"  Total Unified: train={len(train_samples)} | val={len(val_samples)} | "
        f"test={sum(len(v) for v in test_by_task.values())}"
    )
    return "\n".join(lines)


class MangroveMTLDataset(Dataset):
    """Unified Multi-Task Dataset returning (image, label, task_id, mask, has_mask)."""

    def __init__(
        self,
        samples: List[SampleRecord],
        transform: MangroveTaskTransform,
    ) -> None:
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(
        self, index: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        rec = self.samples[index]

        # Read image via numpy + imdecode to support any Unicode/Windows path reliably
        raw_bytes = np.fromfile(str(rec.image_path), dtype=np.uint8)
        img_bgr = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise RuntimeError(f"Failed to read image: {rec.image_path}")
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        raw_mask: Optional[np.ndarray] = None
        has_mask = False
        if rec.task_id == 2 and rec.xml_path is not None:
            h, w = img_rgb.shape[:2]
            parsed_mask, has_mask = parse_voc_xml_mask(rec.xml_path, img_h=h, img_w=w)
            if has_mask:
                raw_mask = parsed_mask

        img_tensor, mask_tensor = self.transform(img_rgb, task_id=rec.task_id, mask=raw_mask)

        # If geometric augmentation moved the box completely out of frame, guard has_mask
        if has_mask and float(mask_tensor.sum().item()) <= 0.0:
            has_mask = False

        label_tensor = torch.tensor(rec.label, dtype=torch.long)
        task_id_tensor = torch.tensor(rec.task_id, dtype=torch.long)
        has_mask_tensor = torch.tensor(has_mask, dtype=torch.bool)

        return img_tensor, label_tensor, task_id_tensor, mask_tensor, has_mask_tensor


def create_balanced_multitask_sampler(
    samples: List[SampleRecord],
    num_samples: Optional[int] = None,
) -> WeightedRandomSampler:
    """Create WeightedRandomSampler balancing both inter-task proportion and intra-task classes.

    Each sample in task t, class c receives weight:
        w = 1 / (N_tasks * C_t * count(t, c))
    This guarantees:
        - Each task contributes an equal 1/N_tasks expected share per batch.
        - Within each task, every class contributes an equal 1/C_t share.
    """
    task_class_counts = Counter((s.task_id, s.label) for s in samples)
    classes_per_task: Dict[int, set] = {}
    for tid, lbl in task_class_counts:
        classes_per_task.setdefault(tid, set()).add(lbl)

    n_tasks = len(classes_per_task)
    weights = np.zeros(len(samples), dtype=np.float64)
    for idx, s in enumerate(samples):
        n_cls = len(classes_per_task[s.task_id])
        cnt = task_class_counts[(s.task_id, s.label)]
        weights[idx] = 1.0 / (n_tasks * n_cls * cnt)

    # Normalize weights to sum to 1.0
    weights = weights / weights.sum()

    return WeightedRandomSampler(
        weights=torch.from_numpy(weights),
        num_samples=num_samples if num_samples is not None else len(samples),
        replacement=True,
    )
