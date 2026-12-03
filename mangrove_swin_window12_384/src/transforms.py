"""Image & mask preprocessing (384x384) and task-specific on-the-fly augmentations."""

from __future__ import annotations

import math
import random
from typing import Optional, Tuple

import cv2
import numpy as np
import torch

from config import Config


def aspect_preserving_resize_reflect_pad(
    image: np.ndarray,
    target_size: int = 384,
    mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Resize longest side to target_size and pad to square using BORDER_REFLECT_101.

    When a binary foreground mask (Task 2) is provided, applies the exact same
    spatial scaling and reflection padding so image and mask stay pixel-aligned.
    """
    h, w = image.shape[:2]
    if h == 0 or w == 0:
        raise ValueError(f"Invalid image dimensions: {(h, w)}")

    scale = target_size / float(max(h, w))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    # Clamp to target_size in case of rounding
    new_w = min(new_w, target_size)
    new_h = min(new_h, target_size)

    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized_img = cv2.resize(image, (new_w, new_h), interpolation=interp)

    pad_h = target_size - new_h
    pad_w = target_size - new_w
    top = pad_h // 2
    bottom = pad_h - top
    left = pad_w // 2
    right = pad_w - left

    padded_img = _safe_reflect101_pad(resized_img, top, bottom, left, right)

    padded_mask: Optional[np.ndarray] = None
    if mask is not None:
        resized_mask = cv2.resize(mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
        padded_mask = _safe_reflect101_pad(resized_mask, top, bottom, left, right)

    return padded_img, padded_mask


def _safe_reflect101_pad(
    arr: np.ndarray,
    top: int,
    bottom: int,
    left: int,
    right: int,
) -> np.ndarray:
    """Apply cv2.BORDER_REFLECT_101 safely even when padding exceeds array dimensions."""
    if top == 0 and bottom == 0 and left == 0 and right == 0:
        return arr

    out = arr
    rem_top, rem_bottom, rem_left, rem_right = top, bottom, left, right

    # Iteratively pad in chunks strictly smaller than current dim - 1 so
    # cv2.BORDER_REFLECT_101 is guaranteed valid on extreme aspect ratios.
    while rem_top > 0 or rem_bottom > 0 or rem_left > 0 or rem_right > 0:
        cur_h, cur_w = out.shape[:2]
        if cur_h <= 1 or cur_w <= 1:
            out = cv2.copyMakeBorder(
                out, rem_top, rem_bottom, rem_left, rem_right, cv2.BORDER_REPLICATE
            )
            break

        max_v = max(1, cur_h - 1)
        max_h = max(1, cur_w - 1)
        st = min(rem_top, max_v)
        sb = min(rem_bottom, max_v)
        sl = min(rem_left, max_h)
        sr = min(rem_right, max_h)

        out = cv2.copyMakeBorder(out, st, sb, sl, sr, cv2.BORDER_REFLECT_101)
        rem_top -= st
        rem_bottom -= sb
        rem_left -= sl
        rem_right -= sr

    return out


def adaptive_gamma_correction(
    image_rgb: np.ndarray,
    target_luma: float = 0.50,
    gamma_min: float = 0.75,
    gamma_max: float = 1.35,
) -> np.ndarray:
    """Apply mild luminance-driven adaptive gamma correction on uint8 RGB image.

    Stabilizes illumination without distorting chromaticity / color spectrum.
    """
    # Compute mean relative luminance (Rec. 601) in [0, 1]
    luma = (
        0.299 * image_rgb[:, :, 0].astype(np.float32)
        + 0.587 * image_rgb[:, :, 1].astype(np.float32)
        + 0.114 * image_rgb[:, :, 2].astype(np.float32)
    ) / 255.0
    mean_luma = float(np.clip(np.mean(luma), 1e-3, 1.0 - 1e-3))

    # Solve mean_luma ** gamma = target_luma => gamma = log(target) / log(mean)
    gamma = math.log(target_luma) / math.log(mean_luma)
    gamma = float(np.clip(gamma, gamma_min, gamma_max))

    # Fast 256-entry LUT
    x = np.arange(256, dtype=np.float32) / 255.0
    lut = np.clip(np.round((x ** gamma) * 255.0), 0, 255).astype(np.uint8)
    return cv2.LUT(image_rgb, lut)


def _brightness_contrast_jitter(
    image_rgb: np.ndarray,
    brightness_limit: float = 0.15,
    contrast_limit: float = 0.15,
) -> np.ndarray:
    """Apply gentle brightness & contrast jitter without altering hue/saturation."""
    img_f = image_rgb.astype(np.float32) / 255.0

    # Contrast around per-image mean
    if contrast_limit > 0:
        alpha = random.uniform(1.0 - contrast_limit, 1.0 + contrast_limit)
        mean_val = img_f.mean(axis=(0, 1), keepdims=True)
        img_f = (img_f - mean_val) * alpha + mean_val

    # Brightness scale
    if brightness_limit > 0:
        beta = random.uniform(1.0 - brightness_limit, 1.0 + brightness_limit)
        img_f = img_f * beta

    return np.clip(np.round(img_f * 255.0), 0, 255).astype(np.uint8)


def _apply_affine(
    image: np.ndarray,
    angle_deg: float,
    scale: float = 1.0,
    tx_frac: float = 0.0,
    ty_frac: float = 0.0,
    mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Apply rotation, scale, and translation identically to image and optional mask."""
    h, w = image.shape[:2]
    center = (w * 0.5, h * 0.5)
    mat = cv2.getRotationMatrix2D(center, angle_deg, scale)
    mat[0, 2] += tx_frac * w
    mat[1, 2] += ty_frac * h

    warped_img = cv2.warpAffine(
        image,
        mat,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    warped_mask: Optional[np.ndarray] = None
    if mask is not None:
        warped_mask = cv2.warpAffine(
            mask,
            mat,
            (w, h),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_REFLECT_101,
        )
    return warped_img, warped_mask


class MangroveTaskTransform:
    """Unified preprocessing + task-specific on-the-fly augmentation pipeline.

    Pipeline order:
    1. Aspect-ratio preserving resize + BORDER_REFLECT_101 padding to cfg.image_size (384x384)
       (applied identically to image and Task 2 binary mask).
    2. Adaptive Gamma Correction (mild illumination stabilization).
    3. Task-specific on-the-fly augmentations (only when is_train=True):
       - Task 0 (Fruit): HFlip, VFlip, Rotation (±15°), Brightness/Contrast (0.15).
       - Task 1 (Leaf): HFlip, VFlip, Rotation (±45°), Affine (shift ±5%, scale 0.9–1.1),
                        Brightness/Contrast (0.15).
       - Task 2 (Ripeness): HFlip, Rotation (±10°) identically on image & mask.
                            NO hue/saturation/color modifications.
    4. Standard ImageNet normalization -> CHW float32 tensor.
    """

    def __init__(self, cfg: Config, is_train: bool = True) -> None:
        self.cfg = cfg
        self.is_train = is_train
        self.mean = np.array(cfg.imagenet_mean, dtype=np.float32).reshape(3, 1, 1)
        self.std = np.array(cfg.imagenet_std, dtype=np.float32).reshape(3, 1, 1)

    def __call__(
        self,
        image_rgb: np.ndarray,
        task_id: int,
        mask: Optional[np.ndarray] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # 1. Aspect-ratio preserving resize + reflection padding
        img, msk = aspect_preserving_resize_reflect_pad(
            image_rgb, target_size=self.cfg.image_size, mask=mask
        )

        # 2. Adaptive Gamma Correction
        img = adaptive_gamma_correction(
            img,
            target_luma=self.cfg.gamma_target_luma,
            gamma_min=self.cfg.gamma_min,
            gamma_max=self.cfg.gamma_max,
        )

        # 3. Task-specific on-the-fly augmentations (train only)
        if self.is_train:
            if task_id == 0:
                img = self._augment_fruit(img)
            elif task_id == 1:
                img = self._augment_leaf(img)
            elif task_id == 2:
                img, msk = self._augment_ripeness(img, msk)

        # 4. Normalize image with ImageNet statistics -> (3, H, W)
        img_chw = img.astype(np.float32).transpose(2, 0, 1) / 255.0
        img_chw = (img_chw - self.mean) / self.std
        img_tensor = torch.from_numpy(np.ascontiguousarray(img_chw))

        # Prepare mask tensor -> (1, H, W) float32 in {0.0, 1.0}
        if msk is None:
            mask_tensor = torch.zeros(
                (1, self.cfg.image_size, self.cfg.image_size), dtype=torch.float32
            )
        else:
            msk_bin = (msk > 0.5).astype(np.float32)
            mask_tensor = torch.from_numpy(np.ascontiguousarray(msk_bin)).unsqueeze(0)

        return img_tensor, mask_tensor

    def _augment_fruit(self, img: np.ndarray) -> np.ndarray:
        if random.random() < 0.5:
            img = cv2.flip(img, 1)  # Horizontal
        if random.random() < 0.5:
            img = cv2.flip(img, 0)  # Vertical

        angle = random.uniform(-15.0, 15.0)
        img, _ = _apply_affine(img, angle_deg=angle)
        img = _brightness_contrast_jitter(img, brightness_limit=0.15, contrast_limit=0.15)
        return img

    def _augment_leaf(self, img: np.ndarray) -> np.ndarray:
        if random.random() < 0.5:
            img = cv2.flip(img, 1)  # Horizontal
        if random.random() < 0.5:
            img = cv2.flip(img, 0)  # Vertical

        angle = random.uniform(-45.0, 45.0)
        scale = random.uniform(0.9, 1.1)
        tx = random.uniform(-0.05, 0.05)
        ty = random.uniform(-0.05, 0.05)
        img, _ = _apply_affine(img, angle_deg=angle, scale=scale, tx_frac=tx, ty_frac=ty)
        img = _brightness_contrast_jitter(img, brightness_limit=0.15, contrast_limit=0.15)
        return img

    def _augment_ripeness(
        self, img: np.ndarray, msk: Optional[np.ndarray]
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        # Strictly NO Hue/Saturation/Color changes for ripeness classification
        if random.random() < 0.5:
            img = cv2.flip(img, 1)
            if msk is not None:
                msk = cv2.flip(msk, 1)

        angle = random.uniform(-10.0, 10.0)
        img, msk = _apply_affine(img, angle_deg=angle, mask=msk)
        return img, msk


def denormalize_image(
    tensor: torch.Tensor,
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
) -> np.ndarray:
    """Convert normalized (3, H, W) tensor back to uint8 RGB numpy image (H, W, 3)."""
    img = tensor.detach().cpu().numpy().transpose(1, 2, 0)
    mean_arr = np.array(mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.array(std, dtype=np.float32).reshape(1, 1, 3)
    img = img * std_arr + mean_arr
    return np.clip(np.round(img * 255.0), 0, 255).astype(np.uint8)
