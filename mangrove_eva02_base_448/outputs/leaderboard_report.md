# Laporan Evaluasi & Leaderboard — EVA02-Base-448 Single-Task Mangrove Models

- **Direktori Output:**
  - Fruit: `outputs/20261201_221356_fruit`
  - Leaf: `outputs/20261201_222300_leaf`
  - Ripeness: `outputs/20261201_222740_ripeness`
  - Combined JSON: `outputs/combined_test_metrics.json`
- **Date - Time:** `01/12/2026 - 22:13`
- **Arsitektur:** `3 Model Single-Task terpisah berbasis EVA02-Base-448 + Strip Pooling Module (SPM) + Active BBox-Guided Spatial Gating (Ripeness)`

---

## Ringkasan Metrik Evaluasi (Test Set, Weights = EMA, TTA = False)

| Task | Best Epoch (EMA) | Sampel Uji | Accuracy | Macro Precision | Macro Recall | Macro-F1 | ROC-AUC | Error |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Task 0 — Spesies Buah (`fruit`)** | Ep 30 / 30 | 272 | **100.00%** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | 0 / 272 |
| **Task 1 — Jenis Daun (`leaf`, 100% Original)** | Ep 17 (ES Ep 25) | 124 | **100.00%** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | 0 / 124 |
| **Task 2 — Tingkat Kematangan (`ripeness`)** | Ep 29 / 30 | 320 | **99.69%** | 0.9969 | 0.9969 | **0.9969** | 0.9994 | 1 / 320 |
| **Rata-rata (3 Task)** | — | **716** | **99.90%** | **0.9990** | **0.9990** | **0.9990** | **0.9998** | **1 / 716** |

- **Mean Validation Macro-F1 (EMA):** `1.0000` (`Fruit: 1.0000` | `Leaf: 1.0000` | `Ripeness: 1.0000`)
- **Gap Val -> Test Mean Macro-F1:** `0.10%` (`0.0010`)
- **Rincian Confusion Matrix (Test Set):**
  - `fruit`: `[[72, 0], [0, 200]]` (`Mucronata`: 72/72, `Stylosa`: 200/200)
  - `leaf`: `[[31, 0, 0, 0], [0, 31, 0, 0], [0, 0, 31, 0], [0, 0, 0, 31]]` (semua 4 kelas 31/31)
  - `ripeness`: `[[159, 1], [0, 160]]` (`1 Mentah`: 159/160, `2 Setengah Matang`: 160/160)

---

## Format Siap Copy-Paste ke Google Sheet Leaderboard

### 1. `Date - Time`
```text
01/12/2026 - 22:13
```

### 2. `Nama Group`
```text
[Isi Nama Kelompok Anda] (EVA02-Base-448 + SPM + Active Spatial Gating)
```

### 3. `Model dan Teknik yang Digunakan`
```text
Sistem 3 Model Single-Task terpisah (fruit, leaf, ripeness) berbasis backbone EVA02-Base-448 (eva02_base_patch14_448.mim_in22k_ft_in22k_in1k, resolusi 448x448) dengan pemisahan token CLS dan reshape patch tokens (B, 1024, 768) -> peta fitur 2D (B, 768, 32, 32) yang dilewatkan ke Strip Pooling Module (SPM: horizontal & vertical adaptive strip pooling + Conv1d + residual sigmoid gate). Khusus task ripeness ditambahkan Active BBox-Guided Spatial Gating melalui AuxSpatialHead (32x32) untuk Attention-Weighted Global Pooling sebelum digabung (concat) dengan CLS token ke Classifier Head (LayerNorm + Dropout 0.3 + Linear); sedangkan fruit & leaf menggabungkan CLS token + GAP output SPM.

Pra-Pemrosesan & Augmentasi Spesifik Per-Task (448x448, normalisasi CLIP default EVA-02, 0% data leakage, daun 100% citra original tanpa folder augmented/):
- Fruit: Black Letterbox (0,0,0), H-Flip, V-Flip, Brightness/Contrast ringan (0.1), WeightedRandomSampler.
- Leaf: Adaptive Edge-Color Letterbox (warna median 4 tepi gambar), H-Flip, V-Flip, RandomRotation ±180° (fill warna tepi), ColorJitter ringan (0.1).
- Ripeness: Black Letterbox identik pada mask .xml (di-resize ke 32x32), TANPA Adaptive Gamma Correction dan 0% ColorJitter agar gradasi warna kulit buah murni; augmentasi BBox-Guided ROI Zoom (p=0.4, context scale 1.25-1.60), H-Flip (p=0.5), dan RandomAffine ringan (±10°, translate 0.05, scale 0.95-1.05).

Optimalisasi: CrossEntropyLoss (label_smoothing=0.05) untuk fruit & leaf; FocalLoss (gamma=2.0, class-weighted) + 0.25 * (BCEWithLogitsLoss + SoftDiceLoss) pada mask 32x32 untuk ripeness. Optimizer AdamW dengan Differential Learning Rate (backbone 1.5e-5, head/SPM 1.5e-4), SequentialLR (LinearLR warmup 2 epoch + CosineAnnealingLR), gradient accumulation, AMP FP16, gradient clipping, serta Model EMA (decay=0.995).
```

### 4. `Setup Parameter (jabarkan dengan detail)`
```text
- Image Resolution: 448 x 448 (Mask size: 32 x 32; EVA-02 CLIP mean=(0.4815, 0.4578, 0.4082), std=(0.2686, 0.2613, 0.2758))
- Dataset Split (Seed 42, 0% Data Leakage):
  • Fruit: 924 train / 164 val / 272 test (15% stratified val dari data_train)
  • Leaf (100% original, tanpa augmented/): 577 train / 124 val / 124 test (70/15/15 stratified)
  • Ripeness: 988 train (986 XML mask) / 175 val (175 XML mask) / 320 test (tanpa XML)
- Backbone & Architecture: eva02_base_patch14_448.mim_in22k_ft_in22k_in1k (pretrained=True, C=768, 32x32 grid) + Strip Pooling Module (768-ch) + Active BBox-Guided Spatial Gating (AuxSpatialHead 768->128->1 khusus ripeness) + Classifier Head (1536 -> LayerNorm -> Dropout 0.3 -> Linear)
- Batch Size: 8 x Gradient Accumulation 2 (Effective Batch Size = 16)
- Max Epochs & Best Epoch (Early Stopping patience=8, metrik Val Macro-F1 + tie-breaker Val Loss):
  • Fruit: 30 epoch (best EMA @ Epoch 30, Val F1=1.0000, Val Loss=0.1169)
  • Leaf: 30 epoch (Early Stop @ Epoch 25, best EMA @ Epoch 17, Val F1=1.0000, Val Loss=0.2013)
  • Ripeness: 30 epoch (best EMA @ Epoch 29, Val F1=1.0000, Val Loss=0.0409, Val Spatial Loss=0.1636)
- Optimizer: AdamW (Differential LR: backbone_lr = 1.5e-5, head_lr = 1.5e-4, weight_decay = 1e-2)
- Scheduler: SequentialLR (LinearLR warmup 2 epoch start_factor=0.1 + CosineAnnealingLR eta_min=1e-6)
- Loss Functions:
  • Fruit & Leaf: CrossEntropyLoss (label_smoothing = 0.05)
  • Ripeness: FocalLoss (gamma = 2.0, class_weights = [0.9081, 1.1126]) + 0.25 * (BCEWithLogitsLoss + SoftDiceLoss)
- Stability & Regularization: AMP FP16 (torch.amp), Gradient Clipping (max_norm = 1.0), Dropout = 0.3, Model EMA (ModelEmaV2, decay = 0.995)
- Evaluation Mode: EMA Weights, Standard Single-View (TTA = False)
- Hardware: Local GPU NVIDIA GeForce RTX 5080 (16 GB VRAM)
```

### 5. `Hasil Evaluasi / Skor`
```text
Rata-rata Test Accuracy: 99.90% | Mean Test Macro-F1: 0.9990 | Mean ROC-AUC: 0.9998 (Mean Val Macro-F1: 1.0000)
• Spesies Buah (n=272): Acc 100.00% (Macro-F1: 1.0000 | Prec: 1.0000 | Rec: 1.0000 | ROC-AUC: 1.0000)
• Jenis Daun - Original Only (n=124): Acc 100.00% (Macro-F1: 1.0000 | Prec: 1.0000 | Rec: 1.0000 | ROC-AUC: 1.0000)
• Tingkat Kematangan Buah (n=320): Acc 99.69% (Macro-F1: 0.9969 | Prec: 0.9969 | Rec: 0.9969 | ROC-AUC: 0.9994)
```

### 6. `Overfitting?`
```text
Tidak Overfitting (Generalisasi sangat kuat). Seluruh kurva Val(EMA) Loss turun mulus dan konvergen stabil tanpa divergensi:
- Fruit: Train Loss (0.1171) ≈ Val Loss (0.1169), Val F1 = 1.0000 -> Test Acc = 100.00% (gap 0.00%, 272/272 benar).
- Leaf: Train Loss (0.2101) vs Val Loss (0.2013), Val F1 = 1.0000 -> Test Acc = 100.00% (gap 0.00%, 124/124 original benar).
- Ripeness: Train Loss (0.0336) vs Val Loss (0.0409), Val Spatial Loss turun stabil 3.6264 -> 0.1636, Val F1 = 1.0000 -> Test Acc = 99.69% (gap hanya 0.31%, 319/320 benar, ROC-AUC 0.9994).
Secara keseluruhan hanya 1 kesalahan dari 716 sampel uji lintas 3 dataset (gap Val-ke-Test rata-rata 0.10%).
```

---

## Visualisasi Pendukung

- **Fruit:**
  - ![Fruit Training Curves](20261201_221356_fruit/training_curves.png)
  - ![Fruit Confusion Matrix](20261201_221356_fruit/cm_fruit.png)
- **Leaf:**
  - ![Leaf Training Curves](20261201_222300_leaf/training_curves.png)
  - ![Leaf Confusion Matrix](20261201_222300_leaf/cm_leaf.png)
- **Ripeness:**
  - ![Ripeness Training Curves](20261201_222740_ripeness/training_curves.png)
  - ![Ripeness Confusion Matrix](20261201_222740_ripeness/cm_ripeness.png)
  - ![Ripeness Spatial Attention Overlay](20261201_222740_ripeness/spatial_attention_samples.png)
