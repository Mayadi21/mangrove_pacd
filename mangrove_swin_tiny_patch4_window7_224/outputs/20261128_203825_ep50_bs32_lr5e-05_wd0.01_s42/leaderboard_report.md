# Laporan Evaluasi & Leaderboard — Mangrove Multi-Task Learning

- **Folder Eksperimen:** `outputs/20261128_203825_ep50_bs32_lr5e-05_wd0.01_s42`
- **Date - Time:** `28/11/2026 - 20:38`
- **Arsitektur:** `Swin-Tiny + Strip Pooling Module (SPM) + BBox-Guided Auxiliary Spatial Supervision`

---

## Ringkasan Metrik Evaluasi (Test Set)

| Task | Jumlah Sampel | Accuracy | Macro Precision | Macro Recall | Macro-F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Task 0 — Spesies Buah (`fruit`)** | 272 | 99.63% | 0.9932 | 0.9975 | 0.9953 |
| **Task 1 — Jenis Daun (`leaf`, Original Only)** | 124 | **100.00%** | **1.0000** | **1.0000** | **1.0000** |
| **Task 2 — Tingkat Kematangan (`ripeness`)** | 320 | 98.13% | 0.9816 | 0.9813 | 0.9812 |
| **Rata-rata (3 Task)** | **716** | **99.25%** | **0.9916** | **0.9929** | **0.9922** |

- **Best Validation Checkpoint:** Epoch 21 (dari 31 epoch berjalan; Early Stopping `patience=10`)
- **Validation Mean Macro-F1 (Epoch 21):** `0.9935` (`Fruit: 1.0000` | `Leaf: 0.9919` | `Ripeness: 0.9885`)
- **Gap Val -> Test Mean Macro-F1:** `0.13%` (`0.0013`)

---

## Format Siap Copy-Paste ke Google Sheet Leaderboard

### 1. `Date - Time`
```text
28/11/2026 - 20:38
```

### 2. `Nama Group`
```text
[Isi Nama Kelompok Anda] (Swin-Tiny + SPM + BBox Aux)
```

### 3. `Model dan Teknik yang Digunakan`
```text
Unified Multi-Task Learning (1 Model Tunggal untuk 3 Dataset Mangrove) berbasis backbone Swin-Tiny (swin_tiny_patch4_window7_224, ImageNet pretrained) dengan custom neck Strip Pooling Module (SPM: horizontal & vertical adaptive strip pooling + Conv1d + residual sigmoid attention gate) untuk menangkap struktur memanjang buah & bentuk daun, serta BBox-Guided Auxiliary Spatial Supervision Head (7x7 spatial attention logits dilatih dengan binary foreground mask dari anotasi Pascal VOC .xml pada data kematangan).

Pra-Pemrosesan: Aspect-Ratio Preserving Resize + Reflection Padding (BORDER_REFLECT_101) ke 224x224 (diterapkan identik ke mask .xml tanpa black letterbox), Adaptive Gamma Correction berbasis luminansi (target 0.50, range 0.75-1.35) untuk menstabilkan pencahayaan tanpa merusak spektrum warna, serta normalisasi ImageNet. Data daun hanya menggunakan gambar asli (folder augmented/ diabaikan sepenuhnya untuk mencegah data leakage).

Optimalisasi & Augmentasi: Homoscedastic Uncertainty Weighting Loss (4 parameter log-variance terlatih untuk 3 task klasifikasi CrossEntropy + 1 auxiliary spatial BCEWithLogitsLoss dengan batch-masking), WeightedRandomSampler (penyeimbang proporsi antar-task sekaligus antar-kelas), augmentasi on-the-fly spesifik per-task (Task 2 kematangan tanpa perubahan Hue/Saturation), optimizer RAdam, scheduler CosineAnnealingWarmRestarts, Mixed Precision (AMP), gradient clipping, dan LayerNorm + Dropout pada setiap task head.
```

### 4. `Setup Parameter (jabarkan dengan detail)`
```text
- Image Resolution: 224 x 224 (Aspect-Ratio Preserving + BORDER_REFLECT_101)
- Dataset Split (Seed 42):
  • Buah: 924 train / 164 val / 272 test (15% stratified val dari data_train)
  • Daun (original only, tanpa augmented/): 577 train / 124 val / 124 test (70/15/15 stratified)
  • Kematangan: 988 train (986 XML mask) / 175 val (175 XML mask) / 320 test (tanpa XML)
- Backbone & Architecture: Swin-Tiny (timm, pretrained=True) + Strip Pooling Module (768-ch) + Aux Spatial Head (768->128->1) + 3 Task Heads (LayerNorm + Dropout 0.3 + Linear)
- Batch Size: 32 (Unified WeightedRandomSampler, drop_last=False)
- Max Epochs: 50 (Early Stopping patience=10; berhenti di Epoch 31, model terbaik di Epoch 21 pada siklus cosine ke-2)
- Optimizer: RAdam (lr = 5e-5, weight_decay = 1e-2; mengoptimasi bobot model + 4 log_vars)
- Scheduler: CosineAnnealingWarmRestarts (T_0 = 12, T_mult = 1)
- Loss Function: Homoscedastic Uncertainty Multi-Task Loss (CE untuk 3 klasifikasi + BCEWithLogitsLoss untuk mask 7x7; log_vars terbaik @ Ep 21: fruit=-0.029, leaf=-0.027, ripeness=-0.029, spatial=-0.028)
- Regularization & Stability: Mixed Precision (torch.amp), Gradient Clipping (max_norm = 1.0), Dropout = 0.3
- Hardware: Local GPU NVIDIA GeForce RTX 5080 (16 GB VRAM)
```

### 5. `Hasil Evaluasi / Skor`
```text
Rata-rata Test Accuracy: 99.25% | Mean Test Macro-F1: 0.9922 (Mean Val Macro-F1: 0.9935 @ Epoch 21)
• Jenis Daun - Original Only (n=124): Acc 100.00% (Macro-F1: 1.0000 | Prec: 1.0000 | Rec: 1.0000)
• Spesies Buah (n=272): Acc 99.63% (Macro-F1: 0.9953 | Prec: 0.9932 | Rec: 0.9975)
• Tingkat Kematangan Buah (n=320): Acc 98.13% (Macro-F1: 0.9812 | Prec: 0.9816 | Rec: 0.9813)
```

### 6. `Overfitting?`
```text
Tidak Overfitting (Generalisasi sangat kuat). Pada checkpoint terbaik (Epoch 21), Val Loss (0.0467) jauh lebih rendah dibanding Train Loss (0.1653, efek augmentasi on-the-fly), dengan Train Mean F1 = 0.9861, Val Mean F1 = 0.9935, dan Test Mean F1 = 0.9922 — gap Val-ke-Test nyaris nol hanya 0.13%. Fluktuasi loss menjelang Epoch 31 semata akibat lonjakan LR pada siklus warm restart berikutnya, sedangkan bobot optimal Epoch 21 tetap terkunci oleh checkpointing & Early Stopping.
```

---

## Visualisasi Pendukung

- **Kurva Training & Validasi:** ![Training Curves](training_curves.png)
- **Confusion Matrix — Spesies Buah:** ![Confusion Matrix Fruit](cm_fruit.png)
- **Confusion Matrix — Jenis Daun:** ![Confusion Matrix Leaf](cm_leaf.png)
- **Confusion Matrix — Tingkat Kematangan:** ![Confusion Matrix Ripeness](cm_ripeness.png)
- **Overlay Auxiliary Spatial Attention:** ![Spatial Attention Samples](spatial_attention_samples.png)
