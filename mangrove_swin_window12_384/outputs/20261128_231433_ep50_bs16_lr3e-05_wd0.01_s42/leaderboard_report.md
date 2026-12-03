# Laporan Evaluasi & Leaderboard — Mangrove Multi-Task Learning (Swin-Base 384)

- **Folder Eksperimen:** `outputs/20261128_231433_ep50_bs16_lr3e-05_wd0.01_s42`
- **Date - Time:** `28/11/2026 - 23:14`
- **Arsitektur:** `Swin-Base (Window12, 384x384) + Strip Pooling Module (SPM, 1024-ch) + BBox-Guided Auxiliary Spatial Supervision (12x12)`

---

## Ringkasan Metrik Evaluasi (Test Set, TTA = False)

| Task | Jumlah Sampel | Accuracy | Macro Precision | Macro Recall | Macro-F1 | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Task 0 — Fruit Species (`fruit`)** | 272 | 99.63% | 0.9932 | 0.9975 | 0.9953 | **1.0000** |
| **Task 1 — Leaf Species (`leaf`, Original Only)** | 124 | 99.19% | 0.9922 | 0.9919 | 0.9919 | **1.0000** |
| **Task 2 — Fruit Ripeness (`ripeness`)** | 320 | **99.06%** | 0.9908 | 0.9906 | **0.9906** | 0.9945 |
| **Rata-rata (3 Task)** | **716** | **99.30%** | **0.9920** | **0.9933** | **0.9926** | **0.9982** |

- **Best Validation Checkpoint:** Epoch 11 (dari 23 epoch berjalan; Early Stopping `patience=12`)
- **Validation Mean Macro-F1 (Epoch 11):** `0.9981` (`Fruit: 1.0000` | `Leaf: 1.0000` | `Ripeness: 0.9942`)
- **Gap Val -> Test Mean Macro-F1:** `0.55%` (`0.0055`)

---

## Format Siap Copy-Paste ke Google Sheet Leaderboard

### 1. `Date - Time`
```text
28/11/2026 - 23:14
```

### 2. `Nama Group`
```text
[Isi Nama Kelompok Anda] (Swin-Base 384 + SPM + BBox Aux)
```

### 3. `Model dan Teknik yang Digunakan`
```text
Unified Multi-Task Learning (1 Model Tunggal untuk 3 Dataset Mangrove) berbasis backbone Swin-Base Window12 (swin_base_patch4_window12_384.ms_in22k_ft_in1k, pretrained ImageNet-22k -> fine-tuned ImageNet-1k) beresolusi 384x384 dengan custom neck Strip Pooling Module (SPM 1024-channel: horizontal & vertical adaptive strip pooling + Conv1d + residual sigmoid attention gate) untuk menangkap struktur memanjang buah & tekstur halus daun, serta BBox-Guided Auxiliary Spatial Supervision Head (12x12 spatial attention logits dilatih dengan binary foreground mask dari anotasi Pascal VOC .xml pada data kematangan).

Pra-Pemrosesan: Aspect-Ratio Preserving Resize + Reflection Padding (BORDER_REFLECT_101) ke 384x384 (diterapkan identik ke mask .xml tanpa black letterbox), Adaptive Gamma Correction berbasis luminansi (target 0.50, range 0.75-1.35) untuk menstabilkan pencahayaan tanpa merusak spektrum warna, serta normalisasi ImageNet. Data daun hanya menggunakan gambar asli (folder augmented/ diabaikan sepenuhnya untuk mencegah data leakage).

Optimalisasi & Augmentasi: Homoscedastic Uncertainty Weighting Loss (4 parameter log-variance terlatih untuk 3 task klasifikasi CrossEntropy + 1 auxiliary spatial BCEWithLogitsLoss 12x12 dengan batch-masking), WeightedRandomSampler (penyeimbang proporsi antar-task sekaligus antar-kelas), augmentasi on-the-fly spesifik per-task (Task 2 kematangan tanpa perubahan Hue/Saturation), optimizer RAdam, scheduler CosineAnnealingWarmRestarts, Mixed Precision (AMP), gradient clipping, dan LayerNorm + Dropout pada setiap task head.
```

### 4. `Setup Parameter (jabarkan dengan detail)`
```text
- Image Resolution: 384 x 384 (Aspect-Ratio Preserving + BORDER_REFLECT_101)
- Dataset Split (Seed 42):
  • Fruit Species: 924 train / 164 val / 272 test (15% stratified val dari data_train)
  • Leaf Species (original only, tanpa augmented/): 577 train / 124 val / 124 test (70/15/15 stratified)
  • Fruit Ripeness: 988 train (986 XML mask) / 175 val (175 XML mask) / 320 test (tanpa XML)
- Backbone & Architecture: Swin-Base Window12 384 (timm, swin_base_patch4_window12_384.ms_in22k_ft_in1k, pretrained=True) + Strip Pooling Module (1024-ch) + Aux Spatial Head (1024->128->1, output 12x12) + 3 Task Heads (LayerNorm + Dropout 0.3 + Linear)
- Batch Size: 16 (Unified WeightedRandomSampler, drop_last=False)
- Max Epochs: 50 (Early Stopping patience=12; berhenti di Epoch 23, model terbaik di Epoch 11 pada akhir siklus cosine pertama)
- Optimizer: RAdam (lr = 3e-5, weight_decay = 1e-2; mengoptimasi bobot model + 4 log_vars)
- Scheduler: CosineAnnealingWarmRestarts (T_0 = 12, T_mult = 1)
- Loss Function: Homoscedastic Uncertainty Multi-Task Loss (CE untuk 3 klasifikasi + BCEWithLogitsLoss untuk mask 12x12; log_vars terbaik @ Ep 11: fruit=-0.019, leaf=-0.017, ripeness=-0.019, spatial=-0.019)
- Regularization & Stability: Mixed Precision (torch.amp), Gradient Clipping (max_norm = 1.0), Dropout = 0.3
- Evaluation Mode: Standard Single-View (TTA = False)
- Hardware: Local GPU NVIDIA GeForce RTX 5080 (16 GB VRAM)
```

### 5. `Hasil Evaluasi / Skor`
```text
Rata-rata Test Accuracy: 99.30% | Mean Test Macro-F1: 0.9926 (Mean Val Macro-F1: 0.9981 @ Epoch 11)
• Spesies Buah (n=272): Acc 99.63% (Macro-F1: 0.9953 | Prec: 0.9932 | Rec: 0.9975)
• Jenis Daun - Original Only (n=124): Acc 99.19% (Macro-F1: 0.9919 | Prec: 0.9922 | Rec: 0.9919)
• Tingkat Kematangan Buah (n=320): Acc 99.06% (Macro-F1: 0.9906 | Prec: 0.9908 | Rec: 0.9906)
```

### 6. `Overfitting?`
```text
Tidak Overfitting (Generalisasi sangat kuat). Pada checkpoint terbaik (Epoch 11), Val Loss (0.0367) jauh lebih rendah dari Train Loss (0.1353, efek augmentasi on-the-fly) dengan Train Mean F1 = 0.9924, Val Mean F1 = 0.9981, dan Test Mean F1 = 0.9926 — gap Val-ke-Test sangat tipis hanya 0.55% serta ROC-AUC 1.0000 pada Fruit & Leaf dan 0.9945 pada Ripeness. Kenaikan loss setelah Epoch 12 murni efek lonjakan LR pada siklus warm restart ke-2 (T_0=12), sedangkan bobot optimal Epoch 11 tetap terkunci oleh checkpointing & Early Stopping.
```

---

## Visualisasi Pendukung

- **Kurva Training & Validasi:** ![Training Curves](training_curves.png)
- **Confusion Matrix — Spesies Buah:** ![Confusion Matrix Fruit](cm_fruit.png)
- **Confusion Matrix — Jenis Daun:** ![Confusion Matrix Leaf](cm_leaf.png)
- **Confusion Matrix — Tingkat Kematangan:** ![Confusion Matrix Ripeness](cm_ripeness.png)
- **Overlay Auxiliary Spatial Attention (12x12 -> 384x384):** ![Spatial Attention Samples](spatial_attention_samples.png)
