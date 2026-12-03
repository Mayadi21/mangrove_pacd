# Klasifikasi Citra Mangrove Berbasis Vision Transformer & Pengawasan Spasial

> **Proyek Akhir Mata Kuliah Pemrosesan dan Analisis Citra Digital (PACD)**

Proyek ini merupakan **proyek akhir dari mata kuliah Pemrosesan dan Analisis Citra Digital** yang berfokus pada pengembangan dan evaluasi sistem klasifikasi citra mangrove otomatis menggunakan arsitektur *Vision Transformer* modern (**Swin-Tiny**, **Swin-Base**, dan **EVA02-Base**) yang dipadukan dengan teknik pemrosesan citra digital (*aspect-preserving padding*, *adaptive gamma correction*, *ROI zoom*) serta mekanisme atensi spasial (*Strip Pooling Module* dan *Bounding-Box Guided Spatial Supervision/Gating*).

---

## 🎯 Tujuan Proyek

1. **Klasifikasi Multi-Domain Citra Mangrove:** Membangun sistem pengenalan citra otomatis untuk menyelesaikan **3 tugas klasifikasi** sekaligus pada objek mangrove:
   - **Spesies Buah Mangrove** (`fruit`)
   - **Jenis Daun Mangrove** (`leaf`)
   - **Tingkat Kematangan Buah Mangrove** (`ripeness`)
2. **Penerapan Pra-Pemrosesan Citra Digital Spesifik Domain:** Merancang pipeline pemrosesan citra yang menjaga integritas fitur visual setiap task—seperti menjaga rasio aspek objek memanjang buah mangrove tanpa distorsi, stabilisasi pencahayaan (*Adaptive Gamma Correction*), serta menjaga kemurnian spektrum warna kulit buah pada klasifikasi tingkat kematangan.
3. **Pemanfaatan Informasi Spasial dari Anotasi Bounding Box:** Memanfaatkan anotasi Pascal VOC (`.xml`) pada dataset kematangan sebagai *Auxiliary Spatial Supervision* (pada model Swin) dan *Active BBox-Guided Spatial Gating* (pada model EVA-02) agar model fokus pada area buah dan mengabaikan latar belakang.
4. **Perbandingan Arsitektur & Paradigma Pembelajaran:** Membandingkan performa, efisiensi, dan kemampuan generalisasi antara pendekatan **Multi-Task Learning (MTL)** satu model tunggal (**Swin-Tiny 224** & **Swin-Base 384**) melawan **Single-Task Learning** terpisah per task (**EVA02-Base 448**) dengan evaluasi ketat bebas *data leakage*.

---

## 📊 Dataset & Pembagian Tugas

Dataset disimpan di dalam folder [`data_tubes/`](data_tubes/) dengan rincian sebagai berikut (menggunakan `seed=42`, *stratified split*, 0% *data leakage*):

| Task | Folder Dataset | Kelas | Split Data (Train / Val / Test) | Catatan Khusus |
| :--- | :--- | :--- | :---: | :--- |
| **Task 0 — Spesies Buah (`fruit`)** | `data_tubes/data_buah_mangrove/` | `Mucronata`, `Stylosa` (2 kelas) | 924 / 164 / 272 | 15% validasi diambil secara *stratified* dari `data_train`. |
| **Task 1 — Jenis Daun (`leaf`)** | `data_tubes/data_daun_mangrove/` | `Bruguiera gymnorhiza`, `Lumnitzera racemosa`, `Rhizopora apiculata`, `Rhizopora mucronata` (4 kelas) | 577 / 124 / 124 | Split *stratified* 70/15/15 dari citra original. Validasi & pengujian 100% menggunakan citra original untuk mencegah *data leakage*. |
| **Task 2 — Tingkat Kematangan (`ripeness`)** | `data_tubes/dataset_kematangan_mangrove/` | `1 Mentah`, `2 Setengah Matang` (2 kelas) | 988 / 175 / 320 | Data train & val dilengkapi anotasi *bounding box* Pascal VOC (`.xml`) sebagai mask spasial (986 train, 175 val); data test tanpa `.xml`. |

---

## 📁 Struktur Direktori

```text
mangrove_pacd/
├── data_tubes/                                  # Dataset citra mangrove (buah, daun, kematangan)
│   ├── data_buah_mangrove/                      # data_train/ & data_test/
│   ├── data_daun_mangrove/                      # 4 folder spesies daun (+ subfolder augmented/)
│   └── dataset_kematangan_mangrove/             # data_train/ (citra + .xml) & data_test/
│
├── mangrove_swin_tiny_patch4_window7_224/       # Model 1: Swin-Tiny 224x224 (Multi-Task Learning)
│   ├── config.py                                # Konfigurasi default & manajemen folder run
│   ├── train.py                                 # Skrip training MTL
│   ├── evaluate.py                              # Skrip evaluasi, TTA & visualisasi
│   ├── requirements.txt                         # Daftar dependensi Python
│   ├── outputs/                                 # Artefak hasil eksperimen (kurva, CM, metrik)
│   └── src/                                     # dataset.py, transforms.py, model.py, loss.py
│
├── mangrove_swin_base_patch4_window12_384/      # Model 2: Swin-Base 384x384 (Multi-Task Learning)
│   ├── config.py
│   ├── train.py
│   ├── evaluate.py
│   ├── requirements.txt
│   ├── outputs/
│   └── src/                                     # dataset.py, transforms.py, model.py, loss.py
│
├── mangrove_eva02_base_448/                     # Model 3: EVA02-Base 448x448 (Single-Task per Task)
│   ├── config.py
│   ├── train.py
│   ├── evaluate.py
│   ├── requirements.txt
│   ├── outputs/
│   └── src/                                     # dataset.py, model.py, loss.py
│
├── .gitignore
└── README.md
```

---

## 🧠 Ringkasan Arsitektur & Perbandingan Hasil

Ketiga sub-proyek menggunakan **Strip Pooling Module (SPM)** untuk menangkap struktur buah mangrove yang memanjang serta tekstur halus daun, namun memiliki perbedaan paradigma, resolusi, pra-pemrosesan, dan strategi optimasi:

| Aspek | `mangrove_swin_tiny_patch4_window7_224` | `mangrove_swin_base_patch4_window12_384` | `mangrove_eva02_base_448` |
| :--- | :--- | :--- | :--- |
| **Paradigma** | Unified Multi-Task Learning (1 model untuk 3 task) | Unified Multi-Task Learning (1 model untuk 3 task) | Single-Task Learning (3 model terpisah: `fruit`, `leaf`, `ripeness`) |
| **Backbone (`timm`)** | `swin_tiny_patch4_window7_224` | `swin_base_patch4_window12_384.ms_in22k_ft_in1k` | `eva02_base_patch14_448.mim_in22k_ft_in22k_in1k` |
| **Resolusi Input** | `224 × 224` (Peta spasial `7 × 7`) | `384 × 384` (Peta spasial `12 × 12`) | `448 × 448` (Peta spasial `32 × 32`) |
| **Pra-Pemrosesan** | Aspect-preserving resize + `BORDER_REFLECT_101` + Adaptive Gamma Correction + Normalisasi ImageNet | Aspect-preserving resize + `BORDER_REFLECT_101` + Adaptive Gamma Correction + Normalisasi ImageNet | Letterbox spesifik per task (hitam untuk buah/kematangan, warna median tepi untuk daun), **tanpa** perubahan warna/gamma pada kematangan, BBox ROI Zoom (`p=0.4`), normalisasi CLIP |
| **Pengawasan Spasial** | Auxiliary Spatial Head (`7×7`, BCEWithLogitsLoss) | Auxiliary Spatial Head (`12×12`, BCEWithLogitsLoss) | Active BBox-Guided Spatial Gating (`32×32`, Attention-Weighted Global Pooling khusus `ripeness`) |
| **Loss Function** | Homoscedastic Uncertainty Multi-Task Loss (CE + BCE) | Homoscedastic Uncertainty Multi-Task Loss (CE + BCE) | `fruit` & `leaf`: CrossEntropy (label smoothing `0.05`); `ripeness`: Class-Weighted Focal Loss + `0.25 × (BCE + SoftDice)` |
| **Optimizer & Scheduler** | `RAdam` + `CosineAnnealingWarmRestarts` | `RAdam` + `CosineAnnealingWarmRestarts` | `AdamW` (Differential LR) + `LinearLR` Warmup + `CosineAnnealingLR` + `ModelEmaV2` |

### Ringkasan Performa Terbaik pada Test Set (716 Sampel, TTA = Off)

| Model | Fruit Acc / F1 (n=272) | Leaf Acc / F1 (n=124) | Ripeness Acc / F1 (n=320) | Rata-rata Acc / Mean Macro-F1 |
| :--- | :---: | :---: | :---: | :---: |
| **Swin-Tiny 224 (MTL)** | 99.63% / 0.9953 | **100.00% / 1.0000** | 98.13% / 0.9812 | 99.25% / 0.9922 |
| **Swin-Base 384 (MTL)** | 99.63% / 0.9953 | 99.19% / 0.9919 | 99.06% / 0.9906 | 99.30% / 0.9926 |
| **EVA02-Base 448 (Single-Task, EMA)** | **100.00% / 1.0000** | **100.00% / 1.0000** | **99.69% / 0.9969** | **99.90% / 0.9990** |

---

## ⚙️ Instalasi & Prasyarat

- **Python** 3.10+ (disarankan menggunakan *virtual environment* seperti `venv` atau `conda`)
- **GPU NVIDIA dengan dukungan CUDA** sangat disarankan untuk training (terutama Swin-Base 384 dan EVA02-Base 448).

1. Buat dan aktifkan *virtual environment* (opsional namun disarankan):
   ```bash
   python -m venv .venv
   # Windows (PowerShell):
   .venv\Scripts\Activate.ps1
   # Linux / macOS:
   source .venv/bin/activate
   ```

2. Install dependensi (ketiga folder model memiliki `requirements.txt` yang sama):
   ```bash
   pip install -r mangrove_eva02_base_448/requirements.txt
   ```
   > **Catatan PyTorch CUDA:** Jika ingin menggunakan GPU, pastikan menginstal `torch` dan `torchvision` versi CUDA yang sesuai dengan driver GPU Anda dari [pytorch.org](https://pytorch.org/get-started/locally/).

> **Penting mengenai `--data-root`:** Nilai default `data_root` di `config.py` mengarah ke path lokal asli (`C:\231402046\tubes_pacd\data_tubes`). Saat menjalankan skrip dari dalam salah satu folder model di repositori ini, **selalu sertakan argumen `--data-root ../data_tubes`** (atau ubah nilai `data_root` di `config.py` sesuai lokasi folder `data_tubes` di komputer Anda).

---

## 🚀 Cara Menjalankan Training dan Evaluasi

Masuk terlebih dahulu ke direktori varian model yang ingin dijalankan, lalu jalankan `train.py` untuk melatih model dan `evaluate.py` untuk menguji model pada *test set*.

> **Catatan Checkpoint:** File bobot model (`best_model.pth`) diabaikan oleh `.gitignore`. Sebelum menjalankan `evaluate.py` pada salinan repositori baru, jalankan `train.py` terlebih dahulu atau arahkan `--checkpoint` ke file `.pth` yang sudah tersedia.

### 1. Swin-Tiny 224 (`mangrove_swin_tiny_patch4_window7_224`)

```bash
cd mangrove_swin_tiny_patch4_window7_224

# Training default (50 epoch, batch size 32, lr 5e-5)
python train.py --data-root ../data_tubes

# Training dengan nama eksperimen & parameter kustom
python train.py --data-root ../data_tubes --exp-name percobaan_1 --epochs 30 --batch-size 16 --lr 5e-5

# Evaluasi otomatis menggunakan run training terbaru
python evaluate.py --data-root ../data_tubes

# Evaluasi run tertentu dengan 4-View Test-Time Augmentation (TTA)
python evaluate.py --data-root ../data_tubes --output-dir outputs/<nama_folder_run> --tta
```

### 2. Swin-Base 384 (`mangrove_swin_base_patch4_window12_384`)

```bash
cd mangrove_swin_base_patch4_window12_384

# Training default (50 epoch, batch size 16, lr 3e-5, dengan leak-free leaf augmented)
python train.py --data-root ../data_tubes

# Training hanya dengan citra daun original (menonaktifkan folder augmented/ pada daun)
python train.py --data-root ../data_tubes --no-leaf-augmented

# Evaluasi otomatis run terbaru
python evaluate.py --data-root ../data_tubes

# Evaluasi dengan 4-View TTA dan checkpoint eksplisit
python evaluate.py --data-root ../data_tubes --checkpoint outputs/<nama_folder_run>/best_model.pth --tta
```

### 3. EVA02-Base 448 (`mangrove_eva02_base_448`)

```bash
cd mangrove_eva02_base_448

# Training semua task secara berurutan (fruit -> leaf -> ripeness)
python train.py --task all --data-root ../data_tubes

# Training satu task spesifik saja (contoh: ripeness)
python train.py --task ripeness --data-root ../data_tubes --epochs 30 --batch-size 8 --grad-accum 2

# Evaluasi semua task sekaligus (menggunakan bobot EMA terbaik & menghasilkan combined_test_metrics.json)
python evaluate.py --task all --data-root ../data_tubes

# Evaluasi satu task dengan Task-Specific TTA (2-View untuk fruit/leaf, 4-View untuk ripeness)
python evaluate.py --task ripeness --data-root ../data_tubes --output-dir outputs/<nama_folder_run> --tta

# Evaluasi menggunakan bobot mentah (raw) alih-alih bobot EMA
python evaluate.py --task all --data-root ../data_tubes --use-raw
```

### Artefak Output yang Dihasilkan

Setiap eksekusi `train.py` otomatis membuat folder baru di dalam `outputs/` (berdasarkan *timestamp* dan hyperparameter) agar tidak menimpa hasil sebelumnya:
- `best_model.pth` — Checkpoint bobot terbaik berdasarkan *Validation Macro-F1* (plus bobot EMA pada EVA-02).
- `training_history.json` — Riwayat metrik *loss*, *accuracy*, dan *Macro-F1* per epoch.
- `run_config.json` — Salinan lengkap konfigurasi dan hyperparameter yang digunakan.
- `latest_run.txt` (Swin) / `latest_<task>.txt` (EVA-02) — Penunjuk otomatis ke folder run terakhir untuk `evaluate.py`.

Setelah menjalankan `evaluate.py`, file tambahan berikut akan disimpan di folder run terkait:
- `test_metrics.json` (serta `outputs/combined_test_metrics.json` pada EVA-02 `--task all`) — Ringkasan metrik uji (*Accuracy*, *Macro Precision*, *Macro Recall*, *Macro-F1*, dan *ROC-AUC* pada EVA-02).
- `cm_fruit.png`, `cm_leaf.png`, `cm_ripeness.png` — Visualisasi *Confusion Matrix* lengkap dengan jumlah sampel dan persentase.
- `training_curves.png` — Grafik perkembangan *Training vs Validation Loss* dan *Macro-F1*.
- `spatial_attention_samples.png` — Visualisasi *heatmap overlay* peta atensi spasial hasil prediksi model pada sampel uji.

---

## 🛠️ Daftar Lengkap Parameter Command-Line (CLI)

### A. Swin-Tiny 224 (`mangrove_swin_tiny_patch4_window7_224`)

#### `train.py`

| Parameter | Tipe | Default | Deskripsi |
| :--- | :---: | :---: | :--- |
| `--data-root` | `Path` | `C:\231402046\tubes_pacd\data_tubes` | Path menuju direktori root dataset (`data_tubes`). |
| `--output-dir` | `Path` | `None` | Direktori output eksplisit. Jika kosong, otomatis membuat subfolder unik di dalam `outputs/`. |
| `--exp-name` | `str` | `None` | Label kustom opsional yang ditambahkan ke nama folder eksperimen otomatis. |
| `--epochs` | `int` | `50` | Jumlah epoch training maksimum. |
| `--batch-size` | `int` | `32` | Ukuran batch untuk DataLoader training dan validasi. |
| `--lr` | `float` | `5e-5` | *Learning rate* awal untuk optimizer `RAdam`. |
| `--weight-decay` | `float` | `0.01` (`1e-2`) | Nilai *weight decay* untuk regularisasi bobot. |
| `--patience` | `int` | `12` | Jumlah epoch tanpa peningkatan *Val Mean Macro-F1* sebelum *Early Stopping* aktif. |
| `--num-workers` | `int` | `4` | Jumlah *worker process* pada PyTorch DataLoader. |
| `--seed` | `int` | `42` | *Random seed* untuk reproduktibilitas pelatihan dan pembagian dataset. |
| `--no-pretrained` | `flag` | `False` | Menonaktifkan bobot *pretrained* ImageNet (melatih dari nol). |
| `--no-amp` | `flag` | `False` | Menonaktifkan *Automatic Mixed Precision* (FP16) saat berjalan di CUDA. |

#### `evaluate.py`

| Parameter | Tipe | Default | Deskripsi |
| :--- | :---: | :---: | :--- |
| `--data-root` | `Path` | `C:\231402046\tubes_pacd\data_tubes` | Path menuju direktori root dataset (`data_tubes`). |
| `--output-dir` | `Path` | `None` | Direktori hasil run yang akan dievaluasi. Jika kosong, otomatis memilih run terbaru di `outputs/`. |
| `--checkpoint` | `Path` | `None` | Path eksplisit ke file checkpoint `best_model.pth`. |
| `--history` | `Path` | `None` | Path eksplisit ke file `training_history.json` untuk menggambar kurva training. |
| `--batch-size` | `int` | `32` | Ukuran batch saat inferensi pada *test set*. |
| `--num-workers` | `int` | `4` | Jumlah *worker process* DataLoader. |
| `--seed` | `int` | `None` | Seed split dataset. Jika kosong, otomatis mewarisi `seed` yang tersimpan di dalam checkpoint. |
| `--tta` | `flag` | `False` | Mengaktifkan **4-View Test-Time Augmentation** (original, *horizontal flip*, 92% *center crop*, dan *hflip crop*). |

---

### B. Swin-Base 384 (`mangrove_swin_base_patch4_window12_384`)

#### `train.py`

| Parameter | Tipe | Default | Deskripsi |
| :--- | :---: | :---: | :--- |
| `--data-root` | `Path` | `C:\231402046\tubes_pacd\data_tubes` | Path menuju direktori root dataset (`data_tubes`). |
| `--output-dir` | `Path` | `None` | Direktori output eksplisit. Jika kosong, otomatis membuat subfolder unik di dalam `outputs/`. |
| `--exp-name` | `str` | `None` | Label kustom opsional yang ditambahkan ke nama folder eksperimen otomatis. |
| `--epochs` | `int` | `50` | Jumlah epoch training maksimum. |
| `--batch-size` | `int` | `16` | Ukuran batch untuk DataLoader (disesuaikan dengan resolusi `384×384`). |
| `--lr` | `float` | `3e-5` | *Learning rate* awal untuk optimizer `RAdam`. |
| `--weight-decay` | `float` | `0.01` (`1e-2`) | Nilai *weight decay* untuk regularisasi bobot. |
| `--patience` | `int` | `12` | Jumlah epoch tanpa peningkatan *Val Mean Macro-F1* sebelum *Early Stopping* aktif. |
| `--num-workers` | `int` | `4` | Jumlah *worker process* DataLoader. |
| `--seed` | `int` | `42` | *Random seed* untuk reproduktibilitas dan pembagian dataset. |
| `--no-pretrained` | `flag` | `False` | Menonaktifkan bobot *pretrained* ImageNet-22k/1k. |
| `--no-amp` | `flag` | `False` | Menonaktifkan *Automatic Mixed Precision* (FP16). |
| `--no-leaf-augmented` | `flag` | `False` | Menonaktifkan penyertaan folder `data_daun_mangrove/*/augmented/` pada split *train* (secara default aktif secara *leak-free* khusus untuk citra train). |

#### `evaluate.py`

| Parameter | Tipe | Default | Deskripsi |
| :--- | :---: | :---: | :--- |
| `--data-root` | `Path` | `C:\231402046\tubes_pacd\data_tubes` | Path menuju direktori root dataset (`data_tubes`). |
| `--output-dir` | `Path` | `None` | Direktori hasil run yang akan dievaluasi (otomatis memilih run terbaru jika kosong). |
| `--checkpoint` | `Path` | `None` | Path eksplisit ke file checkpoint `best_model.pth`. |
| `--history` | `Path` | `None` | Path eksplisit ke file `training_history.json`. |
| `--batch-size` | `int` | `16` | Ukuran batch saat inferensi evaluasi. |
| `--num-workers` | `int` | `4` | Jumlah *worker process* DataLoader. |
| `--seed` | `int` | `None` | Seed split dataset (otomatis mewarisi dari checkpoint jika kosong). |
| `--tta` | `flag` | `False` | Mengaktifkan **4-View Test-Time Augmentation** (original, *hflip*, 92% *center crop*, *hflip crop*). |

---

### C. EVA02-Base 448 (`mangrove_eva02_base_448`)

#### `train.py`

| Parameter | Tipe | Default | Deskripsi |
| :--- | :---: | :---: | :--- |
| `--task` | `str` | `all` | Memilih model task yang dilatih: `fruit`, `leaf`, `ripeness`, atau `all` (melatih ketiganya berurutan). |
| `--data-root` | `Path` | `C:\231402046\tubes_pacd\data_tubes` | Path menuju direktori root dataset (`data_tubes`). |
| `--output-dir` | `Path` | `None` | Direktori output eksplisit (hanya berlaku jika `--task` bukan `all`; jika kosong otomatis membuat `outputs/<timestamp>[_<exp_name>]_<task>/`). |
| `--exp-name` | `str` | `None` | Label kustom opsional yang disisipkan pada nama folder run otomatis. |
| `--epochs` | `int` | `30` | Jumlah epoch maksimum per task. |
| `--batch-size` | `int` | `8` | Ukuran *micro-batch* per langkah forward/backward. |
| `--grad-accum` | `int` | `2` | Jumlah langkah *gradient accumulation* (*effective batch size* = `batch_size × grad_accum` = `16`). |
| `--patience` | `int` | `8` | Batas *Early Stopping* berdasarkan *Val Macro-F1* (dengan *tie-breaker* *Val Loss*). |
| `--backbone-lr` | `float` | `1.5e-5` | *Learning rate* khusus untuk parameter backbone EVA-02 (*Differential LR*). |
| `--head-lr` | `float` | `1.5e-4` | *Learning rate* khusus untuk modul SPM, Aux Spatial Head, dan Classifier Head. |
| `--weight-decay` | `float` | `0.01` (`1e-2`) | Nilai *weight decay* untuk optimizer `AdamW`. |
| `--ema-decay` | `float` | `0.995` | Faktor peluruhan (*decay*) untuk *Exponential Moving Average* (`ModelEmaV2`). |
| `--num-workers` | `int` | `4` | Jumlah *worker process* DataLoader. |
| `--seed` | `int` | `42` | *Random seed* untuk reproduktibilitas dan pembagian dataset. |
| `--no-pretrained` | `flag` | `False` | Menonaktifkan bobot *pretrained* EVA-02. |
| `--no-amp` | `flag` | `False` | Menonaktifkan *Automatic Mixed Precision* (FP16). |

#### `evaluate.py`

| Parameter | Tipe | Default | Deskripsi |
| :--- | :---: | :---: | :--- |
| `--task` | `str` | `all` | Memilih task yang dievaluasi: `fruit`, `leaf`, `ripeness`, atau `all` (otomatis menghasilkan `combined_test_metrics.json`). |
| `--data-root` | `Path` | `C:\231402046\tubes_pacd\data_tubes` | Path menuju direktori root dataset (`data_tubes`). |
| `--output-dir` | `Path` | `None` | Direktori run yang dievaluasi (berlaku jika `--task` bukan `all`; jika kosong otomatis memilih run terakhir per task). |
| `--checkpoint` | `Path` | `None` | Path eksplisit ke file `best_model.pth` (berlaku jika `--task` bukan `all`). |
| `--batch-size` | `int` | `8` | Ukuran batch saat inferensi evaluasi. |
| `--num-workers` | `int` | `4` | Jumlah *worker process* DataLoader. |
| `--seed` | `int` | `None` | Seed split dataset (otomatis mewarisi `seed` dari checkpoint jika kosong). |
| `--tta` | `flag` | `False` | Mengaktifkan **Task-Specific TTA**: **2-View** untuk `fruit` & `leaf` (Original, H-Flip) dan **4-View** untuk `ripeness` (Original, H-Flip, 92% Center Crop, Zoom + H-Flip). |
| `--use-raw` | `flag` | `False` | Mengevaluasi bobot mentah (`model_state_dict`) alih-alih bobot EMA (`ema_state_dict`). |

---

## 📝 Lisensi & Kredit

Dikembangkan sebagai **Proyek Akhir Mata Kuliah Pemrosesan dan Analisis Citra Digital (PACD)** menggunakan ekosistem PyTorch, `timm`, OpenCV, dan Scikit-Learn.
