# Data Preprocessing

Tahap *Data Preprocessing* pada proyek ini dirancang untuk memutus seluruh jalur kebocoran data (*data leakage*), menjamin paritas transformasi piksel antara pelatihan dan inferensi pada kedua mesin (ML dan DL), serta memastikan deteksi manusia oleh YOLO tetap akurat pada bingkai kamera $16:9$ penuh.

## 1. Deduplikasi MD5 dan Normalisasi Orientasi EXIF

Sebelum ekstraksi fitur atau embedding dijalankan, `load_unique_dataset` (identik di `train_pipeline.py` dan `train_dl_pipeline.py`) memindai seluruh berkas pada folder `Citra/rapi/` dan `Citra/berantakan/` menggunakan ringkasan hash MD5 biner. Dari `300` berkas awal, `10` berkas duplikat identik disaring keluar sehingga tersisa **290 citra unik**.

Setelah lolos deduplikasi, setiap citra dibuka melalui `ImageOps.exif_transpose` pada `load_image_exif_bgr` di `feature_extractor.py`. Langkah ini membaca tag orientasi kamera ponsel (EXIF orientation) lalu memutar piksel ke posisi tegak yang sebenarnya sebelum dikonversi ke format BGR OpenCV. Tanpa normalisasi EXIF, foto potret galeri ponsel dapat terbaca miring $90^\circ$ sehingga orientasi gradien HOG, anisotropi GLCM, maupun patch spasial Vision Transformer menjadi tertukar.

## 2. Jalur Deteksi Manusia YOLO (Frame Penuh) vs Jalur Klasifikasi (Center-Crop 1:1)

Salah satu perbedaan arsitektural penting pada sistem *real-time* adalah pemisahan resolusi masukan antara detektor manusia dan pengklasifikasi sepatu:

1. **Masukan Frame Penuh untuk YOLO Gate (`human_presence_gate.py`)**:
   `YoloHumanDetector.detect_person` memproses bingkai BGR penuh ($1280 \times 720$ pada webcam/Camo atau $640 \times 480$ pada ESP32-CAM) **sebelum** pemotongan persegi $1:1$, dengan ukuran inferensi `imgsz=480` dan ambang kepercayaan `conf=0.25`. Dengan cara ini, orang yang berada di sisi kiri atau kanan area kamera $16:9$ sudah terdeteksi sejak memasuki bingkai sebelum sempat menutupi sepatu di area tengah.
2. **Center-Crop Persegi $1:1$ untuk Klasifikasi (`feature_extractor.py` & `dl_model_utils.py`)**:
   Foto galeri umumnya berasio $4:3$ atau $3:4$, sedangkan kamera web dan Camo Studio mengirim bingkai $16:9$. Agar bentuk sepatu tidak terdistorsi saat diubah ukurannya, baik jalur ML maupun DL memotong area tengah berbentuk persegi dengan sisi $s = \min(H, W)$:

$$y_0 = \left\lfloor \frac{H - s}{2} \right\rfloor, \qquad x_0 = \left\lfloor \frac{W - s}{2} \right\rfloor, \qquad I_{\text{crop}} = I\left[y_0 : y_0 + s,\; x_0 : x_0 + s\right]$$

## 3. Prapemrosesan Khusus Jalur Classical ML

Setelah pemotongan persegi $1:1$:
1. **Downsampling Area $256 \times 256$**: `center_crop_square_resize` mengubah ukuran $I_{\text{crop}}$ ke $256 \times 256$ piksel menggunakan interpolasi `cv2.INTER_AREA`.
2. **Penapisan Derau Gaussian dan CLAHE**: Citra keabuan $I_{\text{gray}}$ dihaluskan dengan filter Gaussian $3 \times 3$ ($\sigma = 0{,}6$) untuk meredam derau sensor kamera, lalu ditingkatkan kontras lokalnya dengan CLAHE (`clipLimit=2.0`, grid $8 \times 8$). Untuk GLCM, intensitas pasca-CLAHE dikuantisasi menjadi 32 level (`img_clahe >> 3`).
3. **Standardisasi Z-Score (`StandardScaler`)**: Ke-43 fitur numerik distandardisasi menggunakan `StandardScaler` yang di-*fit* **hanya** pada data latih di tiap fold:

$$z_j = \frac{x_j - \mu_j^{\text{train}}}{\sigma_j^{\text{train}}}$$

Untuk bundel produksi `model_terbaik_penataan_sepatu.pkl`, `final_scaler` di-*fit* pada seluruh $290 \times 4 = 1.160$ baris sampel latih teraugmentasi.

## 4. Prapemrosesan Khusus Jalur Deep Learning (`dl_model_utils.py`)

Pada jalur *Deep Learning* (`train_dl_pipeline.py` dan `dl_model_utils.py`), citra hasil *center-crop* $1:1$ dikonversi ke objek RGB `PIL.Image` melalui `center_crop_square_pil`, kemudian melewati tahapan berikut:

1. **Transformasi Backbone `timm`**:
   Menggunakan konfigurasi deterministik `timm.data.create_transform(**data_cfg, is_training=False)`. Untuk model terpilih `ViT-Small (vit_small_patch16_224.augreg_in21k_ft_in1k)`, citra diubah ukurannya ke $224 \times 224$ piksel dengan interpolasi *bicubic* dan dinormalisasi dengan $\mu = (0{,}5, 0{,}5, 0{,}5)$ serta $\sigma = (0{,}5, 0{,}5, 0{,}5)$ pada ketiga kanal RGB:

$$\tilde{I}_c(x,y) = \frac{I_c(x,y)/255 - 0{,}5}{0{,}5} \in [-1, 1], \qquad c \in \{R, G, B\}$$

   Sementara itu, untuk model pembanding *scratch* `CustomCNN`, citra $1:1$ diubah ukurannya ke $80 \times 80$ piksel (*bilinear*) dan dinormalisasi dengan rumus yang sama.

2. **Normalisasi $L_2$ Vektor Embedding**:
   Sebelum masuk ke `MLPClassifierHead`, vektor embedding $\mathbf{e} \in \mathbb{R}^d$ keluaran *backbone* (misalnya $d = 384$ pada `ViT-Small`) dinormalisasi $L_2$ per baris melalui `l2_normalize_np` (saat pelatihan) dan `torch.nn.functional.normalize(..., p=2, dim=1)` (saat inferensi):

$$\hat{\mathbf{e}} = \frac{\mathbf{e}}{\|\mathbf{e}\|_2 + 10^{-8}}$$

   Normalisasi $L_2$ memproyeksikan seluruh *embedding* ke hipersfer satuan sehingga lapisan klasifikasi lebih stabil terhadap variasi skala aktivasi antar-citra.

3. **2-View Horizontal Flip Test-Time Augmentation (TTA)**:
   Saat validasi dan inferensi produksi (`predict_dl_bgr`), citra persegi $I_{\text{pil}}$ diprediksi bersama versi pencerminan horizontalnya (`Image.FLIP_LEFT_RIGHT`) dalam satu *batch* berukuran 2 untuk meredam sensitivitas orientasi asimetris.

## 5. Pemisahan Grup Bebas Kebocoran dan Augmentasi Fold Latih

Untuk memastikan evaluasi mencerminkan generalisasi ke ruangan atau lingkungan baru, `train_pipeline.py` dan `train_dl_pipeline.py` memakai skema pemisahan yang **identik**: `StratifiedGroupKFold(n_splits=10)` berbasis `group_prefix` (`164` grup NIM/lokasi unik).

Di dalam setiap lipatan $k \in \{1, \dots, 10\}$:
1. Seluruh citra dari grup validasi dipisahkan sebagai `va_idx` tanpa tersentuh augmentasi maupun *fitting* penskala.
2. Hanya citra dari grup latih `tr_idx` yang diperbanyak `4x` menggunakan `make_train_augmentations` di `feature_extractor.py`:
   - `baseline`: citra asli EXIF-normal.
   - `flip_horizontal`: pencerminan horizontal (`cv2.flip(img, 1)`).
   - `cam_lowlight_jpeg`: penurunan pencahayaan dan kontras ($\alpha = 0{,}85, \beta = -12$), `GaussianBlur(3x3, 0.7)`, serta kompresi ulang JPEG kualitas `85`.
   - `cam_bright_flip`: pencerminan horizontal dengan peningkatan eksposur ($\alpha = 1{,}15, \beta = +12$) dan `GaussianBlur(3x3, 0.5)`.

```text
290 Citra Unik (164 Grup Lokasi/NIM)
  │
  ├──► Kelompok Latih Fold-k (tr_idx) ──► 4x Augmentasi Domain-Kamera
  │      ├─ Jalur ML: Fit StandardScaler -> Latih Weighted Soft Voting Ensemble
  │      └─ Jalur DL: Ekstrak Embedding + L2-Norm -> Latih MLPClassifierHead
  │
  └──► Kelompok Validasi Fold-k (va_idx) ──► Uji Clean (+ 2-View TTA utk DL) & Uji SimLive
```

## 6. Simulasi Stres Domain Kamera Live (*SimLive*)

Selain menguji citra asli (*Clean*), `simulate_live_camera_frame` menghasilkan versi stres kamera *live* untuk setiap citra di fold validasi (`seed = 100 + idx`) dengan rangkaian distorsi berikut:
- Pemotongan paksa ke rasio $16:9$ dan *resize* ke resolusi $1280 \times 720$.
- Pergeseran eksposur acak ($\alpha \in [0{,}82, 1{,}18]$, $\beta \in [-18, 18]$) dan penggeseran *white balance* per kanal RGB ($g_c \in [0{,}90, 1{,}10]$).
- Penambahan *blur* Gaussian ($3 \times 3, \sigma = 0{,}7$), derau sensor Gaussian $\mathcal{N}(0, 4{,}0^2)$, serta kompresi ulang JPEG kualitas `85`.

Pengujian pasangan *Clean* dan *SimLive* pada fold validasi yang sama membuktikan seberapa tangguh baik model *Classical ML* maupun *Deep Learning* saat menghadapi degradasi kualitas umpan kamera langsung.
