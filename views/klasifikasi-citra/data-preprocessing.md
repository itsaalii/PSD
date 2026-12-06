# Data Preprocessing

Tahap *Data Preprocessing* pada proyek ini dirancang untuk memutus seluruh jalur kebocoran data (*data leakage*) dan menjamin paritas transformasi piksel antara citra dataset statis, foto unggahan pengguna, dan umpan video kamera $16:9$.

## 1. Deduplikasi MD5 dan Normalisasi Orientasi EXIF

Sebelum ekstraksi fitur dijalankan, `load_unique_dataset` di `train_pipeline.py` memindai seluruh berkas di folder `Citra/rapi/` dan `Citra/berantakan/` menggunakan ringkasan hash MD5 biner. Dari 300 berkas awal, ditemukan 10 berkas duplikat identik yang disaring keluar sehingga tersisa **290 citra unik**.

Setelah lolos deduplikasi, setiap citra dibuka lewat `ImageOps.exif_transpose` pada `load_image_exif_bgr` di `feature_extractor.py`. Langkah ini membaca tag orientasi kamera ponsel (EXIF orientation) lalu memutar piksel ke posisi tegak yang sebenarnya sebelum dikonversi ke format BGR OpenCV. Tanpa langkah ini, foto potret ponsel dari galeri dapat terbaca miring $90^\circ$ sehingga fitur arah gradien HOG (`hog_bin_0` vs `hog_bin_4`) dan anisotropi GLCM menjadi tertukar.

## 2. Center-Crop Persegi 1:1 dan Resize 256x256

Foto unggahan umumnya berasio $4:3$ atau $3:4$, sedangkan kamera web, Camo Studio, dan pratinjau langsung mengirim bingkai $16:9$ ($1280 \times 720$). Jika citra $1280 \times 720$ langsung diubah ukurannya ke $256 \times 256$, sumbu horizontal menyusut lebih kuat daripada sumbu vertikal sehingga sepatu tampak terdistorsi dan sudut gradien bergeser.

Untuk mengatasinya, `center_crop_square_resize` memotong area tengah berbentuk persegi dengan sisi $s = \min(H, W)$ sebelum melakukan *downsampling* area (`cv2.INTER_AREA`) ke $256 \times 256$:

$$y_0 = \left\lfloor \frac{H - s}{2} \right\rfloor, \qquad x_0 = \left\lfloor \frac{W - s}{2} \right\rfloor, \qquad I_{\text{crop}} = I\left[y_0 : y_0 + s,\; x_0 : x_0 + s\right]$$

Pemotongan persegi ini membuat objek sepatu di area tengah memiliki proporsi geometri yang identik baik saat diuji dari foto $4:3$ maupun dari kamera *live* $16:9$.

## 3. Penapisan Derau Gaussian dan Penajaman Kontras CLAHE

Setelah citra berukuran $256 \times 256$ diubah menjadi citra keabuan $I_{\text{gray}}$, diterapkan penapisan Gaussian $3 \times 3$ ($\sigma = 0{,}6$) untuk meredam derau sensor frekuensi tinggi kamera beresolusi rendah, kemudian diikuti pemerataan histogram adaptif terbatas (*Contrast Limited Adaptive Histogram Equalization*, CLAHE) dengan `clipLimit=2.0` pada ubin lokal $8 \times 8$.

CLAHE menormalkan kontras lokal di tiap ubin $32 \times 32$ piksel sambil membatasi penguatan histogram agar latar belakang polos tidak memunculkan artefak butiran. Khusus untuk perhitungan matriks GLCM, intensitas pasca-CLAHE dikuantisasi menjadi 32 level (`img_clahe >> 3`) guna memadatkan ruang matriks kookurensi menjadi $32 \times 32$ dan mempercepat ekstraksi fitur secara *real-time*.

## 4. Pemisahan Grup Bebas Kebocoran dan Augmentasi Fold Latih

Untuk memastikan evaluasi tidak memprediksi variasi dari foto atau ruangan yang sama, `train_pipeline.py` menerapkan `StratifiedGroupKFold(n_splits=10)` menggunakan `group_prefix` yang diekstrak dari awalan NIM/lokasi pada nama berkas (total 164 grup unik).

Di dalam setiap lipatan $k \in \{1, \dots, 10\}$:
1. Seluruh citra dari grup validasi dipisahkan sebagai `va_idx` (tidak tersentuh augmentasi maupun penskalaan).
2. Hanya citra dari grup latih `tr_idx` yang diperbanyak 4 kali menggunakan `make_train_augmentations`: `baseline` (citra asli), `flip_horizontal` (pencerminan horizontal), `cam_lowlight_jpeg` ($\alpha = 0{,}85, \beta = -12$, `GaussianBlur(3x3, 0.7)`, kompresi JPEG kualitas 85), serta `cam_bright_flip` (pencerminan horizontal dengan $\alpha = 1{,}15, \beta = +12$ dan `GaussianBlur(3x3, 0.5)`).

```text
290 Citra Unik (164 Grup)
  │
  ├──► Kelompok Latih Fold-k (tr_idx) ──► 4x Augmentasi ──► Fit StandardScaler ──► Latih Ensemble
  │
  └──► Kelompok Validasi Fold-k (va_idx) ──► Transformasi (Scaler Fold-k) ──► Uji Clean & Uji SimLive
```

## 5. Simulasi Stres Domain Kamera Live (SimLive)

Selain menguji citra asli (*Clean*), `simulate_live_camera_frame` menghasilkan versi stres kamera *live* untuk setiap citra di fold validasi melalui transformasi berurutan:
- Pemotongan paksa rasio $16:9$ dan resize ke $1280 \times 720$.
- Pergeseran eksposur acak ($\alpha \in [0{,}82, 1{,}18]$, $\beta \in [-18, 18]$) dan penggeseran *white balance* per kanal RGB ($g_c \in [0{,}90, 1{,}10]$).
- Penambahan *blur* Gaussian ($3 \times 3, \sigma = 0{,}7$), derau sensor Gaussian $\mathcal{N}(0, 4{,}0^2)$, serta kompresi ulang JPEG kualitas $85$.

Pengujian pada pasangan *Clean* dan *SimLive* ini memvalidasi secara objektif apakah fitur dan model tetap bertahan saat berpindah dari berkas galeri ke aliran kamera langsung.

## 6. Standardisasi Z-Score (`StandardScaler`)

Karena rentang ke-43 fitur sangat beragam (misalnya `edge_density` $\in [0, 1]$ sementara `sift_num_kp` mencapai ratusan), seluruh vektor fitur dinormalisasi menggunakan `StandardScaler` yang hanya di-*fit* pada data latih fold yang bersangkutan:

$$z_j = \frac{x_j - \mu_j^{\text{train}}}{\sigma_j^{\text{train}}}$$

Untuk model produksi akhir, `final_scaler` di-*fit* pada seluruh $290 \times 4 = 1.160$ baris sampel latih teraugmentasi dan disimpan di dalam bundel `.pkl` bersama model ansambel.
