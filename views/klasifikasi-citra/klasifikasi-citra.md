# Klasifikasi Citra

Bab ini mendokumentasikan proyek klasifikasi citra penataan sepatu (**ShoeSense AI**) yang membedakan susunan sepatu **rapi** (`1`) dan **berantakan** (`0`) menggunakan pendekatan *Machine Learning* klasikal tanpa *neural network*. Kode sumber, skrip pelatihan, firmware ESP32-S3, dan antarmuka web tersedia pada repositori [itsaalii/image-classification](https://github.com/itsaalii/image-classification), dan aplikasi produksinya aktif pada [https://image-classification-3.proyeksainsdata.my.id/](https://image-classification-3.proyeksainsdata.my.id/).

Alih-alih memakai arsitektur *deep learning*, proyek ini mengekstraksi **43 fitur *domain-invariant*** secara langsung dari piksel citra melalui `feature_extractor.py`, lalu melatih ansambel *Weighted Soft Voting* yang menggabungkan `SVC (RBF)`, `ExtraTreesClassifier`, `GradientBoostingClassifier`, dan `LogisticRegression` di dalam `train_pipeline.py`. Dataset unik bebas duplikat MD5 terdiri atas **290 citra** (`144` rapi dan `146` berantakan) dari **164 grup lingkungan/NIM**, yang diaugmentasi di dalam fold pelatihan menjadi **1.160 baris fitur**. Pada validasi `10-Fold StratifiedGroupKFold` tanpa kebocoran lingkungan, model mencapai akurasi **89,31%** pada citra asli (*Clean*) dan **87,93%** pada simulasi kamera *live* (*SimLive*), dengan skor ROC-AUC **0,9395** pada kedua skenario.

## Ringkasan Spesifikasi Proyek

Tabel berikut merangkum parameter utama pipeline pelatihan di `train_pipeline.py` dan server inferensi pada `app_upload_modern.py`.

| Aspek | Nilai di Kode | Keterangan |
|---|---|---|
| Tugas klasifikasi | Biner (`berantakan = 0`, `rapi = 1`) | Klasifikasi keteraturan susunan sepatu |
| Batasan metodologi | Klasikal murni (non-*neural network*) | Tanpa CNN, ViT, maupun MLP |
| Citra unik bersih | 290 citra (dari 300 berkas awal) | 10 berkas duplikat identik disaring berdasarkan hash MD5 |
| Prapemrosesan citra | EXIF *transpose*, *center-crop* $1:1$, resize $256 \times 256$ | Menjaga aspek rasio antara foto $4:3$ dan kamera $16:9$ |
| Penajaman lokal | `GaussianBlur(3x3, 0.6)` + CLAHE (`clipLimit=2.0`, $8 \times 8$) | Meredam perbedaan pencahayaan ruangan |
| Dimensi fitur | 43 fitur *domain-invariant* | 3 HSV/kontras, 9 GLCM, 4 tepi, 11 HOG, 4 Hough, 6 kontur/Hu, 6 SIFT |
| Penskalaan fitur | `StandardScaler` (*fit* per fold latih) | Normalisasi Z-score sebelum pelatihan dan inferensi |
| Model terpilih | *Weighted Soft Voting Ensemble* | SVM RBF ($w=2{,}0$), Extra Trees ($w=2{,}0$), Gradient Boosting ($w=1{,}5$), Logistic Regression ($w=1{,}0$) |
| Ambang probabilitas | $\tau = 0{,}48$ (untuk kelas `rapi`) | Dioptimalkan terhadap rata-rata akurasi *Clean* dan *SimLive* |
| Validasi utama | `10-Fold StratifiedGroupKFold` (164 grup) | Clean **89,31%**, SimLive **87,93%**, ROC-AUC **0,9395** |
| Deployment web | Flask + Gunicorn + React 19 + TypeScript + Docker | Aktif di [https://image-classification-3.proyeksainsdata.my.id/](https://image-classification-3.proyeksainsdata.my.id/) |

## Alur Pemrosesan Citra dan Inferensi

Citra masukan dari unggahan foto, kamera web browser, aplikasi desktop Camo Studio, maupun kamera Wi-Fi ESP32-S3 melewati alur tunggal pada `feature_extractor.py` agar urutan dan skala fitur selalu identik antara pelatihan dan produksi.

```text
Citra Masuk (Upload / Webcam 1280x720 / Camo Studio / ESP32-CAM 640x480)
  │
  ▼
Normalisasi Orientasi EXIF -> Center-Crop 1:1 -> Resize 256x256
  │
  ▼
Ekstraksi 43 Fitur (HSV/CLAHE + GLCM + Sobel/Canny + HOG + Hough + Kontur/Hu + SIFT)
  │
  ▼
StandardScaler -> Weighted Soft Voting (SVM, Extra Trees, Gradient Boosting, LogReg)
  │
  ▼
Threshold (P_rapi >= 0,48) -> Status Rapi/Berantakan + Audio Peringatan / LED ESP32
```

## Struktur Sub-Bab CRISP-DM

Dokumentasi pada bab ini disusun ke dalam enam sub-bab mengikuti siklus CRISP-DM (*Cross-Industry Standard Process for Data Mining*):

1. [Business Understanding](business-understanding.md): latar belakang pemantauan kerapian area sepatu, masalah kebocoran data pada versi awal, rumusan masalah, tujuan proyek, dan indikator keberhasilan.
2. [Data Understanding](data-understanding.md): sumber dataset `Citra/`, hasil deduplikasi MD5 pada 290 citra unik, perumusan matematis 43 fitur di `feature_extractor.py`, serta hasil uji daya pisah ANOVA F-score.
3. [Data Preprocessing](data-preprocessing.md): normalisasi EXIF, *center-crop* $1:1$, penapisan derau dan CLAHE, protokol *zero-leakage* `StratifiedGroupKFold`, augmentasi eksklusif fold latih, simulasi stres kamera *live*, dan standardisasi `StandardScaler`.
4. [Modeling](modeling.md): evolusi perbaikan fitur ($24 \to 43$), perumusan matematis keempat estimator dasar dan *Weighted Soft Voting Ensemble*, serta penalaan ambang batas keputusan ($\tau = 0{,}48$).
5. [Evaluation](evaluation.md): rincian hasil per lipatan pada `10-Fold StratifiedGroupKFold`, komparasi model lama vs model baru pada kondisi *Clean* dan *SimLive*, laporan klasifikasi, matriks konfusi, serta kinerja masing-masing estimator dasar.
6. [Deployment](deployment.md): bundel model `.pkl`, server Flask + Gunicorn (`app_upload_modern.py`), antarmuka React 19 (mode foto, kamera *live*, dan ESP32-CAM), aplikasi desktop `camo_kamera_hp.py`, firmware `shoe_sense_esp32s3.ino`, pengemasan Docker, dan tautan deployment publik.
