# Klasifikasi Citra

Bab ini mendokumentasikan proyek klasifikasi citra penataan sepatu *real-time* (**ShoeSense AI**) yang membedakan susunan sepatu **rapi** (`1`) dan **berantakan** (`0`) menggunakan arsitektur **Dual-Engine AI**—menggabungkan *Deep Learning* (**ViT-Small**, default di antarmuka web) dan *Classical Machine Learning* non-*neural network* (**43 fitur *domain-invariant***)—serta dilengkapi **YOLO Human Presence Gate** (`yolo11n.pt`) untuk mencegah pemicu klasifikasi dan alarm keliru saat ada orang di depan rak sepatu atau saat kamera bergetar. Seluruh kode sumber, skrip pelatihan, bobot model, firmware ESP32-CAM / ESP32-S3 CAM, dan antarmuka web tersedia pada repositori [itsaalii/image-classification-realtime](https://github.com/itsaalii/image-classification-realtime).

Dataset bersih proyek ini terdiri atas **290 citra unik** bebas duplikat MD5 (`144` rapi dan `146` berantakan) yang berasal dari **164 grup lingkungan/NIM** dan diaugmentasi eksklusif di dalam fold pelatihan menjadi **1.160 sampel**. Evaluasi bebas kebocoran data (*zero data leakage*) menggunakan `10-Fold StratifiedGroupKFold` menunjukkan:
- **Engine Deep Learning (`ViT-Small` + *Regularized MLP Head* + *2-View Horizontal Flip TTA*)**: mencapai akurasi **98,62%** pada citra asli (*Clean*), F1-score **0,9861**, ROC-AUC **0,9987**, serta akurasi **97,59%** pada simulasi kamera *live* (*SimLive* $1280 \times 720$, ROC-AUC **0,9944**) pada ambang $\tau = 0{,}55$.
- **Engine Classical ML (*Weighted Soft Voting Ensemble* 43 fitur)**: menggabungkan `SVC (RBF)`, `ExtraTreesClassifier`, `GradientBoostingClassifier`, dan `LogisticRegression` tanpa *neural network*, mencapai akurasi **89,31%** (*Clean*, F1 **0,8912**) dan **87,93%** (*SimLive*) dengan ROC-AUC **0,9395** pada ambang $\tau = 0{,}48$.

## Ringkasan Spesifikasi Proyek

Tabel berikut merangkum parameter utama pipeline *Classical ML* (`train_pipeline.py`), *Deep Learning* (`train_dl_pipeline.py`), *YOLO Human Gate* (`human_presence_gate.py`), serta server inferensi produksi pada `app_upload_modern.py`.

| Aspek | Nilai di Kode | Keterangan |
|---|---|---|
| Tugas klasifikasi | Biner (`berantakan = 0`, `rapi = 1`) | Klasifikasi keteraturan susunan sepatu |
| Citra unik bersih | 290 citra (dari 300 berkas awal) | 10 berkas duplikat identik disaring berdasarkan hash MD5 |
| Validasi utama | `10-Fold StratifiedGroupKFold` (164 grup) | Augmentasi 4x eksklusif pada fold latih (1.160 sampel latih) |
| Prapemrosesan bersama | EXIF *transpose* + *center-crop* $1:1$ | Menjaga rasio aspek antara foto unggahan $4:3$ dan kamera $16:9$ |
| Engine DL (Default Web) | `vit_small_patch16_224.augreg_in21k_ft_in1k` + MLP + 2-View TTA | Resize $224 \times 224$ bicubic, embedding $384\text{D}$ ternormalisasi $L_2$, $\tau = 0{,}55$, `model_dl_terbaik_penataan_sepatu.pt` |
| Kinerja DL (`ViT-Small`) | Clean **98,62%**, SimLive **97,59%** | ROC-AUC **0,9987** (*Clean*) dan **0,9944** (*SimLive*) |
| Engine Classical ML | 43 fitur *domain-invariant* + *Weighted Soft Voting* | SVM RBF ($2{,}0$), Extra Trees ($2{,}0$), Gradient Boosting ($1{,}5$), LogReg ($1{,}0$), $\tau = 0{,}48$, `model_terbaik_penataan_sepatu.pkl` |
| Kinerja Classical ML | Clean **89,31%**, SimLive **87,93%** | Non-*neural network*, `StandardScaler`, ROC-AUC **0,9395** (*Clean* & *SimLive*) |
| Deteksi manusia *real-time* | `YoloHumanDetector` (`yolo11n.pt`) + `HumanExitGate` | Kelas COCO `0` (`person`), `conf=0.25`, `imgsz=480`, `enter_frames=2`, `exit_settle_sec=1.0` |
| Jalur Deployment | Flask + Gunicorn + React 19 + Camo Studio + ESP32-CAM + Docker | Port container `5000` (port host Docker `8093 -> 5000`), UDP discovery port `4210` |

## Alur Pemrosesan Citra dan Inferensi Real-Time

Pada sistem *real-time* (kamera web, ESP32-CAM, dan Camo Studio), setiap bingkai penuh terlebih dahulu dievaluasi oleh `HumanExitGate` berbasis YOLOv11 Nano sebelum diteruskan ke salah satu dari dua mesin klasifikasi yang dipilih pengguna:

```text
Citra / Bingkai Masuk (Upload / Webcam 1280x720 / Camo Studio / ESP32-CAM 640x480)
  │
  ├──► [Gerbang Manusia YOLO — yolo11n.pt (Frame Penuh, imgsz=480, conf=0.25)]
  │      ├─ Ada manusia ('person') -> Tahan prediksi & alarm (HTTP 409 di /predict)
  │      └─ Manusia keluar frame >= 1,0 detik -> Picu 1x klasifikasi otomatis
  │
  ▼
Normalisasi Orientasi EXIF (load_image_exif_bgr) ──► Center-Crop Persegi 1:1
  │
  ├──► [Jalur DL (Default)] Resize 224x224 Bicubic + Norm(0.5) -> ViT-Small (384D)
  │      └─ L2-Norm -> MLPClassifierHead -> 2-View Horizontal Flip TTA -> P_rapi >= 0,55
  │
  └──► [Jalur ML (Non-NN)] Resize 256x256 -> Blur + CLAHE -> 43 Fitur Domain-Invariant
         └─ StandardScaler -> Weighted Soft Voting (SVM, ET, GB, LR) -> P_rapi >= 0,48
  │
  ▼
Status Rapi / Berantakan ──► UI React 19 + Audio Peringatan / Kontrol LED & Buzzer ESP32
```

## Struktur Sub-Bab CRISP-DM

Dokumentasi pada bab ini disusun ke dalam enam sub-bab mengikuti siklus CRISP-DM (*Cross-Industry Standard Process for Data Mining*):

1. [Business Understanding](business-understanding.md): latar belakang pemantauan kerapian area sepatu secara *real-time*, masalah kebocoran data pada versi awal, kebutuhan gerbang deteksi manusia YOLO dan mesin ganda (ML + DL), rumusan masalah, tujuan proyek, serta kriteria keberhasilan.
2. [Data Understanding](data-understanding.md): struktur dataset `Citra/`, deduplikasi MD5 pada 290 citra unik, perumusan matematis 43 fitur *domain-invariant* di `feature_extractor.py`, analisis daya pisah ANOVA F-score, serta ringkasan representasi embedding arsitektur *Deep Learning*.
3. [Data Preprocessing](data-preprocessing.md): normalisasi EXIF, *center-crop* $1:1$, penapisan derau dan CLAHE, prapemrosesan khusus jalur *Deep Learning* dan *YOLO Human Gate*, protokol *zero-leakage* `StratifiedGroupKFold`, augmentasi eksklusif fold latih, simulasi stres kamera *live* (*SimLive*), dan normalisasi `StandardScaler` serta $L_2$.
4. [Modeling](modeling.md): perumusan matematis *Weighted Soft Voting Ensemble* (43 fitur), perumusan arsitektur *Deep Learning* `ViT-Small` + *Regularized `MLPClassifierHead`* + *2-View Flip TTA* (beserta 8 arsitektur pembanding), penalaan ambang batas ($\tau_{\text{ML}} = 0{,}48$, $\tau_{\text{DL}} = 0{,}55$), dan pemodelan *state machine* `HumanExitGate`.
5. [Evaluation](evaluation.md): perbandingan lengkap 10 metode (DL vs Classical ML) pada `hasil_perbandingan_deep_learning.csv`, evaluasi mendalam `ViT-Small` (*Clean* vs *SimLive*, matriks konfusi, ROC-AUC), rincian 10 lipatan dan kinerja *Classical ML Ensemble*, uji perbandingan latensi inferensi langsung, serta ringkasan evolusi eksperimen awal (`main.ipynb`).
6. [Deployment](deployment.md): bundel artefak produksi (`.pt`, `.pkl`, `yolo11n.pt`), backend Flask + Gunicorn (`app_upload_modern.py`) beserta seluruh endpoint REST API, antarmuka React 19 (`UploadZone`, `CameraZone`, `Esp32Zone`, `HumanBoxOverlay`), aplikasi desktop `camo_kamera_hp.py`, firmware universal ESP32-CAM (`esp32/shoe_sense_esp32s3.ino`), dan pengemasan Docker multi-tahap (`8093:5000`).
