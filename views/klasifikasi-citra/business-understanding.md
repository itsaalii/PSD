# Business Understanding

Proyek klasifikasi citra *real-time* ini (**ShoeSense AI**) membangun sistem pemantauan penataan sepatu secara otomatis untuk membedakan area penyimpanan sepatu yang **rapi** (`1`) dari area yang **berantakan** (`0`). Sistem dirancang dengan arsitektur **Dual-Engine AI** (*Deep Learning* `ViT-Small` dan *Classical Machine Learning* non-*neural network*) yang dipadukan dengan **YOLO Human Presence Gate** (`yolo11n.pt`) agar dapat berjalan andal pada unggahan foto, kamera web langsung, aplikasi desktop Camo Studio, maupun modul mikrokontroler ESP32-CAM / ESP32-S3 CAM.

## 1. Latar Belakang Operasional dan Masalah Teknis

Pada area masuk ruang praktikum, laboratorium, musala, atau hunian bersama, penumpukan sepatu yang berserakan di lantai mengganggu akses jalan dan kerapian ruangan. Pengawasan manual oleh petugas tidak efisien sepanjang waktu. Dengan kamera pengawas sederhana, sistem dapat memberikan umpan balik otomatis ketika susunan sepatu terdeteksi berantakan melalui antarmuka web, peringatan suara, serta indikator LED/buzzer pada perangkat ESP32-CAM.

Pengembangan sistem pada repositori [itsaalii/image-classification-realtime](https://github.com/itsaalii/image-classification-realtime) menjawab tiga tantangan teknis utama dari iterasi eksperimen sebelumnya:

1. **Kebocoran Data dan Bias Lingkungan pada Versi Awal (`24` Fitur)**:
   Pada eksperimen awal `24` fitur, validasi silang mencatat akurasi `97,83%`, namun akurasi turun drastis di kamera *live* dan bias terhadap warna lantai tertentu. Penelusuran kode menemukan empat akar penyebab:
   - Sebanyak `4` variasi augmentasi (`1.200` baris dari `300` berkas) dibuat sebelum pemecahan `StratifiedKFold`, ditambah `10` berkas duplikat identik (hash MD5 sama), sehingga variasi foto yang sama bocor ke fold validasi.
   - Sebanyak `9` dari `24` fitur berupa statistik warna RGB global seluruh gambar yang mengikat model pada warna ubin lantai tertentu.
   - Foto dataset umumnya berasio $4:3$, sedangkan umpan webcam dan Camo Studio memakai $1280 \times 720$ ($16:9$); pengubahan ukuran langsung ke $512 \times 512$ memampatkan bentuk sepatu, dan `3` berkas memiliki tag rotasi EXIF yang belum dinormalisasi.
   - `ExtraTrees` tanpa batas kedalaman dan `SVC(C=10.0)` menghafal data latih dengan akurasi latih $100\%$.
2. **Kebutuhan Generalisasi Lintas Pencahayaan dan Sudut Kamera (*ML vs DL*)**:
   Meskipun pembaruan ke **43 fitur *domain-invariant*** dan ensemble terregularisasi (`train_pipeline.py`) menaikkan ketahanan *Classical ML* secara signifikan (hingga `89,31%` *Clean* dan `87,93%` *SimLive*), representasi *hand-crafted* masih memiliki keterbatasan pada variasi bentuk sepatu dan bayangan kompleks. Oleh karena itu, ditambahkan jalur **Deep Learning** berbasis *Vision Transformer* (`ViT-Small`) pada `train_dl_pipeline.py` tanpa menghapus jalur *Classical ML* non-*neural network*.
3. **Pemicu Klasifikasi Keliru pada Pemantauan *Real-Time***:
   Pada pemantauan video *live*, pendekatan perbandingan selisih piksel (*frame difference*) mudah terpicu oleh getaran kamera, perubahan cahaya ruangan, atau saat seseorang masih berdiri/berjalan di depan rak sepatu sehingga sepatu tertutup oleh kaki atau tubuh orang tersebut. Untuk mengatasinya, `human_presence_gate.py` menghadirkan *state machine* `HumanExitGate` berbasis `yolo11n.pt` yang menahan klasifikasi dan alarm selama ada manusia, lalu memicu klasifikasi tepat satu kali setelah manusia benar-benar meninggalkan area kamera.

## 2. Rumusan Masalah

Permasalahan bisnis dan rekayasa data yang diselesaikan dalam proyek ini mencakup lima poin utama:

1. Bagaimana membersihkan dataset citra dari duplikat identik dan bias orientasi EXIF, serta menyeragamkan aspek rasio antara foto $4:3$ dan kamera $16:9$ tanpa mendistorsi geometri sepatu?
2. Bagaimana merancang fitur *Classical ML* non-*neural network* yang *domain-invariant* terhadap warna lantai dan pencahayaan ruangan pada `feature_extractor.py`?
3. Bagaimana mengevaluasi arsitektur *Deep Learning* modern (*CNN* dan *Vision Transformer*) di bawah protokol *zero data leakage* (`10-Fold StratifiedGroupKFold`) yang identik dengan *Classical ML* untuk meningkatkan akurasi pada kondisi *Clean* maupun *SimLive*?
4. Bagaimana mencegah klasifikasi dan alarm berbunyi keliru saat ada orang di depan rak sepatu atau saat kamera bergetar pada aliran video *real-time*?
5. Bagaimana mengintegrasikan mesin ganda (*ViT-Small* & *Classical ML*), gerbang YOLO, kamera web, Camo Studio, dan kamera Wi-Fi ESP32-CAM ke dalam satu aplikasi produksi yang mudah dijalankan secara lokal maupun di kontainer Docker?

## 3. Tujuan Proyek

1. Melakukan kurasi data bebas kebocoran melalui penyaringan duplikat MD5 (`300 -> 290` citra unik dari `164` grup lokasi/NIM), normalisasi orientasi EXIF, dan *center-crop* persegi $1:1$.
2. Membangun dua jalur model yang saling melengkapi pada protokol validasi identik:
   - **Engine Classical ML** (`train_pipeline.py`): 43 fitur *domain-invariant* + *Regularized Weighted Soft Voting Ensemble* (`model_terbaik_penataan_sepatu.pkl`).
   - **Engine Deep Learning** (`train_dl_pipeline.py`): benchmark 9 arsitektur DL dan pelatihan `ViT-Small` + *Regularized MLP Head* + *2-View Flip TTA* (`model_dl_terbaik_penataan_sepatu.pt`).
3. Mengimplementasikan gerbang keberadaan manusia berbasis YOLOv11 Nano (`human_presence_gate.py`) dengan *state machine* `HumanExitGate` untuk skenario pemantauan *real-time* di web, Camo Studio, dan ESP32-CAM.
4. Mengemas seluruh pipeline inferensi ke dalam server Flask + Gunicorn (`app_upload_modern.py`), SPA React 19 (`frontend/`), skrip desktop `camo_kamera_hp.py`, firmware universal `esp32/shoe_sense_esp32s3.ino`, dan `Dockerfile` / `docker-compose.yml`.

## 4. Kriteria Keberhasilan Bisnis dan Teknis

| Kategori | Indikator | Target Desain | Hasil Tercapai |
|---|---|---|---|
| Kebersihan data | Penghapusan duplikat identik dan kebocoran lingkungan | 0 duplikat MD5 dan pemisahan grup uji | 290 citra unik dari 164 grup, 0 duplikat, 0 *missing value* |
| Generalisasi Classical ML (Non-NN) | Akurasi & ROC-AUC `10-Fold StratifiedGroupKFold` (*Clean* & *SimLive*) | Mengungguli model lama (`83,25%` / `70,94%`) | Clean **89,31%**, SimLive **87,93%**, ROC-AUC **0,9395** ($\tau = 0{,}48$) |
| Generalisasi Deep Learning (`ViT-Small`) | Akurasi & ROC-AUC pada protokol `StratifiedGroupKFold` yang identik | Mencapai akurasi $> 97\%$ pada *Clean* dan *SimLive* | Clean **98,62%** (AUC **0,9987**), SimLive **97,59%** (AUC **0,9944**, $\tau = 0{,}55$) |
| Keandalan pemantauan *real-time* | Pencegahan *false trigger* getaran dan oklusi manusia | Hanya memprediksi setelah orang meninggalkan frame | `HumanExitGate` (`yolo11n.pt`, `exit_settle_sec=1.0s`) + blokir `HTTP 409` pada `/predict` |
| Kesiapan operasional | Inferensi *offline* CPU, multi-input, dan kontainerisasi | Mendukung Upload, Webcam, Camo Studio, ESP32-CAM, dan Docker | Bundel ML (`2,40 MB`), DL (`87,13 MB`), YOLO (`5,61 MB`), Docker port `8093 -> 5000` |
