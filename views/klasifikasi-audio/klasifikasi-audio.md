# Klasifikasi Audio

Bab ini mendokumentasikan proyek klasifikasi dan pemantauan kebisingan audio di Laboratorium Teknik Informatika menggunakan model **Weighted K-Nearest Neighbors (WKNN)** dan fitur Pengolahan Sinyal Digital (PSD). Seluruh kode sumber, artefak model, dan aplikasi web berada pada repositori [itsaalii/audio-classification](https://github.com/itsaalii/audio-classification.git).

Sistem membedakan dua kondisi akustik ruangan, yaitu **berisik** (kelas `1`) dan **non-berisik** (kelas `0`). Sinyal suara diambil dari 200 berkas rekaman MP3 di dalam arsip `berisik.zip` dan `non-berisik.zip`, dipotong memakai jendela geser 4,0 detik dengan pergeseran 1,0 detik, lalu diekstraksi menjadi 16 parameter akustik pada laju sampling $22.050\text{ Hz}$. Hasil ekstraksi membentuk `audio_features_4s.csv` berisi **5.286 segmen valid** dari 199 berkas audio tanpa nilai hilang. Model `Tuned KNN (k=4, distance)` mencapai akurasi uji **97,64%**, presisi kelas berisik **98,60%**, ROC-AUC **0,9915**, dan rata-rata validasi silang 5 lipatan **97,52%** ($\sigma = 0{,}27\%$).

## Ringkasan Konfigurasi Teknis

Tabel berikut merangkum parameter inti yang dipakai mulai dari tahap pelatihan di `train.ipynb` hingga server produksi di `backend/app/config.py`.

| Aspek | Nilai di Kode | Keterangan |
|---|---|---|
| Tugas klasifikasi | Biner (`non-berisik = 0`, `berisik = 1`) | Klasifikasi kondisi akustik ruangan lab |
| Laju sampling ($f_s$) | $22.050\text{ Hz}$ (mono, 16-bit PCM) | Batas Nyquist $11.025\text{ Hz}$ |
| Panjang jendela ($T_{\text{win}}$) | $4{,}0\text{ detik}$ ($88.200\text{ sampel}$) | Panjang segmen tetap untuk latih dan inferensi |
| Pergeseran jendela ($T_{\text{hop}}$) | $1{,}0\text{ detik}$ ($22.050\text{ sampel}$) | Tumpang tindih temporal sebesar $75\%$ |
| Filter jeda hening | $\text{RMS} \ge 0{,}015$ | Diterapkan saat ekstraksi kelas `berisik` dan ambang live |
| Dimensi fitur | 16 fitur PSD | `rms`, `spectral_centroid`, `zcr`, `mfcc_1` sampai `mfcc_13` |
| Penskalaan fitur | `RobustScaler` (`scaler_audio.pkl`) | Menggunakan median ($Q_2$) dan IQR ($Q_3 - Q_1$) |
| Model terpilih | `KNeighborsClassifier(n_neighbors=4, weights='distance', metric='euclidean')` | Disimpan di `model_k_nearest_neighbors_knn.pkl` |
| Pembagian data | Stratified 80:20 (`random_state=42`) | 4.228 segmen latih dan 1.058 segmen uji |
| Antarmuka produksi | FastAPI + React 19 + TypeScript + Docker | Mendukung mode `PC Lab Display` (`/`) dan `Admin` (`/admin`) |

## Alur Pemrosesan dan Inferensi Sistem

Sinyal audio dari mikrofon atau berkas unggahan melewati lima tahapan berurutan sebelum menghasilkan status kebisingan dan pemicuan alarm pada speaker ruangan.

```text
Audio Masuk (Mikrofon 22.050 Hz / Berkas WAV-MP3)
  │
  ▼
Penyangga 4,0 Detik (88.200 sampel) & Validasi Ambang RMS (0,015 live / 0,003 file)
  │
  ▼
Ekstraksi 16 Fitur PSD (RMS, Spectral Centroid, ZCR, MFCC 1..13)
  │
  ▼
Normalisasi RobustScaler  ──►  Inferensi WKNN (K = 4, w = 1/d)
  │
  ▼
Evaluasi Rolling Window (1s, 4s, 5s, 10s, 15s, 20s, 30s) ──► Alarm /alert.mpeg
```

## Struktur Sub-Bab CRISP-DM

Dokumentasi pada bab ini dibagi ke dalam enam sub-bab sesuai urutan fase standar CRISP-DM (*Cross-Industry Standard Process for Data Mining*):

1. [Business Understanding](business-understanding.md): membahas kondisi operasional di Laboratorium Teknik Informatika, rumusan masalah, tujuan teknis, serta ukuran keberhasilan proyek.
2. [Data Understanding](data-understanding.md): menguraikan struktur arsip rekaman mentah, teori Nyquist-Shannon, definisi matematis 16 fitur PSD, serta statistik eksploratif dari `audio_features_4s.csv`.
3. [Data Preprocessing](data-preprocessing.md): menjelaskan segmentasi *sliding window*, aturan pembuangan jeda hening, pembagian data berstrata, dan transformasi `RobustScaler`.
4. [Modeling](modeling.md): memaparkan perumusan matematis algoritma WKNN, alasan pemilihan $K=4$ dengan bobot invers jarak, serta daftar 12 model pembanding yang diuji.
5. [Evaluation](evaluation.md): memuat hasil benchmark 12 algoritma, laporan klasifikasi, matriks konfusi pada 1.058 segmen uji, kurva ROC-AUC, dan analisis kesalahan prediksi.
6. [Deployment](deployment.md): mendokumentasikan serialisasi artefak `.pkl`, skrip terminal `live_audio_detect.py`, arsitektur server FastAPI + WebSocket, aplikasi React *Dual-Role* (PC Lab dan Admin), logika *rolling window*, serta pengemasan Docker.
