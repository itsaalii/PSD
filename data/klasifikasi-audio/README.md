# Deteksi Real-Time Audio Berisik Menggunakan KNN Teroptimasi (Segmentasi 4 Detik & Hop 1.0 Detik / Overlap 75%)

Sistem klasifikasi audio digital dan pemantauan kebisingan lingkungan cerdas berbasis model **Tuned K-Nearest Neighbors (KNN)** dengan **Segmentasi Jendela Geser 4 Detik (Hop 1.0 Detik / Overlap 75%)** serta **Pembersihan Jeda Hening (*Silence Trimming*)**. Proyek ini membagi sinyal rekaman audio ke dalam bingkai waktu 4.0 detik per segmen dengan pergeseran 1.0 detik, menghasilkan total **5.286 baris segmen fitur audio nyata** ([audio_features_4s.csv](audio_features_4s.csv)) dengan **Akurasi Uji mencapai 97.64%** dan **5-Fold Cross Validation 97.58%** (Precision Berisik **98.60%**).

---

## 📌 Ringkasan Konfigurasi Proyek

| Parameter | Spesifikasi | Keterangan Khusus |
|---|---|---|
| **Algoritma Model** | K-Nearest Neighbors (Tuned KNN) | Bobot Jarak (*Distance-Weighted*) |
| **Jumlah Tetangga ($K$)** | 4 Neighbors | Menghilangkan potensi *tie* pada klasifikasi biner |
| **Metrik Jarak** | Minkowski ($p=2$ / Euclidean) | Jarak geometris antarvektor fitur spektral ternormalisasi |
| **Bobot Tetangga** | Inverse Distance ($w = 1/d$) | Sampel terdekat memiliki pengaruh lebih dominan |
| **Metode Normalisasi** | `RobustScaler` | Berbasis Median & Interquartile Range (IQR = $Q_3 - Q_1$) |
| **Panjang Jendela (*Window*)** | 4.0 Detik ($88.200$ sampel @ $22.050	ext{ Hz}$) | Resolusi waktu optimal untuk menangkap kestabilan spektral |
| **Pergeseran Jendela (*Hop*)** | 1.0 Detik ($22.050$ sampel / Overlap $75\%$) | Menangkap transisi gelombang tanpa terputus |
| **Pembersihan Hening** | $	ext{RMS} \ge 0.015$ (Kelas Berisik) | Membuang jeda intro/outro kosong saat merekam |
| **Total Segmen Fitur** | **5.286 baris segmen** ([audio_features_4s.csv](audio_features_4s.csv)) | 2.732 Non-Berisik vs 2.554 Berisik (Seimbang) |
| **Akurasi Data Uji (Test)** | **97.64%** pada data uji ($N = 1.058$) | Hanya 7 false alarm dari 547 audio tenang |
| **5-Fold Cross Validation** | **97.58% (+/- 0.58%)** | Fold tertinggi mencapai **98.20%** |
| **Precision Kelas Berisik** | **98.60%** | Sangat andal, meminimalkan alarm palsu |
| **Recall Kelas Non-Berisik**| **98.72%** | Hampir seluruh kondisi tenang terdeteksi dengan tepat |

---

## 📊 Hasil Evaluasi Model (`train.ipynb`)

Hasil pengujian mendalam pada data uji independen ($20\%$ Test Set, $N = 1.058$ segmen):

```text
===========================================================================
HASIL EVALUASI MENDALAM: TUNED KNN (K=4, DISTANCE) (HOP 1.0s / OVERLAP 75%)
===========================================================================

--- CLASSIFICATION REPORT (N = 1.058 SAMPEL UJI) ---
                 precision    recall  f1-score   support

non-berisik (0)     0.9677    0.9872    0.9774       547
    berisik (1)     0.9860    0.9648    0.9753       511

       accuracy                         0.9764      1058
      macro avg     0.9769    0.9760    0.9763      1058
   weighted avg     0.9766    0.9764    0.9764      1058
```

### Matriks Kebingungan (*Confusion Matrix*):
$$\begin{pmatrix} 540 & 7 \\ 18 & 493 \end{pmatrix}$$

- **True Non-Berisik (540 / 547):** $98.72\%$ kondisi tenang terdeteksi tepat (hanya 7 false alarm).
- **True Berisik (493 / 511):** $96.48\%$ suara bising berhasil ditangkap dengan presisi tinggi $98.60\%$.

---

## 🔬 16 Fitur Akustik Pengolahan Sinyal Digital (PSD)

Sistem mengekstraksi 16 parameter akustik dari domain waktu, domain frekuensi, dan domain persepsi psikoakustik setiap jendela 4 detik ($88.200$ sampel):

1. **RMS Energy (Root Mean Square)**:
   $$\text{RMS} = \sqrt{\frac{1}{N} \sum_{n=1}^{N} |x[n]|^2}$$
   Mengukur magnitudo dan energi fisik sinyal audio. Suara bising memiliki rata-rata RMS jauh lebih tinggi dibanding suara tenang.
2. **Zero Crossing Rate (ZCR)**:
   $$\text{ZCR} = \frac{1}{2N} \sum_{n=1}^{N-1} |\text{sgn}(x[n]) - \text{sgn}(x[n-1])|$$
   Frekuensi perubahan tanda amplitudo sinyal melewati sumbu nol per detik. Menjadi indikator kuat derau frekuensi tinggi acak (*friction/hiss noise*).
3. **Spectral Centroid (Hz)**:
   $$f_c = \frac{\sum_{k=0}^{K-1} f[k] \cdot |X[k]|}{\sum_{k=0}^{K-1} |X[k]|}$$
   Titik tengah massa spektrum frekuensi audio, menunjukkan derajat kecerahan (*brightness*) dan ketajaman suara.
4. **MFCC 1–13 (Mel-Frequency Cepstral Coefficients)**:
   Tiga belas koefisien spektral pada skala Mel yang merepresentasikan persepsi pendengaran manusia:
   - **MFCC 1:** Menggambarkan kontur energi keseluruhan.
   - **MFCC 2–13:** Merepresentasikan bentuk selubung spektral (*timbre*), membedakan suara manusia, musik, deru motor, knalpot, atau kipas angin.

---

## 💡 Mengapa Menggunakan Overlap 75% & RobustScaler?

1. **Sliding Window (Window 4s, Hop 1s / Overlap 75%):**
   - Menghindari terpotongnya suara bising di perbatasan detik.
   - Menghasilkan **5.286 sampel audio nyata** (tanpa data sintetis buatan).
   - Menghubungkan secara mulus transisi dinamis sinyal audio seperti pada pemantauan mikrofon *real-time*.
2. **Pembersihan Jeda Hening (*Silence Trimming*):**
   - Menghilangkan segmen hening intro/outro pada rekaman suara gaduh ($RMS < 0.015$) sehingga model tidak terbiasa menganggap suara hening sebagai bising.
3. **Penskalaan `RobustScaler`:**
   - Memakai Median dan IQR ($Q_3 - Q_1$), sehingga kebal terhadap letupan suara sesaat (*burst noise*) yang kerap merusak rata-rata pada `StandardScaler`.

---

## 🖥️ Fitur Dashboard Streamlit (`app.py`)

Aplikasi web dirancang dengan estetika antarmuka modern (font *IBM Plex Sans*, palet warna *Teal, Ink, Slate, Rose*, dan 100% SVG Heroicons):

1. **Tab 1: Monitoring Real-Time**
   - **Panel Kontrol**: Pemilihan mikrofon aktif dari daftar input sistem, selektor durasi jendela (default **4.0 Detik**), serta sakelar alarm suara bip.
   - **Tombol Operasi**: *Mulai Monitoring Real-Time* (looping kontinu otomatis) dan *Uji 1 Siklus (4 Detik)* untuk pengujian seketika.
   - **Notifikasi Cerdas**: Kartu status visual adaptif (Merah Rose untuk Berisik dengan akumulasi durasi bising, Hijau Teal untuk Kondusif, dan Netral untuk Standby).
   - **Kartu Metrik KPI**: Status prediksi, tingkat keyakinan (*Confidence Score*), RMS Energy, dan Spectral Centroid / ZCR.
   - **Grafik Interaktif Plotly**: 
     - *Waveform*: Gelombang amplitudo sinyal 4 detik real-time dengan garis referensi batas $\pm\text{RMS}$.
     - *MFCC Bar Chart*: Profil 13 koefisien spektral bergradasi warna status.
   - **Tabel Log Riwayat Real-Time**: Riwayat lengkap setiap siklus deteksi beserta tombol unduh format CSV.

2. **Tab 2: Data & Ekstraksi Fitur**
   - Eksplorasi dataset `audio_features_4s.csv` (**5.286 baris segmen fitur**).
   - Filter label (*Semua, Berisik, Non-Berisik*) dan pencarian nama file rekaman.
   - Ringkasan metrik rata-rata dan rentang nilai akustik (RMS, Centroid, ZCR).
   - Tabel pratinjau data interaktif dan tombol unduh dataset CSV.

3. **Tab 3: Informasi Model**
   - Spesifikasi dinamis arsitektur model KNN ($K=4$, Bobot Jarak, RobustScaler, Akurasi 97.64%).
   - Penjelasan teknis 16 fitur akustik PSD.
   - Diagram 4 tahapan pipeline pemrosesan sinyal real-time 4 detik (88.200 sampel).

---

## 📁 Struktur Direktori

```text
audio-classification-4-segment/
├── .streamlit/
│   └── config.toml                  # Konfigurasi tema dan server Streamlit
├── app.py                           # Kode utama aplikasi web Streamlit
├── audio_utils.py                   # Utilitas ekstraksi fitur, perekaman audio 4s, & prediksi
├── components.py                    # Komponen UI, Heroicons SVG inline, & templates
├── charts.py                        # Pembuat visualisasi grafik interaktif Plotly
├── style.css                        # Design system & CSS stylesheet mandiri
├── live_audio_detect.py             # Skrip CLI pemantauan audio 4 detik mandiri dari terminal
├── train.ipynb                      # Notebook ekstraksi fitur 4s, pelatihan, & evaluasi KNN
├── audio_features_4s.csv            # Dataset 16 fitur akustik (5.286 baris segmen)
├── model_k_nearest_neighbors_knn.pkl# Model KNN Tuned (K=4, distance weights, Akurasi 97.64%)
├── scaler_audio.pkl                 # Objek RobustScaler terlatih
├── berisik.zip                      # Arsip 100 rekaman audio mentah kelas berisik
├── non-berisik.zip                  # Arsip 100 rekaman audio mentah kelas non-berisik
└── README.md                        # Dokumentasi teknis proyek lengkap
```

---

## 🚀 Panduan Menjalankan

### 1. Prasyarat Lingkungan
Pastikan Anda menggunakan **Python 3.9+** dan telah menginstal dependensi:

```bash
pip install streamlit librosa sounddevice numpy pandas scikit-learn joblib plotly
```

### 2. Menjalankan Aplikasi Web Streamlit
Masuk ke direktori proyek dan jalankan:

```bash
streamlit run app.py
```

Buka peramban di alamat **http://localhost:8501**.

### 3. Menjalankan Mode Terminal (CLI)
Untuk menjalankan deteksi audio langsung dari terminal/command prompt:

```bash
python live_audio_detect.py
```
*(Tekan `Ctrl+C` untuk menghentikan pemantauan).*
