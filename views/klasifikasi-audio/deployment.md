# Deployment

Tahap *Deployment* memindahkan model WKNN terlatih (`model_k_nearest_neighbors_knn.pkl`, 575.812 byte) dan scaler (`scaler_audio.pkl`, 1.175 byte) ke lingkungan operasional. Di dalam repositori `audio-classification`, terdapat dua jalur implementasi aktif: skrip pemantauan terminal `live_audio_detect.py` untuk pengujian lokal dan aplikasi web *full-stack* **AcoustiKNN Studio** berbasis FastAPI, React 19, WebSocket, serta Docker.

Aplikasi web produksi proyek ini telah dideploy dan dapat diakses secara publik pada [https://kelompok-3.proyeksainsdata.my.id/](https://kelompok-3.proyeksainsdata.my.id/):

| Rute Publik | Peran / Fungsi |
|---|---|
| [https://kelompok-3.proyeksainsdata.my.id/](https://kelompok-3.proyeksainsdata.my.id/) | Antarmuka *PC Lab Display* (mode kiosk dan sensor mikrofon) |
| [https://kelompok-3.proyeksainsdata.my.id/admin](https://kelompok-3.proyeksainsdata.my.id/admin) | Panel *Admin Remote Control Center* (dilindungi PIN) |
| [https://kelompok-3.proyeksainsdata.my.id/docs](https://kelompok-3.proyeksainsdata.my.id/docs) | Dokumentasi OpenAPI / Swagger dari backend FastAPI |

## 1. Jalur Terminal Mandiri (`live_audio_detect.py`)

Skrip `live_audio_detect.py` berjalan langsung di terminal tanpa antarmuka web menggunakan pustaka `sounddevice`, `librosa`, dan `joblib`. Pada setiap siklus, skrip merekam audio mono 4,0 detik dari mikrofon pada $f_s = 22.050\text{ Hz}$ (`sd.rec(..., dtype='float32')`), mengekstrak 16 fitur yang identik dengan `train.ipynb`, mentransformasikan vektor fitur dengan `scaler_audio.pkl`, lalu menjalankan prediksi WKNN.

Jika hasil prediksi adalah `1` (`berisik`), skrip mencetak status dan tingkat keyakinan ke terminal lalu memanggil `winsound.Beep(1500, 500)` pada sistem operasi Windows (frekuensi $1.500\text{ Hz}$ selama $500\text{ ms}$) atau karakter bel `\a` pada sistem non-Windows.

## 2. Arsitektur Aplikasi Web AcoustiKNN Studio (Dual-Role)

Untuk penggunaan di Laboratorium Teknik Informatika, repositori menyediakan arsitektur web **Dual-Role** yang memisahkan perangkat penangkap suara di ruangan dari perangkat pengendali jarak jauh:

```text
+-----------------------------------+       WS /api/ws/room?role=lab
|  PC Lab Display / Kiosk (/lab)    |<====================================+
|  - Aktivasi mikrofon satu klik    |                                     |
|  - Circular buffer 4,0s @ 22050Hz |       HTTP POST /api/predict-live   |
|  - Alarm /alert.mpeg via speaker  |==================================+  |
+-----------------------------------+                                  |  |
                                                                       v  v
                                                           +--------------------+
                                                           |  Backend FastAPI   |
                                                           |  - WKNNPredictor   |
                                                           |  - RoomStateManager|
                                                           +--------------------+
                                                                       ^  ^
+-----------------------------------+       WS /api/ws/room?role=admin |  |
|  Admin Remote Control (/admin)    |<=================================+  |
|  - Proteksi PIN (default: 1234)   |       POST /api/remote/command      |
|  - Start/Stop & atur Rolling Win  |=====================================+
|  - Analisis berkas & riwayat CSV  |
+-----------------------------------+
```

### 2.1 Peran Antarmuka (`App.tsx` dan `AdminGateModal.tsx`)

1. **PC Lab Display / Kiosk (`/` atau `/lab`)**: bertindak sebagai sensor mikrofon ruangan dan layar tampilan *read-only*. Operator lab cukup menekan satu tombol aktivasi agar browser mengizinkan akses mikrofon dan mengaktifkan `AudioContext`. Tombol pengaturan utama dikunci agar mahasiswa di lab tidak menghentikan pemantauan atau mematikan alarm.
2. **Admin Remote Control Center (`/admin` atau `?role=admin`)**: dilindungi gerbang PIN (`AdminGateModal.tsx`, PIN default `1234` yang disimpan pada `sessionStorage`). Dari perangkat terpisah, asisten atau kepala lab dapat menyalakan atau mematikan pemantauan, mengganti durasi toleransi *rolling window*, membisukan alarm, memicu tes alarm, mengunggah berkas audio untuk dianalisis per segmen 4 detik (`FileAnalyzer.tsx`), mengaudit riwayat hingga 50 sesi terakhir di `localStorage` (`HistoryLog.tsx`), serta melihat ringkasan spesifikasi WKNN (`ModelIntelligence.tsx`).

### 2.2 Backend FastAPI (`backend/app/`)

Saat server menyala melalui *lifespan context* pada `backend/app/main.py`, sistem memuat `WKNNPredictor` (`backend/app/services/predictor.py`) dan menjalankan `warmup()` dengan sinyal derau sintetis agar pustaka `librosa`, `numba`, dan scikit-learn langsung siap sebelum permintaan pertama datang. Pada saat bersamaan, `RoomStateManager` (`backend/app/services/room_manager.py`) diinisialisasi sebagai singleton pada `app.state.room` untuk menyinkronkan status `is_monitoring`, `tolerance_seconds`, `alarm_enabled`, `lab_client_connected`, `lab_mic_ready`, dan `latest_telemetry`.

Endpoint utama yang disediakan backend meliputi:

| Metode & Rute | Fungsi |
|---|---|
| `POST /api/predict-live` | Menerima berkas WAV 16-bit PCM mono dari mikrofon (jendela 4 detik) beserta `baseline_rms` opsional, mengembalikan label, probabilitas, dan 16 fitur PSD. |
| `POST /api/predict` | Menganalisis berkas audio utuh (MP3/WAV berdurasi $0{,}5\text{ s}$ sampai $300\text{ s}$) atau berkas contoh dari `samples/`, memecahnya per 4 detik dan mengembalikan ringkasan serta data *waveform* (maks 1.000 titik). |
| `GET /api/model-info` | Mengembalikan spesifikasi WKNN, daftar 16 fitur beserta rumus LaTeX, metrik evaluasi, dan daftar berkas sampel. |
| `GET /api/health` | Mengembalikan status kesehatan server, kesiapan `model_loaded` dan `scaler_loaded`, versi `scikit-learn`, serta `uptime_s`. |
| `WS /api/ws/room?role={lab\|admin}` | Kanal WebSocket dua arah untuk pesan `STATE_SYNC`, `MIC_STATUS`, `TELEMETRY_UPDATE`, `ADMIN_COMMAND`, dan `PING`/`PONG`. |
| `GET /api/remote/state` & `POST /api/remote/command` | Mengambil snapshot status ruangan atau mengirim perintah `START_MONITORING`, `STOP_MONITORING`, `UPDATE_CONFIG`, `RESET_BUFFER`, `TRIGGER_TEST_ALARM`, dan `SET_MIC_STATUS`. |

## 3. Pengolahan Sinyal di Sisi Klien dan Mekanisme Pemicu Alarm

### 3.1 Encoding WAV 16-Bit PCM (`wavEncoder.ts`)

Di browser PC Lab, sampel audio *floating-point* dalam rentang $[-1{,}0, \; 1{,}0]$ sepanjang 4 detik ($88.200$ sampel pada $22.050\text{ Hz}$) diubah menjadi berkas WAV 16-bit PCM mono dengan header RIFF 44 byte sebelum dikirim ke `/api/predict-live`. Nilai sampel $s_i \in [-1, 1]$ dikuantisasi menjadi bilangan bulat bertanda 16-bit:

$$q_i = \begin{cases} \operatorname{clamp}(s_i, -1, 1) \times 32768, & \text{jika } s_i < 0 \\ \operatorname{clamp}(s_i, -1, 1) \times 32767, & \text{jika } s_i \ge 0 \end{cases}$$

### 3.2 Ambang Pengaman Energi Ekstrem (`predictor.py`)

Selain pemeriksaan hening adaptif $\tau_{\text{live}}$, backend menerapkan pengaman saturasi keras pada `EXTREME_NOISE_RMS = 0.220`. Apabila energi segmen memenuhi $\text{RMS} \ge 0{,}220$ namun WKNN memprediksi `0` (`non-berisik`), kelas prediksi diubah ke `1` (`berisik`) dengan probabilitas bising diperbarui menjadi:

$$P_{\text{berisik}} = \max\!\left(P_{\text{WKNN}},\; \min\!\left(0{,}95,\; 0{,}70 + 2{,}0 \cdot (\text{RMS} - 0{,}220)\right)\right)$$

### 3.3 Logika Toleransi Bergerak (*Rolling Window*) dan Pemutaran Alarm

Agar satu suara letupan sesaat (misalnya kursi terbentur satu detik) tidak langsung membunyikan sirene di laboratorium, `LiveMonitor.tsx` menyimpan riwayat prediksi biner per detik $H = (h_1, h_2, \dots, h_n)$ pada jendela geser berkapasitas maksimum $W \in \{1, 4, 5, 10, 15, 20, 30\}$ detik. Jumlah detik bising minimum $m(W)$ yang memicu alarm ditetapkan sebagai:

$$m(W) = \begin{cases} 1, & W = 1\text{ (Real-Time langsung)} \\ 3, & W = 4\text{ (konsistensi } 75\%) \\ \lceil 0{,}8 \, W \rceil, & W \in \{5, 10, 15, 20, 30\}\text{ (konsistensi } 80\%) \end{cases}$$

Alarm berbunyi apabila jumlah prediksi berisik di dalam penyangga memenuhi:

$$\sum_{t=1}^{|H|} h_t \ge m(W), \qquad h_t \in \{0, 1\}, \; |H| \le W$$

Saat syarat tersebut terpenuhi dan masa jeda (*cooldown*) telah berakhir, `audioAlert.ts` memutar berkas `/alert.mpeg` (durasi default $3{,}06\text{ detik}$) melalui `AudioBufferSourceNode` pada Web Audio API (dengan fallback `HTMLAudioElement`), lalu mengosongkan kembali penyangga geser untuk siklus pengamatan berikutnya.

## 4. Pengemasan Kontainer (Docker) dan Cara Menjalankan

Repositori menyertakan `Dockerfile` *multi-stage* dan `docker-compose.yml` untuk membangun frontend sekaligus menjalankan backend dalam satu kontainer:

1. **Stage 1 (`node:22-slim`)**: menginstal dependensi di `frontend/` dengan `npm ci` dan membangun bundel statis `frontend/dist` lewat `npm run build`.
2. **Stage 2 (`python:3.12-slim`)**: memasang pustaka sistem `libsndfile1`, `ffmpeg`, dan `curl`, menginstal `backend/requirements.txt`, menyalin `model_k_nearest_neighbors_knn.pkl`, `scaler_audio.pkl`, `audio_features_4s.csv`, `samples/`, `backend/`, serta `frontend/dist` dari Stage 1, lalu menjalankan `uvicorn backend.app.main:app --host 0.0.0.0 --port 8080`.
3. **Orkestrasi (`docker-compose.yml`)**: memetakan port host `8020` ke port kontainer `8080` dan menjalankan `healthcheck` berkala setiap 30 detik ke `http://localhost:8080/api/health`.

Perintah untuk membangun dan menjalankan seluruh layanan melalui Docker Compose:

```bash
docker compose up --build
```

Setelah berjalan di lingkungan lokal melalui Docker Compose, antarmuka *PC Lab Display* tersedia pada `http://localhost:8020/`, panel *Admin Remote Control* pada `http://localhost:8020/admin`, dan dokumentasi interaktif OpenAPI FastAPI pada `http://localhost:8020/docs` (selaras dengan deployment publik pada [https://kelompok-3.proyeksainsdata.my.id/](https://kelompok-3.proyeksainsdata.my.id/)). Untuk menjalankan tanpa Docker secara terpisah selama pengembangan, backend dapat dijalankan dengan `uvicorn backend.app.main:app --host 0.0.0.0 --port 8080 --reload` dan frontend dengan `npm run dev` di dalam direktori `frontend/`.
