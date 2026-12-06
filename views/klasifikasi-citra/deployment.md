# Deployment

Tahap *Deployment* membungkus bundel model aktif (`model_terbaik_penataan_sepatu.pkl`, 2.403.601 byte) dan modul ekstraksi `feature_extractor.py` ke dalam tiga jalur penerapan: aplikasi web **ShoeSense AI** berbasis Flask + React 19 + Docker, aplikasi kamera desktop **Camo Studio** (`camo_kamera_hp.py`), serta integrasi perangkat kamera IoT **ESP32-S3 CAM** (`esp32/shoe_sense_esp32s3.ino`).

Aplikasi web produksi telah dideploy dan dapat diakses secara publik pada [https://image-classification-3.proyeksainsdata.my.id/](https://image-classification-3.proyeksainsdata.my.id/):

| Rute Publik | Peran / Fungsi |
|---|---|
| [https://image-classification-3.proyeksainsdata.my.id/](https://image-classification-3.proyeksainsdata.my.id/) | Antarmuka SPA React 19 dengan tiga mode: unggah foto, kamera *live*, dan ESP32-CAM |
| [https://image-classification-3.proyeksainsdata.my.id/api/info](https://image-classification-3.proyeksainsdata.my.id/api/info) | Metadata JSON model aktif, skor validasi, ambang batas, dan daftar 43 fitur |
| [https://image-classification-3.proyeksainsdata.my.id/api/health](https://image-classification-3.proyeksainsdata.my.id/api/health) | Status kesehatan server Flask dan konfirmasi pemuatan bundel model |

## 1. Arsitektur Aplikasi Web ShoeSense AI (`app_upload_modern.py` & `frontend/`)

```text
+---------------------------------------------------------------+
|  Browser Klien (React 19 + TypeScript + Vite + Tailwind CSS)  |
|  - UploadZone.tsx  : unggah berkas JPG/PNG/WEBP               |
|  - CameraZone.tsx  : webcam browser + timer alarm 5 detik     |
|  - Esp32Zone.tsx   : penemuan otomatis & pratinjau ESP32-CAM  |
|  - HistoryStrip.tsx: simpan 10 riwayat terakhir (localStorage)|
+-------------------------------+-------------------------------+
                                | HTTP REST (multipart / JSON base64)
                                v
+---------------------------------------------------------------+
|  Backend Flask + Gunicorn (app_upload_modern.py, port 5000)   |
|  - Memuat model_terbaik_penataan_sepatu.pkl sekali di memori  |
|  - Ekstraksi 43 fitur identik via feature_extractor.py        |
|  - Proxy HTTP + UDP Discovery (port 4210) ke ESP32-S3 CAM     |
+-------------------------------+-------------------------------+
                                | HTTP GET /capture & /led (port 80)
                                v
+---------------------------------------------------------------+
|  Perangkat ESP32-S3 CAM (esp32/shoe_sense_esp32s3.ino)        |
|  - Hotspot AP "ShoeSense-CAM" (192.168.4.1) / Wi-Fi STA mDNS  |
|  - Menyediakan JPEG /capture & kontrol LED/buzzer (/led)      |
+---------------------------------------------------------------+
```

### 1.1 Endpoint Backend Flask

Saat dijalankan melalui `app_upload_modern.py`, server memuat `model_terbaik_penataan_sepatu.pkl` ke memori, menormalisasi gambar masukan melalui `load_image_exif_bgr`, mengekstrak 43 fitur, menyekalakannya dengan `StandardScaler`, lalu menghitung probabilitas kelas `rapi` dan `berantakan`:

| Metode & Rute | Fungsi |
|---|---|
| `POST /predict` | Menerima berkas multipart (`file`) atau JSON base64 (`image`), mengembalikan `is_rapi`, `prediksi`, `confidence`, `prob_rapi`, `prob_berantakan`, `threshold`, `features`, thumbnail `image_b64` ($\le 240\text{ px}$), dan `inference_time_ms`. |
| `GET /api/info` | Mengembalikan nama model, akurasi *Clean* dan *SimLive*, ROC-AUC, nilai ambang $\tau = 0{,}48$, jumlah fitur (`43`), dan kategori fitur. |
| `GET /api/health` | Mengembalikan status `ok`, `server_time`, dan `model_loaded` untuk pemantauan kontainer. |
| `GET /audio/notif-tidak-rapi.mp3` | Menyajikan berkas audio notifikasi suara (`ElevenLabs_2026-11-30T16_04_28_Mona - Storyteller_pvc_s50_sim75_v4.mp3`). |
| `POST /api/launch-camo` | Membuka skrip desktop `camo_kamera_hp.py` ketika server dijalankan pada lingkungan desktop lokal dengan GUI. |
| `GET/POST /api/esp32/discover` | Memindai perangkat ESP32-CAM via UDP broadcast port `4210` (`SHOESENSE_DISCOVER`) serta mengecek `http://192.168.4.1` dan `http://shoesense-cam.local`. |
| `GET/POST /api/esp32/status` & `GET /api/esp32/capture` | Mengambil status kamera/Wi-Fi atau melakukan proxy gambar JPEG `/capture` dari ESP32-CAM agar bebas kendala CORS di browser. |
| `GET/POST /api/esp32/led` & `POST /api/esp32/capture-predict` | Mengambil gambar dari ESP32-CAM, menjalankan inferensi model, dan mengirim sinyal `/led?state=on` jika `berantakan` atau `state=off` jika `rapi`. |

### 1.2 Antarmuka React 19 dan Kontrol Audio Tunggal

Antarmuka web di `frontend/src/` dibangun dengan React 19, TypeScript, Vite, dan Tailwind CSS. Modul `services/sound.ts` mengelola pemutar tunggal `HTMLAudioElement` yang mencegah audio notifikasi diputar bertumpuk (`!audio.paused && !audio.ended`). Pada mode unggah foto (`App.tsx`), suara peringatan otomatis berbunyi saat `is_rapi` bernilai `false`, sedangkan pada mode *Live Kamera* (`CameraZone.tsx`), sistem menghitung durasi status `berantakan` secara kontinu dengan ambang default `5.0` detik sebelum memutar notifikasi, serta langsung menghentikan audio (`stopAlertAudio()`) ketika penataan kembali terbaca `rapi`.

## 2. Aplikasi Kamera Desktop Camo Studio (`camo_kamera_hp.py`)

Untuk skenario pemantauan berkecepatan tinggi melalui kamera ponsel via Camo Studio (*Virtual Camera*), repositori menyediakan skrip multi-utas `camo_kamera_hp.py`. Pratinjau video berjalan terpisah dari utas inferensi (~10 prediksi per detik) pada area ROI tengah berbentuk persegi $1:1$.

Agar angka probabilitas pada umpan video tidak berfluktuasi akibat derau sensor, `camo_kamera_hp.py` menerapkan penghalusan temporal *Exponential Moving Average* (EMA) dengan faktor peluruhan $\alpha = 0{,}35$ yang diinisialisasi langsung dari prediksi bingkai pertama:

$$\hat{p}_t = \alpha \, p_t + (1 - \alpha) \, \hat{p}_{t-1}, \qquad \alpha = 0{,}35, \quad \hat{p}_1 = p_1$$

Status `rapi` ditetapkan bila $\hat{p}_t \ge \tau$ ($\tau = 0{,}48$). Apabila kondisi `berantakan` bertahan melewati durasi pemicu yang diatur (default 5 detik, dapat diubah dengan tombol `+` / `-`), pemutar suara `sounddevice` + `soundfile` memutar audio notifikasi MP3, dan tombol `SPACE` membekukan bingkai serta menyimpan foto ke folder `tangkapan_kamera/`.

## 3. Integrasi Perangkat Keras ESP32-S3 CAM (`esp32/`)

Firmware universal `esp32/shoe_sense_esp32s3.ino` memungkinkan kamera Wi-Fi ESP32-S3 bekerja tanpa perlu kompilasi ulang kode untuk setiap jaringan kelas:

1. Perangkat menyiarkan *Access Point* bawaan `ShoeSense-CAM` (IP tetap `192.168.4.1`) sekaligus mendukung koneksi ke Wi-Fi ruangan (STA) yang disimpan di memori non-volatil (NVS) serta hostname mDNS `http://shoesense-cam.local`.
2. Layanan UDP pada port `4210` membalas pesan siaran `SHOESENSE_DISCOVER` dari backend Flask dengan metadata IP, SSID, RSSI, dan status kamera.
3. Backend menarik foto JPEG melalui `GET /capture` di ESP32 dan menyalakan atau mematikan indikator LED/buzzer melalui `GET /led?state=on|off` sesuai hasil klasifikasi model.

## 4. Pengemasan Docker dan Cara Menjalankan

`Dockerfile` menggunakan build dua tahap (*multi-stage*):
1. **Stage 1 (`node:22-alpine`)**: menjalankan `npm ci` dan `npm run build` di `frontend/` untuk menghasilkan berkas statis `frontend/dist`.
2. **Stage 2 (`python:3.13-slim`)**: memasang `libglib2.0-0` dan `libgomp1`, menginstal dependensi produksi pada `requirements.docker.txt` (termasuk `scikit-learn==1.8.0` yang serasi dengan berkas `.pkl`, `opencv-python-headless`, `scikit-image`, `flask`, dan `gunicorn`), menyalin `app_upload_modern.py`, `feature_extractor.py`, `model_terbaik_penataan_sepatu.pkl`, berkas audio notifikasi, serta `frontend/dist`, lalu menjalankan Gunicorn (`--workers 2 --threads 4 --timeout 120`) pada port `5000` dengan `appuser` non-root dan `HEALTHCHECK` ke `/api/health`.

Pada `docker-compose.yml`, port host `8083` dipetakan ke port kontainer `5000`. Untuk menjalankan sistem secara lokal menggunakan Docker:

```bash
docker compose up --build
```

Untuk deployment produksi publik yang sudah berjalan, seluruh fitur klasifikasi foto, kamera web langsung, dan integrasi API tersedia pada [https://image-classification-3.proyeksainsdata.my.id/](https://image-classification-3.proyeksainsdata.my.id/).
