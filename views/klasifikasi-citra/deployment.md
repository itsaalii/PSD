# Deployment

Tahap *Deployment* pada repositori [itsaalii/image-classification-realtime](https://github.com/itsaalii/image-classification-realtime) menyatukan tiga bundel model *offline*—**Deep Learning (`model_dl_terbaik_penataan_sepatu.pt`, `87,13 MB`)**, **Classical ML (`model_terbaik_penataan_sepatu.pkl`, `2,40 MB`)**, dan **YOLO Human Gate (`yolo11n.pt`, `5,61 MB`)**—ke dalam tiga jalur penerapan: aplikasi web **ShoeSense AI** (Flask + Gunicorn + React 19 + Docker), aplikasi kamera desktop **Camo Studio** (`camo_kamera_hp.py`), serta integrasi perangkat IoT **ESP32-CAM / ESP32-S3 CAM** (`esp32/shoe_sense_esp32s3.ino`).

## 1. Arsitektur Aplikasi Web ShoeSense AI (`app_upload_modern.py` & `frontend/`)

```text
+-------------------------------------------------------------------+
|  Browser Klien (React 19 + TypeScript + Vite + Tailwind CSS)      |
|  - Header.tsx         : Mode switcher & Engine switcher (DL / ML) |
|  - UploadZone.tsx     : Unggah berkas JPG/PNG/WEBP                |
|  - CameraZone.tsx     : Webcam + Auto-Scan YOLO + Timer Alarm 5s  |
|  - Esp32Zone.tsx      : Auto-Discover + Stream + Auto-Scan YOLO   |
|  - HumanBoxOverlay.tsx: Bounding box SVG deteksi manusia YOLO     |
|  - HistoryStrip.tsx   : Simpan 10 riwayat terakhir (localStorage) |
+---------------------------------+---------------------------------+
                                  | HTTP REST (multipart / JSON base64)
                                  v
+-------------------------------------------------------------------+
|  Backend Flask + Gunicorn (app_upload_modern.py, port 5000)       |
|  - Dual-Engine: ViT-Small (.pt) & Soft Voting 43 Fitur (.pkl)     |
|  - YOLO Gate: YoloHumanDetector (yolo11n.pt) + HumanExitGate      |
|  - Proxy HTTP + UDP Auto-Discovery (port 4210) ke ESP32-CAM       |
+---------------------------------+---------------------------------+
                                  | HTTP GET /status, /capture, /led
                                  v
+-------------------------------------------------------------------+
|  Perangkat ESP32-CAM / ESP32-S3 CAM (esp32/shoe_sense_esp32s3.ino)|
|  - Hotspot AP "ShoeSense-CAM" (192.168.4.1) / Wi-Fi STA + mDNS    |
|  - Menyediakan JPEG /capture, /status, & kontrol LED/buzzer /led  |
+-------------------------------------------------------------------+
```

### 1.1 Endpoint REST API (`app_upload_modern.py`)

Saat inisialisasi, `app_upload_modern.py` memuat bundel ML (`model_terbaik_penataan_sepatu.pkl`), bundel DL (`model_dl_terbaik_penataan_sepatu.pt` ke CPU), dan detektor `YoloHumanDetector` (`yolo11n.pt`, dengan *warm-up* matriks nol) sekali ke memori:

| Metode & Rute | Fungsi |
|---|---|
| `GET /api/health` | Mengembalikan `status: 'ok'`, `server_time`, `model_loaded`, `ml_loaded`, `dl_loaded`, dan `yolo_loaded` untuk *healthcheck*. |
| `GET /api/info` | Mengembalikan metadata ringkas serta blok `models.ml`, `models.dl`, `default_method` (`'dl'` jika bundel `.pt` termuat), dan `yolo_human_gate` (`model_name`, `conf_threshold`, `imgsz`). |
| `POST /predict` | Menerima berkas multipart (`file`) atau JSON base64 (`image`) dengan parameter `method=dl\|ml` (default `ml` bila tidak dikirim di query/form/JSON; UI React mengirim pilihan aktif dengan default `dl`). Jika `yolo_detector` mendeteksi manusia, mengembalikan **`HTTP 409`** (`human_detected: true`, `person_count`, `boxes`). Jika aman, mengembalikan `method`, `is_rapi`, `prediksi`, `confidence`, `prob_rapi`, `prob_berantakan`, `threshold`, `dl_metrics` (untuk DL) atau `features` (untuk ML), thumbnail `image_b64` ($\le 240\text{ px}$), dan `inference_time_ms`. |
| `POST /api/human-gate/evaluate` | Mengevaluasi *state machine* `HumanExitGate` per `session_id` (mendukung parameter `method`, `auto_classify`, `reset`, `enter_frames=2`, `exit_settle_sec=1.0`, `trigger_on_initial=True`). Mengembalikan objek `gate` (`state`, `triggered`, `person_detected`, `boxes`, `exit_remaining_sec`, `detection_ms`) dan hanya mengeksekusi klasifikasi satu kali (`predicted: true`) ketika area kosong di awal atau setelah manusia selesai keluar selama $\ge 1{,}0\text{ detik}$. |
| `POST /api/human-gate/reset` | Mereset status `HumanExitGate` untuk `session_id` tertentu. |
| `GET/POST /api/esp32/discover` | Memindai ESP32-CAM secara paralel via UDP broadcast port `4210` (`SHOESENSE_DISCOVER`) serta mengecek `http://192.168.4.1` dan `http://shoesense-cam.local`. |
| `GET/POST /api/esp32/status` & `GET /api/esp32/capture` | Membaca status JSON `/status` dan melakukan *proxy* snapshot JPEG `/capture` dari ESP32-CAM agar bebas kendala CORS di browser. |
| `GET/POST /api/esp32/led` & `POST /api/esp32/capture-predict` | Menarik frame `/capture`, memeriksa keberadaan manusia via YOLO (`HTTP 409` jika ada orang), menjalankan klasifikasi (`ml` / `dl`), lalu mengirim sinyal `/led?state=on` jika `berantakan` atau `state=off` jika `rapi` (`auto_led`). |
| `GET /audio/notif-tidak-rapi.mp3` | Menyajikan berkas audio notifikasi (`ElevenLabs_2026-11-30T16_04_28_Mona - Storyteller_pvc_s50_sim75_v4.mp3`). |
| `POST /api/launch-camo` | Membuka skrip desktop `camo_kamera_hp.py` ketika server dijalankan pada desktop lokal dengan GUI. |

### 1.2 Antarmuka React 19, Switcher Engine, dan Kontrol Alarm

Antarmuka SPA di `frontend/src/` dibangun dengan React 19, TypeScript, Vite, dan Tailwind CSS:
- **Pemilih Metode (`Header.tsx` & `App.tsx`)**: Menyimpan preferensi mesin (`'dl'` sebagai default atau `'ml'`) dan riwayat `10` prediksi terakhir di `localStorage` (`shoesense_model_method_v1` dan `shoesense_history_v1`).
- **Auto-Scan YOLO Exit-Trigger (`CameraZone.tsx` & `Esp32Zone.tsx`)**: Mengirim *frame* secara periodik ke `/api/human-gate/evaluate`, merender *bounding box* SVG kuning berlabel `MANUSIA XX%` lewat `HumanBoxOverlay.tsx`, serta menahan pemicu alarm saat manusia berada di *frame* (`person_present`, `waiting_exit`, atau `analyzing`).
- **Kontrol Audio Tunggal (`services/sound.ts`)**: Menggunakan satu instans `HTMLAudioElement` agar suara peringatan tidak bertumpuk. Pada mode *Live Kamera*, penghitung durasi `berantakan` menunggu ambang default `5,0` detik sebelum memutar alarm, dan langsung menghentikan suara (`stopAlertAudio()`) ketika status kembali `rapi` atau manusia terdeteksi.

## 2. Aplikasi Kamera Desktop Camo Studio (`camo_kamera_hp.py`)

Skrip multi-utas `camo_kamera_hp.py` menghubungkan kamera ponsel via Camo Studio (*Virtual Camera*, $1280 \times 720$) dengan pratinjau OpenCV terpisah dari utas inferensi (*Classical ML* 43 fitur pada ROI tengah $1:1$):

1. **Mode Default dengan YOLO Human Exit-Trigger**: Menggunakan `YoloHumanDetector` dan `HumanExitGate` (`enter_frames=2`, `exit_settle_sec=1.0`), menggambar *bounding box* manusia beserta status gerbang di HUD (`INIT YOLO`, `AREA KOSONG`, `MANUSIA (N) - TUNDA`, `TUNGGU KELUAR`, `ANALISIS AI`), serta menunda perhitungan alarm audio hingga area kembali kosong.
2. **Mode Kontinu (`--no-human-gate`)**: Menjalankan inferensi kontinu dengan penghalusan temporal *Exponential Moving Average* (EMA) $\alpha = 0{,}35$:

$$\hat{p}_t = \alpha \, p_t + (1 - \alpha) \, \hat{p}_{t-1}, \qquad \alpha = 0{,}35, \quad \hat{p}_1 = p_1$$

Status `rapi` ditetapkan apabila $\hat{p}_t \ge 0{,}48$. Apabila status `berantakan` bertahan melewati ambang durasi (default `5,0` detik, dapat diubah lewat tombol `+` / `-` atau `--durasi-alarm`), pemutar `sounddevice` + `soundfile` memutar audio MP3 (dengan jeda ulang `repeat_cooldown = 2,5` detik). Tombol `SPACE` membekukan *frame* dan menyimpan foto ke `tangkapan_kamera/`, `C` mengaktifkan *Clear View*, `M`/`T` untuk *mute*/tes audio, dan `TAB` mengganti indeks kamera.

## 3. Integrasi Perangkat Keras ESP32-CAM / ESP32-S3 CAM (`esp32/`)

Firmware universal pada `esp32/shoe_sense_esp32s3.ino` bekerja dalam arsitektur *Pull Mode* dengan dukungan tiga papan kamera di `esp32/config.h` (`CAMERA_MODEL_AI_THINKER`, `CAMERA_MODEL_ESP32S3_EYE`, `CAMERA_MODEL_XIAO_ESP32S3`):

1. Menyiarkan *Access Point* bawaan `ShoeSense-CAM` (kata sandi `shoesense`, IP tetap `192.168.4.1`) dan mendukung koneksi Wi-Fi ruangan (STA) yang disimpan permanen di memori NVS melalui halaman konfigurasi `http://192.168.4.1/`, plus mDNS `http://shoesense-cam.local`.
2. Mendengarkan UDP port `4210` untuk membalas paket `SHOESENSE_DISCOVER` dari backend Flask dengan metadata JSON (`device_id`, `board`, `ip`, `rssi`, `camera_ready`, `alert_led`).
3. Menyediakan endpoint `GET /capture` (JPEG), `GET /status`, dan `GET /led?state=on|off` (mengendalikan LED indikator GPIO `33` *active LOW* pada AI-Thinker atau pin konfigurasi lain serta *buzzer* opsional).

## 4. Pengemasan Docker dan Cara Menjalankan

### 4.1 Menjalankan Secara Lokal

```bash
# 1. Instal dependensi Python & (opsional) kompilasi ulang frontend
pip install -r requirements.txt
cd frontend && npm install && npm run build && cd ..

# 2. Jalankan server web Flask (Upload, Live Kamera, & ESP32-CAM)
py -3.13 app_upload_modern.py

# 3. Atau jalankan aplikasi desktop Camo Studio
py -3.13 camo_kamera_hp.py
```

Variabel lingkungan opsional yang didukung oleh server web dan `human_presence_gate.py`: `HOST` (default `127.0.0.1`), `PORT` (default `5000`), `OPEN_BROWSER` (`1`/`0`), `SHOESENSE_YOLO_MODEL` (`yolo11n.pt`), `SHOESENSE_YOLO_CONF` (`0.25`), dan `SHOESENSE_YOLO_IMGSZ` (`480`).

### 4.2 Menjalankan via Docker (`Dockerfile` & `docker-compose.yml`)

`Dockerfile` memakai build dua tahap (*multi-stage*):
1. **Stage 1 (`node:22-alpine`)**: menjalankan `npm ci` dan `npm run build` di `frontend/` menghasilkan `frontend/dist`.
2. **Stage 2 (`python:3.13-slim`)**: memasang `libgl1`, `libglib2.0-0`, dan `libgomp1`; memasang PyTorch CPU *wheels* (`torch>=2.4.0`, `torchvision>=0.19.0`) tanpa CUDA agar ukuran *image* ringkas; menginstal `requirements.docker.txt` (`scikit-learn==1.8.0`, `timm>=1.0.0`, `ultralytics>=8.3.0`, `opencv-python-headless`, `scikit-image`, `flask`, `gunicorn`); menyalin seluruh kode aplikasi, `model_terbaik_penataan_sepatu.pkl`, `model_dl_terbaik_penataan_sepatu.pt`, `yolo11n.pt`, berkas audio MP3, serta `frontend/dist`; lalu berjalan sebagai `appuser` non-root dengan `HEALTHCHECK` ke `/api/health`.

Hal krusial pada `Dockerfile` adalah perintah Gunicorn dijalankan dengan **`--workers 1 --threads 4 --timeout 120`** (bukan multi-worker) agar *state* `HumanExitGate` di dalam memori (`_human_gates`) selalu konsisten antar-permintaan HTTP dari sesi kamera yang sama. Pada `docker-compose.yml`, kontainer `shoesense-ai` memetakan port host **`8093`** ke port kontainer **`5000`** (`http://localhost:8093`):

```bash
docker compose up --build
```
