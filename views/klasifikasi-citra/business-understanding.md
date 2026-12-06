# Business Understanding

Proyek klasifikasi citra ini membangun sistem pemantauan penataan sepatu secara otomatis untuk membedakan area penyimpanan sepatu yang **rapi** dari area yang **berantakan**. Model dikembangkan dengan pendekatan *Machine Learning* klasikal tanpa *neural network* agar ringan dijalankan pada server CPU biasa maupun dihubungkan dengan kamera web dan modul mikrokontroler ESP32-S3 CAM.

## 1. Latar Belakang Operasional

Pada area masuk ruang praktikum, laboratorium, musala, atau hunian bersama, penumpukan sepatu yang berserakan di lantai sering mengganggu jalur berjalan dan kerapian ruangan. Pemeriksaan manual membutuhkan petugas yang memeriksa lokasi secara berkala. Dengan kamera pengawas sederhana yang dipadukan dengan algoritma klasifikasi citra, sistem dapat memberi umpan balik langsung ketika susunan sepatu mulai berantakan, baik melalui dasbor web, peringatan suara, maupun indikator LED/buzzer pada perangkat ESP32-S3.

Selain tujuan aplikasi lapangan, versi terbaru proyek ini (`train_pipeline.py`) juga berangkat dari temuan teknis pada eksperimen sebelumnya (`24` fitur dan `main.ipynb` `48` fitur). Pada versi awal `24` fitur, validasi silang mencatat akurasi `97,83%`, tetapi ketika diuji melalui aliran kamera langsung, prediksinya sering meleset dan bias terhadap warna lantai tertentu. Penelusuran kode menemukan empat akar masalah:
1. Sebanyak 4 variasi augmentasi (`1.200` baris dari `300` berkas) dibuat terlebih dahulu sebelum pemecahan `StratifiedKFold`, dan di dalam `300` berkas awal terdapat 10 berkas duplikat identik berdasarkan hash MD5, sehingga citra yang sama bocor ke fold validasi.
2. Sembilan dari 24 fitur merupakan statistik warna RGB global seluruh gambar yang mengikat model pada warna ubin lantai dan pencahayaan ruangan tertentu.
3. Foto dataset umumnya berasio $4:3$, sedangkan umpan kamera web dan Camo Studio memakai rasio $16:9$ ($1280 \times 720$). Pengubahan ukuran langsung ke $512 \times 512$ memampatkan bentuk sepatu pada tampilan kamera langsung. Selain itu, tiga berkas foto memiliki tag orientasi EXIF yang tidak dinormalisasi saat dibaca.
4. `ExtraTrees` tanpa batas kedalaman dan `SVC(C=10.0)` menghafal variasi spesifik data latih dengan akurasi latih mencapai $100\%$.

## 2. Rumusan Masalah

Permasalahan bisnis dan rekayasa data yang dijawab dalam proyek ini meliputi empat poin utama:

1. Bagaimana merancang representasi fitur citra murni non-*neural network* yang peka terhadap keteraturan geometris susunan sepatu (sejajar rak vs acak bertumpuk), namun tahan terhadap perbedaan warna lantai, pencahayaan ruangan, dan rasio aspek kamera?
2. Bagaimana membangun protokol validasi tanpa kebocoran data agar estimasi akurasi mencerminkan kemampuan generalisasi pada ruangan atau lingkungan baru yang belum pernah dilihat model?
3. Bagaimana menggabungkan beberapa pengklasifikasi klasikal terregularisasi beserta ambang keputusan optimal supaya tetap stabil baik pada foto unggahan maupun tangkapan kamera *live*?
4. Bagaimana menyediakan jalur inferensi yang dapat diakses melalui peramban web, kamera desktop Camo Studio, serta perangkat kamera Wi-Fi ESP32-S3 CAM secara terintegrasi?

## 3. Tujuan Proyek

1. Membersihkan dataset dengan penyaringan duplikat MD5 (`300 -> 290` citra unik) dan normalisasi orientasi EXIF, serta menyeragamkan aspek rasio melalui *center-crop* $1:1$ ke $256 \times 256$ piksel.
2. Mengekstraksi **43 fitur *domain-invariant*** pada `feature_extractor.py` yang menggabungkan kontras HSV/CLAHE, tekstur multi-arah GLCM, tepi Sobel/Laplacian/Canny adaptif, orientasi gradien HOG, penjajaran garis Hough, geometri kontur/Momen Hu, dan *keypoint* SIFT.
3. Mengevaluasi model menggunakan `10-Fold StratifiedGroupKFold` berdasarkan 164 grup lokasi/NIM dengan augmentasi eksklusif pada fold latih, serta menguji ketahanan model pada simulasi kamera langsung (*SimLive*).
4. Menerapkan bundel model terbaik (`model_terbaik_penataan_sepatu.pkl`) ke server produksi Flask + React 19 yang telah dideploy di [https://image-classification-3.proyeksainsdata.my.id/](https://image-classification-3.proyeksainsdata.my.id/), skrip desktop `camo_kamera_hp.py`, dan firmware ESP32-S3.

## 4. Kriteria Keberhasilan Bisnis dan Teknis

| Kategori | Indikator | Target Desain | Hasil Tercapai |
|---|---|---|---|
| Kebersihan data | Penghapusan duplikat identik dan kebocoran lingkungan | 0 duplikat MD5 dan pemisahan grup uji | 290 citra unik dari 164 grup, 0 duplikat, 0 *missing value* |
| Generalisasi lingkungan baru | Akurasi dan ROC-AUC pada `10-Fold StratifiedGroupKFold` (*Clean*) | Mengungguli model lama (`83,25%`) | Akurasi **89,31%**, F1 **0,8912**, ROC-AUC **0,9395** |
| Ketahanan domain kamera *live* | Akurasi pada simulasi kamera $16:9$ dengan *noise* & *blur* (*SimLive*) | Mengatasi penurunan model lama (`70,94%`) | Akurasi **87,93%** (naik $+16{,}99$ poin), ROC-AUC **0,9395** |
| Efisiensi komputasi | Klasifikasi tanpa GPU dan tanpa *neural network* | Inferensi berjalan di server CPU standar | Bundel `.pkl` berukuran $2{,}40\text{ MB}$ dengan 4 model scikit-learn |
| Kesiapan operasional | Dukungan multi-input dan peringatan otomatis | Upload foto, kamera *live*, dan ESP32-CAM | Aplikasi web aktif di `image-classification-3.proyeksainsdata.my.id` + kontrol LED & audio |
