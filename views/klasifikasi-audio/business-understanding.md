# Business Understanding

Proyek klasifikasi audio ini dibangun untuk memantau tingkat kebisingan di Laboratorium Teknik Informatika secara objektif dan berkelanjutan. Seluruh sampel pelatihan direkam di lingkungan laboratorium dan modelnya disiapkan agar dapat dijalankan langsung pada komputer pengawas di ruangan tersebut.

## 1. Latar Belakang Operasional

Aktivitas di Laboratorium Teknik Informatika mencakup praktikum pemrograman, simulasi jaringan, pengolahan data, hingga ujian kompetensi. Pekerjaan tersebut menuntut konsentrasi tinggi, namun suasana ruangan sering terganggu oleh suara percakapan keras, gesekan kursi pada lantai, ketukan meja, atau pemutaran audio tanpa *headphone*.

Selama ini penertiban ruangan bergantung pada teguran manual asisten laboratorium atau dosen pengampu. Cara tersebut memiliki tiga kendala utama di lapangan. Asisten harus membagi fokus antara membimbing mahasiswa yang mengalami galat kode dan memantau kondisi ruangan. Persepsi tentang batas suara yang dianggap mengganggu juga berbeda antar-orang sehingga keputusan menegur sering bersifat subjektif dan canggung secara sosial. Di samping itu, pengawasan manual tidak bisa mencakup seluruh sudut ruangan secara terus-menerus ketika asisten sedang mendampingi satu meja tertentu.

Penggunaan sensor mikrofon yang terhubung dengan model klasifikasi terlatih memindahkan penilaian kebisingan dari persepsi subjektif ke ukuran kuantitatif berbasis sinyal akustik. Data rekaman yang dipakai untuk melatih model berasal dari kondisi nyata di laboratorium, baik saat praktikum berlangsung ramai maupun saat suasana hening dengan suara ketikan papan ketik dan dengung pendingin ruangan.

## 2. Rumusan Masalah

Berdasarkan kondisi operasional tersebut, terdapat empat persoalan teknis yang diselesaikan dalam proyek ini:

1. Bagaimana merepresentasikan karakteristik akustik suara gaduh (percakapan ramai, tawa, gesekan benda) dan suara normal ruangan (hening, ketikan, dengung kipas/AC) ke dalam vektor fitur numerik berdimensi ringkas?
2. Bagaimana mencegah segmen audio berlabel `berisik` yang mengandung jeda hening di awal atau akhir rekaman merusak proses pembelajaran model?
3. Algoritma klasifikasi apa yang menghasilkan akurasi tertinggi sekaligus tingkat kesalahan alarm palsu (*false positive*) terendah pada dataset akustik laboratorium?
4. Bagaimana menerapkan model tersebut ke dalam sistem pemantauan *real-time* yang stabil, dapat dikendalikan dari jarak jauh oleh pengelola lab, dan tidak membebani pemakaian komputer laboratorium?

## 3. Tujuan Proyek

Tujuan teknis yang ditetapkan dan direalisasikan pada repositori `audio-classification` adalah sebagai berikut:

1. Menyusun pipeline ekstraksi 16 fitur Pengolahan Sinyal Digital (PSD) berbasis jendela waktu $4{,}0\text{ detik}$ dengan pergeseran $1{,}0\text{ detik}$ dan filter jeda hening $\text{RMS} \ge 0{,}015$ dari 200 rekaman MP3 laboratorium.
2. Mengevaluasi secara adil 12 algoritma klasifikasi *Machine Learning* pada pembagian data latih-uji berstrata 80:20 dan validasi silang 5 lipatan.
3. Memilih dan menyimpan model dengan presisi kelas `berisik` tertinggi beserta objek normalisasi `RobustScaler` ke dalam artefak biner `.pkl`.
4. Membangun dua jalur implementasi nyata: skrip pemantauan terminal mandiri (`live_audio_detect.py`) dan aplikasi web *AcoustiKNN Studio* berbasis FastAPI, React, WebSocket, dan Docker dengan arsitektur dua peran (*PC Lab Display* dan *Admin Remote Control*).

## 4. Kriteria Keberhasilan Bisnis dan Teknis

Keberhasilan proyek diukur melalui dua kelompok indikator yang dapat diverifikasi langsung dari hasil pengujian model dan perilaku aplikasi.

| Kategori | Indikator | Target Desain | Hasil Tercapai |
|---|---|---|---|
| Data | Dataset fitur bersih tanpa nilai hilang | Representasi seimbang dua kelas | 5.286 segmen (51,68% non-berisik, 48,32% berisik), 0 *missing value* |
| Performa model | Akurasi pada data uji independen | $\ge 95\%$ | **97,64%** pada 1.058 segmen uji |
| Keandalan alarm | Presisi kelas `berisik` dan *False Positive Rate* | Presisi $\ge 95\%$, FPR $< 5\%$ | Presisi **98,60%**, FPR **1,28%** (7 dari 547 segmen tenang) |
| Stabilitas | Konsistensi 5-Fold Cross Validation | Rata-rata $\ge 95\%$ | **97,52%** dengan simpangan baku $0{,}27\%$ |
| Pemisahan kelas | Skor ROC-AUC pada data uji | $\ge 0{,}95$ | **0,9915** |
| Operasional sistem | Kontrol alarm terhadap suara sesaat | Tidak memicu alarm untuk gangguan tunggal | Mekanisme *Rolling Window* (1s sampai 30s) dengan ambang konsistensi 75% atau 80% |

Penetapan presisi kelas `berisik` sebagai metrik prioritas berakar pada kebutuhan pengguna di laboratorium. Jika model terlalu sering memicu alarm saat ruangan sebenarnya tenang (*false alarm*), asisten dan mahasiswa akan mematikan sistem peringatan karena dianggap mengganggu. Sebaliknya, alarm yang hanya berbunyi saat kebisingan konsisten terjadi menjaga kredibilitas sistem di ruangan.
