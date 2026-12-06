# Data Preprocessing

Tahap *Data Preprocessing* mengubah berkas rekaman audio mentah menjadi matriks fitur tabular siap latih. Di dalam `train.ipynb`, proses ini mencakup empat langkah: segmentasi *sliding window*, penyaringan jeda hening pada kelas `berisik`, pembagian data berstrata, serta penskalaan fitur dengan `RobustScaler`.

## 1. Segmentasi Jendela Geser (Sliding Window)

Setiap berkas audio berdurasi sekitar 30 detik dipotong menjadi jendela pengamatan tetap sepanjang $T_{\text{win}} = 4{,}0\text{ detik}$ dengan pergeseran jendela $T_{\text{hop}} = 1{,}0\text{ detik}$. Dalam satuan sampel pada $f_s = 22.050\text{ Hz}$:

$$N_{\text{win}} = f_s \cdot T_{\text{win}} = 88.200\text{ sampel}, \qquad N_{\text{hop}} = f_s \cdot T_{\text{hop}} = 22.050\text{ sampel}$$

Rasio tumpang tindih (*overlap*) antar-segmen yang berurutan adalah:

$$\text{Overlap} = \frac{T_{\text{win}} - T_{\text{hop}}}{T_{\text{win}}} \times 100\% = \frac{4{,}0 - 1{,}0}{4{,}0} \times 100\% = 75\%$$

Jika sebuah rekaman audio memiliki total panjang $L \ge N_{\text{win}}$ sampel, jumlah segmen mentah maksimum yang dapat diekstraksi dinyatakan dengan:

$$M_{\text{seg}} = \left\lfloor \frac{L - N_{\text{win}}}{N_{\text{hop}}} \right\rfloor + 1$$

```text
Waktu (detik) : 0     1     2     3     4     5     6
Sinyal Audio  : |-----|-----|-----|-----|-----|-----|
Segmen 0      : [=========== 4,0 detik ===========]
Segmen 1      :       [=========== 4,0 detik ===========]
Segmen 2      :             [=========== 4,0 detik ===========]
                <-1s-> Hop
                      <------ 3s Overlap (75%) ------>
```

Pemotongan tanpa tumpang tindih berisiko membelah kejadian suara singkat di perbatasan detik keempat. Dengan pergeseran 1 detik, transisi kejadian akustik tetap tertangkap utuh pada segmen berikutnya sekaligus meningkatkan jumlah sampel nyata menjadi 5.286 segmen tanpa penambahan derau sintetis. Pada saat inferensi langsung dari mikrofon, mekanisme ini juga cocok dengan penyangga sirkular (*circular buffer*) 4 detik yang dievaluasi setiap 1 detik.

## 2. Penyaringan Jeda Hening (Silence Trimming)

Rekaman lapangan pada kelas `berisik` sering memiliki jeda diam selama 1 hingga 2 detik di awal sebelum aktivitas ramai dimulai atau di bagian akhir setelah suara mereda. Jika segmen hening tersebut tetap diberi label `1` (`berisik`), data latih akan mengandung *label noise* yang memicu alarm palsu ketika ruangan sebenarnya sepi.

Untuk menjaga kemurnian label latih, `train.ipynb` menerapkan penyaringan berbasis energi RMS khusus pada rekaman `berisik`:

$$\mathcal{D}_{\text{berisik}} = \left\{ s_i \in \mathcal{S}_{\text{berisik}} \;\middle|\; \text{RMS}(s_i) \ge \tau_{\text{trim}} \right\}, \qquad \tau_{\text{trim}} = 0{,}015$$

Segmen dari kelas `berisik` yang memiliki $\text{RMS} < 0{,}015$ tidak dimasukkan ke dataset pelatihan, sedangkan segmen dari kelas `non-berisik` tetap dipertahankan seluruhnya (`min_rms_thresh=None`). Label kelas asli tidak pernah diubah; penyaringan hanya membuang potongan kosong pada kelas target `1`.

Pada aplikasi produksi (`backend/app/services/predictor.py`), perlakuan untuk sinyal hening dibagi dua:
- Pada jalur mikrofon *live* (`is_live=True`), nilai dasar ambang hening memakai `DEFAULT_SILENCE_RMS = 0.015`, atau ditingkatkan secara adaptif saat kalibrasi ruangan dilakukan (`baseline_rms > 0.005`):
  $$\tau_{\text{live}} = \max\left(0{,}015,\; \min\left(0{,}045,\; 1{,}30 \cdot \text{RMS}_{\text{baseline}}\right)\right)$$
- Pada jalur analisis berkas unggahan (`is_live=False`), ambang diturunkan ke `0.003` agar berkas audio bervolume rendah tetap dianalisis oleh model alih-alih langsung dilewati sebagai hening mutlak.

Selain itu, fungsi `prepare_chunk_4s` memastikan panjang input inferensi selalu tepat $88.200$ sampel: jika sinyal kurang dari $88.200$ sampel dilakukan *zero-padding* di belakang, sedangkan jika lebih panjang diambil $88.200$ sampel terakhir.

## 3. Pembagian Data Berstrata (Stratified Train-Test Split)

Dataset `audio_features_4s.csv` (5.286 baris) dipisahkan menjadi matriks fitur $X \in \mathbb{R}^{5286 \times 16}$ dan vektor target $y \in \{0, 1\}^{5286}$, lalu dibagi menggunakan `train_test_split` dengan rasio 80:20, `random_state=42`, dan `stratify=y`.

| Subset Data | Total Segmen | `non-berisik` (`0`) | `berisik` (`1`) | Proporsi `berisik` |
|---|---:|---:|---:|---:|
| Data Latih (*Training*) | 4.228 (80,0%) | 2.185 | 2.043 | 48,32% |
| Data Uji (*Testing*) | 1.058 (20,0%) | 547 | 511 | 48,30% |
| **Total** | **5.286** | **2.732** | **2.554** | **48,32%** |

## 4. Normalisasi Fitur dengan RobustScaler

Ke-16 fitur akustik berada pada skala numerik yang sangat berbeda: `rms` berada di sekitar $10^{-2}$, `zcr` di sekitar $10^{-1}$, `mfcc_1` di kisaran ratusan negatif, dan `spectral_centroid` mencapai ribuan Hertz. Karena algoritma K-Nearest Neighbors menghitung jarak geometris antar-titik, fitur berskala ribuan akan mendominasi fitur berskala desimal jika tidak dinormalisasi.

Berbeda dengan `StandardScaler` yang memakai rata-rata ($\mu$) dan simpangan baku ($\sigma$) yang mudah bergeser akibat lonjakan suara mendadak (*burst noise*), `train.ipynb` memakai `RobustScaler` yang hanya bergantung pada kuartil:

$$x'_j = \frac{x_j - Q_2(x_j)}{Q_3(x_j) - Q_1(x_j)} = \frac{x_j - \text{Median}(x_j)}{\text{IQR}(x_j)}$$

Objek `scaler` hanya di-*fit* pada data latih (`scaler.fit_transform(X_train)`) dan kemudian diterapkan pada data uji (`scaler.transform(X_test)`) guna menghindari kebocoran data (*data leakage*). Parameter kuartil hasil pembacaan `audio_features_4s.csv` untuk beberapa fitur utama tercantum di bawah ini:

| Fitur | $Q_1$ (Persentil 25) | $Q_2$ / Median | $Q_3$ (Persentil 75) | $\text{IQR} = Q_3 - Q_1$ |
|---|---:|---:|---:|---:|
| `rms` | $0{,}0166$ | $0{,}0402$ | $0{,}0895$ | $0{,}0729$ |
| `spectral_centroid` | $1.352{,}80$ | $1.632{,}16$ | $1.983{,}86$ | $631{,}07$ |
| `zcr` | $0{,}0620$ | $0{,}0765$ | $0{,}0975$ | $0{,}0355$ |
| `mfcc_1` | $-356{,}53$ | $-269{,}20$ | $-187{,}62$ | $168{,}92$ |
| `mfcc_2` | $107{,}74$ | $128{,}05$ | $146{,}99$ | $39{,}26$ |
| `mfcc_3` | $-36{,}61$ | $-19{,}40$ | $-2{,}44$ | $34{,}18$ |

Setelah proses pelatihan, objek `RobustScaler` disimpan ke disk dalam berkas `scaler_audio.pkl` berukuran 1.175 byte untuk digunakan secara identik saat inferensi.
