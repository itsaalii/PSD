# Data Understanding

Tahap *Data Understanding* menguraikan sumber data audio mentah, dasar teori digitalisasi sinyal, formulasi matematis ke-16 fitur Pengolahan Sinyal Digital (PSD), serta hasil analisis eksploratif terhadap dataset fitur `audio_features_4s.csv`.

## 1. Sumber dan Struktur Dataset Mentah

Data mentah proyek disimpan dalam dua arsip terkompresi di repositori:

- `berisik.zip`: berisi **100 berkas audio MP3** berdurasi sekitar 30 detik per berkas yang merekam kondisi gaduh di laboratorium, meliputi percakapan ramai, tawa, gesekan kursi, serta suara aktivitas fisik lainnya.
- `non-berisik.zip`: berisi **100 berkas audio MP3** berdurasi sekitar 30 detik per berkas yang merekam kondisi kondusif, meliputi keheningan ruangan, dengung pendingin udara (AC), kipas komputer, dan ketikan papan ketik ringan.

Setelah melewati pipeline segmentasi 4 detik dan penyaringan jeda hening pada `train.ipynb`, hasil ekstraksi disimpan ke berkas `audio_features_4s.csv` dengan dimensi **5.286 baris $\times$ 20 kolom**. Sebanyak **199 berkas audio unik** menghasilkan segmen valid (99 berkas dari kelas `berisik` dan 100 berkas dari kelas `non-berisik`), tanpa ada nilai hilang (*missing value* = 0). Satu berkas pada kelas `berisik` tidak menghasilkan segmen valid karena seluruh potongannya berada di bawah ambang energi `MIN_RMS_BERISIK = 0.015` atau gagal diekstrak saat pemindaian arsip.

| Kelas | Kode Label | Jumlah Berkas Valid | Jumlah Segmen 4 Detik | Proporsi |
|---|---:|---:|---:|---:|
| `non-berisik` | `0` | 100 | 2.732 | 51,68% |
| `berisik` | `1` | 99 | 2.554 | 48,32% |
| **Total** | | **199** | **5.286** | **100,00%** |

Selain 16 kolom fitur numerik, berkas `audio_features_4s.csv` menyertakan empat kolom metadata: `segment_idx`, `file_name`, `label_name`, dan `label`.

## 2. Digitalisasi Sinyal dan Teorema Nyquist-Shannon

Setiap berkas audio didekode menjadi sinyal diskrit satu kanal (*mono*) pada laju sampling $f_s = 22.050\text{ Hz}$ melalui `librosa.load(..., sr=22050)`. Pemilihan laju sampling tersebut berlandaskan Teorema Sampling Nyquist-Shannon, yang menyatakan bahwa sinyal analog dengan komponen frekuensi tertinggi $f_{\max}$ dapat direkonstruksi secara utuh apabila dicuplik dengan frekuensi sampling minimal dua kali lipatnya:

$$f_s \ge 2 f_{\max}$$

Dengan $f_s = 22.050\text{ Hz}$, batas frekuensi Nyquist sistem berada pada:

$$f_{\text{Nyquist}} = \frac{f_s}{2} = 11.025\text{ Hz}$$

Rentang $0\text{ Hz}$ hingga $11.025\text{ Hz}$ sudah mencakup frekuensi fundamental vokal manusia (sekitar $85 - 255\text{ Hz}$), formant percakapan ($300 - 3.400\text{ Hz}$), hingga komponen desis dan benturan benda berfrekuensi tinggi ($4.000 - 10.000\text{ Hz}$), tanpa memerlukan beban komputasi sebesar audio CD penuh ($44.100\text{ Hz}$).

Pada panjang jendela $T_{\text{win}} = 4{,}0\text{ detik}$, jumlah titik amplitudo diskrit dalam satu segmen $x = (x[0], x[1], \dots, x[N-1])$ adalah:

$$N = f_s \cdot T_{\text{win}} = 22.050 \times 4{,}0 = 88.200\text{ sampel}$$

## 3. Formulasi Matematis 16 Fitur Pengolahan Sinyal Digital

Untuk setiap segmen 4 detik, kode di `train.ipynb` dan `backend/app/services/features.py` mengekstraksi 16 nilai rata-rata temporal dari tiga ranah analisis sinyal menggunakan `librosa`.

### 3.1 Root Mean Square (RMS) Energy (`rms`, Ranah Waktu)

Energi RMS mengukur rata-rata kuadrat amplitudo gelombang suara untuk merepresentasikan kekuatan fisik sinyal. Untuk $N$ sampel diskrit pada satu bingkai atau segmen:

$$\text{RMS} = \sqrt{\frac{1}{N} \sum_{n=0}^{N-1} |x[n]|^2}$$

Dalam `librosa.feature.rms`, nilai RMS dihitung per bingkai (*frame*) lalu dirata-ratakan sepanjang jendela 4 detik. Suara teriakan dan obrolan ramai memiliki fluktuasi amplitudo besar sehingga nilai RMS-nya jauh melampaui kondisi ruangan tenang.

### 3.2 Zero Crossing Rate (`zcr`, Ranah Waktu)

*Zero Crossing Rate* menghitung laju perubahan tanda sinyal (dari positif ke negatif atau sebaliknya) melewati sumbu nol:

$$\text{ZCR} = \frac{1}{2(N-1)} \sum_{n=1}^{N-1} \left| \operatorname{sgn}(x[n]) - \operatorname{sgn}(x[n-1]) \right|$$

dengan fungsi tanda $\operatorname{sgn}(v) = 1$ untuk $v \ge 0$ dan $-1$ untuk $v < 0$. Fitur ini sensitif terhadap komponen suara aperiodik berfrekuensi tinggi, seperti gesekan kursi, gemerisik, atau desis mikrofon.

### 3.3 Spectral Centroid (`spectral_centroid`, Ranah Frekuensi)

Sebelum fitur frekuensi dihitung, sinyal dipetakan dari domain waktu ke domain frekuensi menggunakan *Short-Time Fourier Transform* (STFT):

$$X[k] = \sum_{n=0}^{N_f-1} x[n] \, w[n] \, e^{-j 2\pi k n / N_f}$$

dengan $w[n]$ adalah fungsi jendela (*window function*, default Hann pada `librosa`) dan $N_f$ adalah ukuran FFT. *Spectral Centroid* menyatakan titik pusat massa magnitudo spektrum dalam satuan Hertz:

$$f_c = \frac{\sum_{k=0}^{K-1} f[k] \cdot |X[k]|}{\sum_{k=0}^{K-1} |X[k]|}$$

Nilai $f_c$ yang lebih tinggi menandakan energi suara terkonsentrasi pada frekuensi tinggi (terdengar lebih tajam atau nyaring), sedangkan dengung AC atau kipas komputer cenderung memiliki $f_c$ lebih rendah.

### 3.4 Mel-Frequency Cepstral Coefficients (`mfcc_1` sampai `mfcc_13`, Ranah Psikoakustik)

Persepsi pendengaran manusia terhadap frekuensi tidak bersifat linear, melainkan mendekati skala logaritmik di atas $1.000\text{ Hz}$. Frekuensi dalam Hertz ($f$) dipetakan ke skala Mel ($m$) melalui persamaan:

$$m(f) = 2595 \log_{10}\left(1 + \frac{f}{700}\right)$$

Spektrum daya hasil STFT dilewatkan melalui bank filter segitiga berjumlah $M$ pita pada skala Mel untuk memperoleh energi log-Mel $\log(S[m])$, lalu didekorelasikan menggunakan *Discrete Cosine Transform* (DCT-II):

$$C_k = \sum_{m=1}^{M} \log(S[m]) \cos\left( \frac{\pi \, k \, (m - 0{,}5)}{M} \right), \quad k \in \{1, 2, \dots, 13\}$$

Koefisien pertama (`mfcc_1`) menangkap kontur energi spektral keseluruhan pada skala Mel, sedangkan koefisien `mfcc_2` hingga `mfcc_13` menangkap bentuk selubung spektral (*spectral envelope*) atau timbre untuk membedakan suara manusia, benturan, dan derau mesin ruangan.

## 4. Analisis Data Eksploratif (EDA) pada `audio_features_4s.csv`

Pengukuran statistik langsung pada 5.286 baris di `audio_features_4s.csv` menunjukkan perbedaan distribusi yang jelas antara kelas `berisik` dan `non-berisik`, terutama pada energi `rms` dan koefisien `mfcc_1`.

| Fitur | Rata-Rata `berisik` | Median `berisik` | SD `berisik` | Rata-Rata `non-berisik` | Median `non-berisik` | SD `non-berisik` | Korelasi Pearson dengan `label` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `mfcc_1` | $-197{,}84$ | $-199{,}86$ | $98{,}52$ | $-356{,}79$ | $-344{,}25$ | $138{,}53$ | $+0{,}5493$ |
| `rms` | $0{,}0965$ | $0{,}0820$ | $0{,}0687$ | $0{,}0299$ | $0{,}0181$ | $0{,}0370$ | $+0{,}5200$ |
| `zcr` | $0{,}0993$ | $0{,}0858$ | $0{,}0486$ | $0{,}0792$ | $0{,}0694$ | $0{,}0432$ | $+0{,}2136$ |
| `spectral_centroid` | $1.828{,}71\text{ Hz}$ | $1.694{,}18\text{ Hz}$ | $579{,}88\text{ Hz}$ | $1.679{,}97\text{ Hz}$ | $1.509{,}38\text{ Hz}$ | $651{,}60\text{ Hz}$ | $+0{,}1194$ |

Beberapa koefisien MFCC tingkat menengah juga berkorelasi negatif cukup kuat terhadap kelas `berisik`, di antaranya `mfcc_5` ($r = -0{,}4642$), `mfcc_3` ($r = -0{,}4528$), `mfcc_6` ($r = -0{,}3404$), dan `mfcc_8` ($r = -0{,}3261$). Selain itu, perhatikan bahwa simpangan baku `rms` dan `spectral_centroid` relatif lebar dan terdapat selisih antara rata-rata dan median (misalnya median `rms` kelas `non-berisik` bernilai $0{,}0181$ sementara rata-ratanya $0{,}0299$). Pola kemencengan (*skewness*) dan keberadaan letupan suara sesaat inilah yang menjadi alasan penggunaan `RobustScaler` pada tahap pra-pemrosesan.
