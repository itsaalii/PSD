# Data Understanding

Tahap *Data Understanding* mendokumentasikan sumber dataset citra `Citra/`, hasil penyaringan duplikat MD5, definisi matematis ke-43 fitur pada `feature_extractor.py`, serta analisis daya pisah statistik antar-kelas berdasarkan berkas `hasil_ekstraksi_fitur_augmentasi.csv` dan `klasifikasi.ipynb`.

## 1. Struktur Dataset dan Deduplikasi Citra

Dataset mentah awal tersimpan dalam folder `Citra/rapi/` dan `Citra/berantakan/` sebanyak 300 berkas foto berformat `.jpg`, `.jpeg`, `.png`, `.bmp`, atau `.webp`. Penamaan berkas mengandung awalan identitas NIM/lokasi (pola `^\d+-\d+`), yang dipakai oleh `train_pipeline.py` untuk mengelompokkan citra yang diambil di lingkungan yang sama (`group_prefix`).

Saat pemuatan pada `load_unique_dataset`, sistem menghitung hash MD5 biner setiap berkas dan menyaring **10 berkas duplikat identik**. Dataset bersih yang digunakan dalam seluruh pelatihan dan validasi silang berjumlah **290 citra unik** yang terbagi seimbang pada **164 grup lingkungan/NIM unik**:

| Kelas | Kode Target ($y$) | Jumlah Citra Unik | Proporsi | Karakteristik Visual Domain |
|---|---:|---:|---:|---|
| `berantakan` | `0` | 146 | 50,34% | Sepatu tersebar dengan sudut miring/diagonal acak, letak pasangan terpisah, saling menumpuk atau terbalik. |
| `rapi` | `1` | 144 | 49,66% | Sepatu berpasangan sejajar searah rak atau dinding ($0^\circ$ / $90^\circ$), tidak bertumpuk, celah antar-pasang teratur. |
| **Total** | | **290** | **100,00%** | **164 grup lingkungan unik**, 0 *missing value* |

Setelah setiap citra unik diberi 4 variasi (`baseline`, `flip_horizontal`, `cam_lowlight_jpeg`, `cam_bright_flip`), seluruh vektor fitur dicatat ke dalam `hasil_ekstraksi_fitur_augmentasi.csv` berdimensi **1.160 baris $\times$ 48 kolom** (5 kolom metadata: `nama_file`, `kelas`, `jenis_augmentasi`, `group_prefix`, `md5`, serta 43 kolom fitur numerik).

## 2. Perumusan Matematis 43 Fitur Domain-Invariant

Seluruh citra terlebih dahulu dinormalisasi menjadi gambar persegi berukuran $M \times N = 256 \times 256$ piksel ($I_{\text{BGR}}$), diubah ke skala keabuan $I_{\text{gray}}$, dihaluskan dengan filter Gaussian $3 \times 3$ ($\sigma = 0{,}6$), lalu ditingkatkan kontras lokalnya dengan CLAHE (*clipLimit* $= 2{,}0$, grid $8 \times 8$) menghasilkan $I_{\text{CLAHE}}$. Dari citra tersebut diekstraksi 7 kelompok fitur.

### 2.1 Pencahayaan dan Kontras Ternormalisasi (3 Fitur)

Untuk menghindari ketergantungan pada warna lantai (RGB mentah), sistem hanya mengambil statistik saturasi dari ruang warna HSV ($S \in [0, 255]$) dan simpangan baku intensitas pasca-CLAHE:

$$\mu_S = \frac{1}{MN}\sum_{x,y} S(x,y), \qquad \sigma_S = \sqrt{\frac{1}{MN}\sum_{x,y} \left(S(x,y) - \mu_S\right)^2}, \qquad \sigma_{\text{CLAHE}} = \operatorname{Std}(I_{\text{CLAHE}})$$

### 2.2 Tekstur Spasial Multi-Arah GLCM dan Anisotropi (9 Fitur)

Citra $I_{\text{CLAHE}}$ dikuantisasi dari 256 tingkat keabuan menjadi $L = 32$ tingkat melalui pergeseran bit ($I_q = \lfloor I_{\text{CLAHE}} / 8 \rfloor$). Matriks kookurensi simetris ternormalisasi $p(i, j \mid d, \theta)$ dihitung pada jarak $d \in \{1, 3\}$ dan empat sudut $\theta \in \{0^\circ, 45^\circ, 90^\circ, 135^\circ\}$. Empat deskriptor Haralick dihitung pada setiap pasangan $(d, \theta)$:

$$\text{Contrast} = \sum_{i,j=0}^{L-1} |i - j|^2 \, p(i,j), \qquad \text{Correlation} = \sum_{i,j=0}^{L-1} \frac{(i - \mu_i)(j - \mu_j)\,p(i,j)}{\sigma_i \sigma_j}$$

$$\text{Energy} = \sum_{i,j=0}^{L-1} p(i,j)^2, \qquad \text{Homogeneity} = \sum_{i,j=0}^{L-1} \frac{p(i,j)}{1 + |i - j|}$$

Dari keempat metrik tersebut diambil rata-rata global (`*_mean`) dan **anisotropi orientasi** (`*_aniso`), yakni selisih rata-rata arah ortogonal ($0^\circ, 90^\circ$) terhadap arah diagonal ($45^\circ, 135^\circ$):

$$\Delta\phi = \frac{1}{2}\left(\bar{\phi}_{0^\circ} + \bar{\phi}_{90^\circ}\right) - \frac{1}{2}\left(\bar{\phi}_{45^\circ} + \bar{\phi}_{135^\circ}\right)$$

Fitur ke-9 adalah entropi GLCM rata-rata $\bar{p}(i,j)$ di seluruh jarak dan sudut:

$$H_{\text{GLCM}} = -\sum_{i,j=0}^{L-1} \bar{p}_{\text{norm}}(i,j) \log_2\!\left(\bar{p}_{\text{norm}}(i,j) + \epsilon\right)$$

### 2.3 Tepi Struktural Adaptif (4 Fitur)

Operator Sobel $3 \times 3$ menghitung turunan parsial $G_x$ dan $G_y$ dari $I_{\text{CLAHE}}$, dengan magnitudo gradien $M_S(x,y) = \sqrt{G_x(x,y)^2 + G_y(x,y)^2}$. Dari sini diperoleh `sobel_mean` dan `sobel_std`. Ketajaman tepi orde kedua diukur dengan varians Laplacian:

$$\text{laplacian\_var} = \operatorname{Var}\!\left(\nabla^2 I_{\text{CLAHE}}\right) = \operatorname{Var}\!\left(\frac{\partial^2 I}{\partial x^2} + \frac{\partial^2 I}{\partial y^2}\right)$$

Untuk ketahanan terhadap perubahan eksposur kamera, deteksi tepi Canny memakai ambang adaptif berbasis median intensitas $\tilde{I} = \operatorname{Median}(I_{\text{CLAHE}})$:

$$T_{\text{low}} = \max(20,\; 0{,}5\,\tilde{I}), \qquad T_{\text{high}} = \min(220,\; 1{,}3\,\tilde{I}), \qquad \text{edge\_density} = \frac{1}{MN}\sum_{x,y} \mathbb{I}\!\left(I_{\text{Canny}}(x,y) > 0\right)$$

### 2.4 Orientasi Gradien HOG Global dan Konsistensi Kuadran 2x2 (11 Fitur)

Sudut orientasi gradien tak bertanda $\theta(x,y) = \operatorname{atan2}(G_y, G_x) \bmod 180^\circ$ dikelompokkan ke dalam 8 bin sudut selebar $22{,}5^\circ$ (`hog_bin_0` sampai `hog_bin_7`) dengan pembobotan magnitudo $M_S(x,y)$, lalu dinormalisasi menjadi distribusi probabilitas $h_0, \dots, h_7$. Dari distribusi tersebut dihitung entropi orientasi dan rasio tepi ortogonal terhadap diagonal:

$$H_{\text{HOG}} = -\sum_{b=0}^{7} h_b \log_2(h_b + \epsilon), \qquad \text{hog\_ortho\_ratio} = \frac{h_0 + h_7 + h_3 + h_4}{h_1 + h_2 + h_5 + h_6 + 10^{-6}}$$

Sepatu yang tertata sejajar rak menghasilkan dominasi gradien di sekitar $0^\circ$ dan $90^\circ$ ($h_0, h_7, h_3, h_4$), sehingga nilai `hog_ortho_ratio` cenderung lebih tinggi dan `hog_entropy` lebih rendah dibandingkan sepatu berserakan ke segala arah. Selain itu, citra dibagi menjadi 4 kuadran $128 \times 128$ untuk menghitung varians spasial antar-kuadran `hog_spatial_var`.

### 2.5 Penjajaran Garis Hough (4 Fitur)

Transformasi `cv2.HoughLinesP` (`threshold=40`, `minLineLength=25`, `maxLineGap=10`) mendeteksi segmen garis lurus pada peta tepi Canny. Selain jumlah garis (`hough_num_lines`) dan rata-rata panjangnya (`hough_len_mean`), dihitung koherensi orientasi ganda ($2\theta_k$) dan empat kali lipat ($4\theta_k$) berbobot panjang segmen $L_k$:

$$R_2 = \frac{\sqrt{\left(\sum_k L_k \cos 2\theta_k\right)^2 + \left(\sum_k L_k \sin 2\theta_k\right)^2}}{\sum_k L_k + \epsilon}, \qquad R_4 = \frac{\sqrt{\left(\sum_k L_k \cos 4\theta_k\right)^2 + \left(\sum_k L_k \sin 4\theta_k\right)^2}}{\sum_k L_k + \epsilon}$$

Nilai $R_2$ mendekati $1$ bila banyak tepi sejajar pada satu sumbu dominan, sedangkan $R_4$ mendekati $1$ bila garis-garis membentuk pola siku $90^\circ$.

### 2.6 Geometri Kontur dan Invarian Momen Hu (6 Fitur)

Dari kontur eksternal Canny diekstraksi `num_contours`, rata-rata dan simpangan baku luas kontur berluas $> 15$ piksel (`contour_area_mean`, `contour_area_std`), serta kepadatan konveks untuk kontur berluas $> 20$ piksel:

$$\text{Solidity} = \frac{A_{\text{contour}}}{A_{\text{convex\_hull}}}$$

Dua invarian bentuk bebas rotasi dan skala pertama dihitung dari momen Hu citra tepi Canny dengan kompresi logaritmik:

$$h'_m = -\operatorname{sgn}(\eta_m)\log_{10}\!\left(|\eta_m| + \epsilon\right), \qquad m \in \{1, 2\}$$

### 2.7 Mikro-Geometri Keypoint SIFT (6 Fitur)

Detektor SIFT (`nfeatures=300`) mengekstrak titik sudut invarian skala melalui piramida *Difference of Gaussians* (DoG):

$$D(x, y, \sigma) = \left(G(x, y, k\sigma) - G(x, y, \sigma)\right) * I_{\text{gray}}(x, y)$$

Dari daftar *keypoint* terdeteksi dihitung enam ringkasan statistik: `sift_num_kp`, `sift_resp_mean`, `sift_resp_std`, `sift_size_mean`, `sift_size_std`, dan sebaran spasial `sift_spatial_spread` ($\sigma_x \cdot \sigma_y$).

## 3. Hasil Eksplorasi dan Daya Pisah Fitur (EDA)

Pengujian statistik pada `290` citra unik `baseline` di `hasil_ekstraksi_fitur_augmentasi.csv` dan uji ANOVA F-score pada `klasifikasi.ipynb` membuktikan bahwa fitur anisotropi tekstur dan orientasi gradien menjadi pembeda terkuat antara susunan rapi dan berantakan.

| Fitur | Rata-Rata `rapi` ($\pm$ SD) | Rata-Rata `berantakan` ($\pm$ SD) | F-Score ANOVA | $p$-value |
|---|---:|---:|---:|---:|
| `glcm_homogeneity_aniso` | - | - | **86,88** | $3{,}14 \times 10^{-18}$ |
| `glcm_correlation_aniso` | - | - | **79,06** | $6{,}78 \times 10^{-17}$ |
| `hog_entropy` | $2{,}8939 \pm 0{,}0690$ | $2{,}9497 \pm 0{,}0347$ | **76,27** | $2{,}06 \times 10^{-16}$ |
| `hog_ortho_ratio` | $1{,}8149 \pm 0{,}5225$ | $1{,}3759 \pm 0{,}3264$ | **73,84** | $5{,}47 \times 10^{-16}$ |
| `glcm_contrast_aniso` | - | - | **57,91** | $3{,}93 \times 10^{-13}$ |
| `hog_bin_2` ($45^\circ$ diagonal) | - | - | **57,17** | $5{,}39 \times 10^{-13}$ |
| `sift_size_mean` | - | - | **48,96** | $1{,}83 \times 10^{-11}$ |
| `hough_align_2fold` | $0{,}3371 \pm 0{,}2050$ | $0{,}2601 \pm 0{,}1380$ | **14,07** | $2{,}13 \times 10^{-4}$ |

Kelas `rapi` mencatat `hog_ortho_ratio` rata-rata $1{,}8149$ (jauh lebih tinggi daripada `1,3759` pada `berantakan`), `hough_align_2fold` lebih tinggi ($0{,}3371$ vs $0{,}2601$), serta `hog_entropy` lebih rendah ($2{,}8939$ vs $2{,}9497$), yang konsisten dengan keteraturan sudut pasangan sepatu terhadap arah rak atau lantai.
