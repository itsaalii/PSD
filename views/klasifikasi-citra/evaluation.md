# Evaluation

Tahap *Evaluation* menyajikan hasil pengujian bebas kebocoran data (*zero data leakage*) menggunakan `10-Fold StratifiedGroupKFold` pada **290 citra unik** (`164` grup lokasi/NIM), mencakup benchmark lengkap 10 metode (9 *Deep Learning* vs *Classical ML*), evaluasi mendalam `ViT-Small`, evaluasi rinci *Classical ML Ensemble*, uji perbandingan inferensi langsung, serta rangkuman evolusi eksperimen awal.

## 1. Definisi Matematis Metrik Evaluasi

Dengan kelas positif `1` (`rapi`) dan kelas negatif `0` (`berantakan`), evaluasi dihitung dari prediksi *out-of-fold* (OOF) pada seluruh 290 citra unik:

$$\text{Accuracy} = \frac{\text{TP} + \text{TN}}{\text{TP} + \text{TN} + \text{FP} + \text{FN}}$$

$$\text{Precision}_c = \frac{\text{TP}_c}{\text{TP}_c + \text{FP}_c}, \qquad \text{Recall}_c = \frac{\text{TP}_c}{\text{TP}_c + \text{FN}_c}, \qquad \text{F1}_c = \frac{2 \cdot \text{Precision}_c \cdot \text{Recall}_c}{\text{Precision}_c + \text{Recall}_c}$$

$$\text{ROC-AUC} = \int_0^1 \text{TPR}\!\left(\text{FPR}^{-1}(u)\right)\,du$$

## 2. Benchmark 10 Metode: Deep Learning vs Classical ML

Seluruh kandidat dievaluasi pada lipatan `10-Fold StratifiedGroupKFold` yang **identik** (`hasil_perbandingan_deep_learning.csv`, ambang default `0,50` untuk kandidat DL dan `0,48` untuk *Classical ML Ensemble*):

| Metode | Kategori | Dimensi | Clean Acc | Clean TTA Acc | Clean AUC | Clean F1 | SimLive Acc | SimLive AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **ViT-Small (IN-21k)** | Pure Vision Transformer (Global Attention) | 384 | 97,93% | **98,28%** | **0,9987** | **0,9827** | **97,24%** | 0,9944 |
| **Swin-Tiny (IN-22k)** | Hierarchical Shifted-Window Transformer | 768 | **98,28%** | 97,93% | 0,9977 | 0,9793 | 96,55% | **0,9951** |
| **ConvNeXt-Tiny (IN-22k)** | Modernized Pure-CNN | 768 | 97,24% | 97,59% | 0,9951 | 0,9758 | 96,21% | 0,9930 |
| **ResNet-50** | Deep Residual CNN | 2048 | 96,21% | 97,24% | 0,9983 | 0,9728 | 96,55% | 0,9906 |
| **MobileNetV3-Large** | Lightweight CNN | 1280 | 97,24% | 97,24% | 0,9940 | 0,9724 | 93,79% | 0,9871 |
| **DenseNet-121** | Dense Feature-Reuse CNN | 1024 | 97,93% | 96,90% | 0,9965 | 0,9689 | 96,55% | 0,9915 |
| **DINOv2-Small (LVD-142M)** | Self-Supervised Foundation ViT | 384 | 96,55% | 96,55% | 0,9956 | 0,9655 | 96,21% | 0,9882 |
| **EfficientNet-B0** | Compound-Scaled CNN | 1280 | 97,24% | 96,55% | 0,9963 | 0,9655 | 93,79% | 0,9779 |
| **Custom CNN (4-Block Conv2D)** | Scratch CNN | 128 | 93,45% | 93,45% | 0,9767 | 0,9338 | 86,55% | 0,9318 |
| **Classical ML Ensemble (SVM+ET+GB+LR)** | Classical ML (Non-NN) | 43 | 89,31% | 89,31% | 0,9395 | 0,8912 | 87,93% | 0,9395 |

![Perbandingan Lengkap Metode Deep Learning vs Classical ML](komparasi_ml_vs_dl.png)

Tiga temuan utama dari benchmark 10 metode tersebut:
1. **Keunggulan *Global Attention* pada `ViT-Small`**: Pada dimensi embedding kompak `384`, `ViT-Small` mencatat akurasi tertinggi pada *Clean TTA* (**98,28%**, naik menjadi **98,62%** setelah penalaan ambang $\tau = 0{,}55$) dan *SimLive* (**97,24%**, naik menjadi **97,59%** pada $\tau = 0{,}55$) dengan ROC-AUC *Clean* tertinggi (**0,9987**). Atensi global antar-patch membantu menangkap keselarasan antar-pasang sepatu di seluruh bidang pandang.
2. **Ketahanan *SimLive* Model *Pretrained* vs *Scratch CNN***: `Custom CNN` yang dilatih dari nol turun tajam sebesar $6{,}90$ poin saat diuji pada kondisi kamera *live* ($93{,}45\% \to 86{,}55\%$, lebih rendah dari *Classical ML* $87{,}93\%$). Sebaliknya, seluruh arsitektur *Transformer* dan *CNN* modern terlatih awal hanya turun sekitar $0{,}35 - 1{,}38$ poin pada *SimLive*.
3. **Nilai Strategis *Classical ML* 43 Fitur**: Meskipun selisih akurasinya sekitar $9{,}31 - 9{,}66$ poin di bawah `ViT-Small`, *Classical ML Ensemble* tetap unggul atas `Custom CNN` pada *SimLive* ($87{,}93\%$ vs $86{,}55\%$), sangat ringan (`2,40 MB`), dan memberikan inferensi CPU tercepat tanpa ketergantungan *neural network*.

## 3. Evaluasi Mendalam Engine Deep Learning (`ViT-Small`, $\tau = 0{,}55$)

Setelah penalaan ambang seimbang (`train_dl_pipeline.py`), `ViT-Small` + *Regularized MLP Head* + *2-View Flip TTA* pada $\tau = 0{,}55$ mencatat metrik berikut:
- **GroupCV Clean (2-View TTA)**: Akurasi **98,62%** ($286/290$ citra benar), F1-score **0,9861**, ROC-AUC **0,9987**.
- **GroupCV SimLive ($1280 \times 720$)**: Akurasi **97,59%** ($283/290$ citra benar), ROC-AUC **0,9944** (`f1_simlive` `0,9756` pada nilai rujukan `dl_model_utils.py` / `0,9761` pada catatan `README.md`).
- **ImageCV (`10-Fold StratifiedKFold`)**: Akurasi **97,24%** (sesuai keluaran `train_dl_pipeline.py` di `README.md`).

![Evaluasi Model Deep Learning Terbaik ViT-Small](evaluasi_dl_terbaik.png)

Matriks konfusi OOF *GroupCV Clean* untuk `ViT-Small` pada $\tau = 0{,}55$ (berdasarkan `evaluasi_dl_terbaik.png`, $N = 290$):

| Aktual \ Prediksi | Prediksi `berantakan` (`0`) | Prediksi `rapi` (`1`) | Total Aktual |
|---|---:|---:|---:|
| **Aktual `berantakan` (`0`)** | **144** (98,63%) | **2** (1,37%) | 146 |
| **Aktual `rapi` (`1`)** | **2** (1,39%) | **142** (98,61%) | 144 |
| **Total Prediksi** | 146 | 144 | **290** |

Hanya terjadi **2 False Positive** dan **2 False Negative** di seluruh 290 citra unik dari 164 grup lingkungan yang berbeda.

## 4. Evaluasi Mendalam Engine Classical ML (`43` Fitur, $\tau = 0{,}48$)

### 4.1 Perbandingan Model ML Lama (`24` Fitur) vs Model ML Baru (`43` Fitur)

Pada protokol *zero data leakage* (`10-Fold StratifiedGroupKFold`), penggantian 24 fitur lama (yang memakai RGB global dan *resize* $512 \times 512$) menjadi 43 fitur *domain-invariant* memberikan lonjakan besar terutama pada simulasi kamera *live*:

| Konfigurasi Model | Akurasi *Clean* | ROC-AUC *Clean* | Akurasi *SimLive* | ROC-AUC *SimLive* |
|---|---:|---:|---:|---:|
| Model lama (`24` fitur, $\tau = 0{,}44$) | 83,25% | 0,9204 | 70,94% | 0,7894 |
| **Model baru (`43` fitur, $\tau = 0{,}48$)** | **89,31%** | **0,9395** | **87,93%** | **0,9395** |
| **Selisih peningkatan** | **+6,06 poin** | **+0,0191** | **+16,99 poin** | **+0,1501** |

![Perbandingan Generalisasi Sebelum vs Sesudah Perbaikan ML](komparasi_evolusi_lengkap.png)

Pada evaluasi sekunder `10-Fold StratifiedKFold` per citra unik (*ImageCV*, augmentasi tetap eksklusif di fold latih), model baru mencapai akurasi **88,62%** (ROC-AUC **0,9490**) untuk *Clean* dan **86,90%** untuk *SimLive*, dengan akurasi latih final pada 1.160 baris sampel sebesar **98,62%**.

### 4.2 Rincian 10 Lipatan `StratifiedGroupKFold` dan Estimator Dasar ML

Eksekusi validasi di `klasifikasi.ipynb` (`GroupCV Clean`, $\tau = 0{,}48$) menghasilkan rincian per lipatan dan kinerja masing-masing estimator dasar (pada ambang default $0{,}50$) berikut:

| Lipatan | Jumlah Citra Validasi | Akurasi *Clean* ($\tau = 0{,}48$) |
|---|---:|---:|
| Fold 1 | 31 | 93,55% |
| Fold 2 | 31 | 93,55% |
| Fold 3 | 31 | 77,42% |
| Fold 4 | 29 | 89,66% |
| Fold 5 | 25 | 92,00% |
| Fold 6 | 31 | 80,65% |
| Fold 7 | 25 | 88,00% |
| Fold 8 | 25 | 96,00% |
| Fold 9 | 31 | 83,87% |
| Fold 10 | 31 | 100,00% |
| **Agregat OOF (290 citra)** | **290** | **89,31%** |

| Estimator Dasar | Bobot Voting | Akurasi Clean (@0,50) | ROC-AUC Clean |
|---|---:|---:|---:|
| `SVM RBF (C=1.5)` | $2{,}0$ | **89,31%** | **0,9472** |
| `Gradient Boosting` | $1{,}5$ | 84,48% | 0,9167 |
| `Logistic Regression (C=0.5)` | $1{,}0$ | 83,45% | 0,9137 |
| `Extra Trees` | $2{,}0$ | 82,76% | 0,9132 |

### 4.3 Laporan Klasifikasi dan Matriks Konfusi *Classical ML* (*Clean* vs *SimLive*)

```text
=== GROUP CV CLEAN OOF (N = 290, THRESHOLD = 0.48) ===
              precision    recall  f1-score   support

  berantakan     0.8859    0.9041    0.8949       146
        rapi     0.9007    0.8819    0.8912       144

    accuracy                         0.8931       290
   macro avg     0.8933    0.8930    0.8931       290
weighted avg     0.8933    0.8931    0.8931       290
```

| Skenario Uji | Aktual `berantakan` (`0`) -> Pred `0` ($\text{TN}$) | Aktual `berantakan` (`0`) -> Pred `1` ($\text{FP}$) | Aktual `rapi` (`1`) -> Pred `0` ($\text{FN}$) | Aktual `rapi` (`1`) -> Pred `1` ($\text{TP}$) | Akurasi |
|---|---:|---:|---:|---:|---:|
| **GroupCV Clean** | 132 (90,41%) | 14 (9,59%) | 17 (11,81%) | 127 (88,19%) | **89,31%** |
| **GroupCV SimLive** | 134 (91,78%) | 12 (8,22%) | 23 (15,97%) | 121 (84,03%) | **87,93%** |

![Evaluasi Model Classical ML 43 Fitur](evaluasi_model_augmentasi.png)

Pada skenario *SimLive*, kelas `berantakan` memperoleh *precision* `0,8535` dan *recall* `0,9178` (hanya $12$ kasus `berantakan` yang keliru dianggap `rapi`), sedangkan kelas `rapi` memperoleh *precision* `0,9098`, *recall* `0,8403`, dan F1-score `0,8736`.

## 5. Uji Perbandingan Inferensi Langsung (ML vs DL)

Eksekusi Bagian 7 pada `klasifikasi.ipynb` membandingkan langsung keluaran probabilitas `rapi` dan waktu inferensi CPU antara *Classical ML* (`model_terbaik_penataan_sepatu.pkl`) dan *Deep Learning* (`model_dl_terbaik_penataan_sepatu.pt`) pada sampel uji *Clean* dan *SimLive*:

| Citra | Aktual | Kondisi | Prediksi ML ($P_{\text{rapi}}$) | Latensi ML | Prediksi DL ($P_{\text{rapi}}$) | Latensi DL |
|---|---|---|---|---:|---|---:|
| `24-003 Rapi 2.jpg` | `RAPI` | `Clean` | `RAPI` (`89,79%`) | `87 ms` | `RAPI` (`98,87%`) | `435 ms` |
| `24-003 Rapi 2.jpg` | `RAPI` | `SimLive_1280x720` | `RAPI` (`79,65%`) | `101 ms` | `RAPI` (`96,25%`) | `290 ms` |
| `24-003 Berantakan 2.jpg` | `BERANTAKAN` | `Clean` | `RAPI` (`53,98%` — keliru) | `70 ms` | `BERANTAKAN` (`0,89%`) | `266 ms` |
| `24-003 Berantakan 2.jpg` | `BERANTAKAN` | `SimLive_1280x720` | `BERANTAKAN` (`34,91%`) | `81 ms` | `BERANTAKAN` (`0,65%`) | `254 ms` |

Hasil tersebut memperlihatkan kompromi praktis kedua mesin di repositori: *Classical ML* berjalan sekitar $3 - 4\times$ lebih cepat pada CPU (`70–101 ms`), sedangkan *Deep Learning* (`ViT-Small`) jauh lebih tegas memisahkan kasus batas sulit (`0,89%` vs `53,98%` pada `24-003 Berantakan 2.jpg`) dengan latensi CPU sekitar `254–435 ms`.

## 6. Ringkasan Evolusi Eksperimen Sebelumnya (`main.ipynb`)

Sebelum pipeline bebas kebocoran (`train_pipeline.py` dan `train_dl_pipeline.py`), notebook eksplorasi `main.ipynb` mendokumentasikan evolusi rekayasa fitur awal pada 194 hingga 300 berkas menggunakan `10-Fold StratifiedKFold` standar (sebelum pemisahan grup NIM dan deduplikasi MD5):

1. *Baseline Grayscale* (194 citra, 8 fitur GLCM + histogram, KNN $k=5$): akurasi $76{,}83\%$, ROC-AUC $0{,}7700$.
2. Dataset warna RGB + GLCM (194 citra, 14 fitur, Gradient Boosting): akurasi $75{,}78\%$, ROC-AUC $0{,}8400$.
3. Penambahan CLAHE & tuning Gradient Boosting (194 citra): akurasi $79{,}89\%$, ROC-AUC $0{,}8800$.
4. Ekspansi dataset menjadi 300 berkas dengan optimasi ambang: akurasi $83{,}67\%$, ROC-AUC $0{,}9090$.
5. Penambahan fitur tepi dan kontur (24 fitur, SVM RBF): akurasi $87{,}67\%$, ROC-AUC $0{,}9284$.
6. Penambahan HOG + SIFT BoVW menjadi 48 fitur (`main.ipynb`): akurasi $91{,}67\%$ (hingga $92{,}67\%$ pada threshold $0{,}57$, ROC-AUC $0{,}9663$).
