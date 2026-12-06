# Evaluation

Tahap *Evaluation* mengukur kinerja model ensemble 43 fitur menggunakan protokol `10-Fold StratifiedGroupKFold` pada **290 citra unik** (`164` grup lingkungan) tanpa kebocoran data, serta membandingkannya terhadap model versi sebelumnya (`24` fitur) pada kondisi citra asli (*Clean*) dan simulasi kamera *live* (*SimLive*).

## 1. Definisi Matematis Metrik Evaluasi

Dengan kelas positif `1` (`rapi`) dan kelas negatif `0` (`berantakan`), evaluasi dihitung dari prediksi *out-of-fold* (OOF) pada seluruh 290 citra unik:

$$\text{Accuracy} = \frac{\text{TP} + \text{TN}}{\text{TP} + \text{TN} + \text{FP} + \text{FN}}$$

$$\text{Precision}_c = \frac{\text{TP}_c}{\text{TP}_c + \text{FP}_c}, \qquad \text{Recall}_c = \frac{\text{TP}_c}{\text{TP}_c + \text{FN}_c}, \qquad \text{F1}_c = \frac{2 \cdot \text{Precision}_c \cdot \text{Recall}_c}{\text{Precision}_c + \text{Recall}_c}$$

$$\text{ROC-AUC} = \int_0^1 \text{TPR}\!\left(\text{FPR}^{-1}(u)\right)\,du$$

## 2. Perbandingan Model Lama vs Model Baru (Bebas Kebocoran)

Ketika dievaluasi dengan protokol yang sama (`10-Fold StratifiedGroupKFold`), penggantian 24 fitur lama (yang bergantung pada warna RGB global dan penskalaan citra $512 \times 512$ tanpa *center-crop*) menjadi 43 fitur *domain-invariant* memberikan lonjakan generalisasi, khususnya pada simulasi kamera $16:9$ (*SimLive*):

| Konfigurasi Model | Akurasi *Clean* | ROC-AUC *Clean* | Akurasi *SimLive* | ROC-AUC *SimLive* |
|---|---:|---:|---:|---:|
| Model lama (`24` fitur, $\tau = 0{,}44$) | 83,25% | 0,9204 | 70,94% | 0,7894 |
| **Model baru (`43` fitur, $\tau = 0{,}48$)** | **89,31%** | **0,9395** | **87,93%** | **0,9395** |
| **Selisih peningkatan** | **+6,06 poin** | **+0,0191** | **+16,99 poin** | **+0,1501** |

Pada model lama, kesenjangan antara evaluasi *Clean* ($83{,}25\%$) dan *SimLive* ($70{,}94\%$) mencapai $12{,}31$ poin persentase karena distorsi aspek rasio dan pergeseran pencahayaan kamera. Pada pipeline baru, selisih antara *Clean* dan *SimLive* menyempit menjadi hanya $1{,}38$ poin persentase ($89{,}31\%$ vs $87{,}93\%$) dengan ROC-AUC identik sebesar **0,9395**.

Sementara itu, pada evaluasi sekunder `10-Fold StratifiedKFold` per citra unik (augmentasi tetap hanya di dalam fold latih), model baru mencapai akurasi **88,62%** (ROC-AUC **0,9490**) untuk *Clean* dan **86,90%** untuk *SimLive*, serta akurasi pelatihan final pada 1.160 sampel teraugmentasi sebesar **98,62%**.

## 3. Rincian 10 Lipatan `StratifiedGroupKFold` dan Kinerja Estimator Dasar

Eksekusi verifikasi pada `klasifikasi.ipynb` (`GroupCV Clean`, $\tau = 0{,}48$) menghasilkan akurasi per lipatan berikut:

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

Perbandingan kinerja masing-masing estimator dasar penyusun ansambel pada *out-of-fold* `GroupCV Clean` (ambang default $0{,}50$):

| Estimator Dasar | Bobot Voting | Akurasi Clean (@0,50) | ROC-AUC Clean |
|---|---:|---:|---:|
| `SVM RBF (C=1.5)` | $2{,}0$ | **89,31%** | **0,9472** |
| `Gradient Boosting` | $1{,}5$ | 84,48% | 0,9167 |
| `Logistic Regression (C=0.5)` | $1{,}0$ | 83,45% | 0,9137 |
| `Extra Trees` | $2{,}0$ | 82,76% | 0,9132 |

## 4. Laporan Klasifikasi dan Matriks Konfusi (Clean vs SimLive)

Berikut hasil laporan klasifikasi resmi *out-of-fold* pada 290 citra unik ($\tau = 0{,}48$):

```text
=== GROUP CV CLEAN OOF (N = 290, THRESHOLD = 0.48) ===
              precision    recall  f1-score   support

  berantakan     0.8859    0.9041    0.8949       146
        rapi     0.9007    0.8819    0.8912       144

    accuracy                         0.8931       290
   macro avg     0.8933    0.8930    0.8931       290
weighted avg     0.8933    0.8931    0.8931       290
```

Berdasarkan nilai `support` dan `recall` di atas, jumlah prediksi pada matriks konfusi *Clean* dan *SimLive* adalah sebagai berikut:

| Skenario Uji | Aktual `berantakan` (`0`) -> Pred `0` ($\text{TN}$) | Aktual `berantakan` (`0`) -> Pred `1` ($\text{FP}$) | Aktual `rapi` (`1`) -> Pred `0` ($\text{FN}$) | Aktual `rapi` (`1`) -> Pred `1` ($\text{TP}$) | Akurasi |
|---|---:|---:|---:|---:|---:|
| **GroupCV Clean** | 132 (90,41%) | 14 (9,59%) | 17 (11,81%) | 127 (88,19%) | **89,31%** |
| **GroupCV SimLive** | 134 (91,78%) | 12 (8,22%) | 23 (15,97%) | 121 (84,03%) | **87,93%** |

Pada skenario simulasi kamera *live* (*SimLive*), kelas `berantakan` memperoleh *precision* `0,8535` dan *recall* `0,9178` (hanya $12$ kasus `berantakan` yang keliru dianggap `rapi`), sementara kelas `rapi` memperoleh *precision* `0,9098`, *recall* `0,8403`, dan F1-score `0,8736`. Tingginya *recall* kelas `berantakan` memastikan kondisi sepatu berserakan pada kamera langsung hampir selalu terdeteksi oleh sistem peringatan.

## 5. Ringkasan Evolusi Eksperimen Sebelumnya (`main.ipynb`)

Sebelum pipeline bebas kebocoran (`train_pipeline.py`), notebook eksplorasi `main.ipynb` mendokumentasikan evolusi rekayasa fitur awal pada 194 hingga 300 berkas foto menggunakan `10-Fold StratifiedKFold` standar (sebelum pemisahan grup NIM dan deduplikasi MD5):

1. *Baseline Grayscale* (194 citra, 8 fitur GLCM + histogram, KNN $k=5$): akurasi $76{,}83\%$, ROC-AUC $0{,}7700$.
2. Dataset warna RGB + GLCM (194 citra, 14 fitur, Gradient Boosting): akurasi $75{,}78\%$, ROC-AUC $0{,}8400$.
3. Penambahan CLAHE & tuning Gradient Boosting (194 citra): akurasi $79{,}89\%$, ROC-AUC $0{,}8800$.
4. Ekspansi dataset menjadi 300 berkas dengan optimasi ambang: akurasi $83{,}67\%$, ROC-AUC $0{,}9090$.
5. Penambahan fitur tepi dan kontur (24 fitur, SVM RBF): akurasi $87{,}67\%$, ROC-AUC $0{,}9284$.
6. Penambahan HOG + SIFT BoVW menjadi 48 fitur (`main.ipynb`): akurasi $91{,}67\%$ (hingga $92{,}67\%$ pada threshold $0{,}57$, ROC-AUC $0{,}9663$).

Eksperimen di `main.ipynb` tersebut menjadi landasan pemilihan fitur HOG dan SIFT sebelum akhirnya fitur RGB global yang bias ruangan dibuang dan dievaluasi secara ketat dengan `StratifiedGroupKFold` di `train_pipeline.py`.
