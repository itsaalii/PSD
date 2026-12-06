# Evaluation

Tahap *Evaluation* menyajikan hasil pengujian seluruh 12 algoritma pada data uji independen (`N = 1.058` segmen) dan validasi silang 5 lipatan pada data latih (`N = 4.228` segmen), diikuti analisis mendalam terhadap model terpilih `Tuned KNN (k=4, distance)`.

## 1. Definisi Matematis Metrik Evaluasi

Dengan kelas positif `1` (`berisik`) dan kelas negatif `0` (`non-berisik`), empat komponen matriks konfusi terdiri dari *True Positive* ($\text{TP}$), *True Negative* ($\text{TN}$), *False Positive* ($\text{FP}$, alarm palsu), dan *False Negative* ($\text{FN}$, kebisingan terlewat). Metrik evaluasi dirumuskan sebagai berikut:

$$\text{Accuracy} = \frac{\text{TP} + \text{TN}}{\text{TP} + \text{TN} + \text{FP} + \text{FN}}$$

$$\text{Precision} = \frac{\text{TP}}{\text{TP} + \text{FP}}, \qquad \text{Recall (TPR)} = \frac{\text{TP}}{\text{TP} + \text{FN}}$$

$$\text{F1-Score} = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}, \qquad \text{FPR} = \frac{\text{FP}}{\text{FP} + \text{TN}}$$

Untuk mengukur ketahanan pemisahan probabilitas di seluruh ambang keputusan $\tau \in [0, 1]$, digunakan luas di bawah kurva ROC (*Receiver Operating Characteristic - Area Under Curve*):

$$\text{ROC-AUC} = \int_0^1 \text{TPR}\!\left(\text{FPR}^{-1}(u)\right)\,du$$

Sementara itu, konsistensi pada data latih diukur menggunakan 5-Fold Cross Validation dengan rata-rata $\mu_{\text{CV}}$ dan simpangan baku $\sigma_{\text{CV}}$:

$$\mu_{\text{CV}} = \frac{1}{5} \sum_{k=1}^{5} s_k, \qquad \sigma_{\text{CV}} = \sqrt{\frac{1}{5} \sum_{k=1}^{5} (s_k - \mu_{\text{CV}})^2}$$

## 2. Benchmark 12 Algoritma Klasifikasi

Tabel berikut disusun persis berdasarkan output eksekusi `train.ipynb` pada 1.058 sampel uji dan `cross_val_score(..., cv=5)` pada 4.228 sampel latih:

| Peringkat | Algoritma | Accuracy (Test) | F1-Score (`berisik`) | Precision (`berisik`) | Recall (`berisik`) | CV 5-Fold Mean |
|---:|---|---:|---:|---:|---:|---:|
| 1 | `Tuned KNN (k=4, distance)` | **97,64%** | **97,53%** | **98,60%** | 96,48% | **97,52%** |
| 2 | `Baseline KNN (k=5, uniform)` | 97,45% | 97,32% | 98,59% | 96,09% | 97,40% |
| 3 | `MLP (Neural Network)` | 96,98% | 96,86% | 97,05% | **96,67%** | 96,78% |
| 4 | `Extra Trees` | 96,69% | 96,55% | 97,22% | 95,89% | 97,02% |
| 5 | `Random Forest` | 95,27% | 95,12% | 94,93% | 95,30% | 96,17% |
| 6 | `Decision Tree` | 93,57% | 93,33% | 93,52% | 93,15% | 92,72% |
| 7 | `Support Vector Machine (RBF)` | 93,38% | 93,01% | 94,91% | 91,19% | 94,13% |
| 8 | `Gradient Boosting` | 91,49% | 91,30% | 90,25% | 92,37% | 93,14% |
| 9 | `AdaBoost` | 85,35% | 85,14% | 83,46% | 86,89% | 84,74% |
| 10 | `Support Vector Machine (Linear)` | 83,27% | 83,41% | 80,04% | 87,08% | 84,58% |
| 11 | `Logistic Regression` | 82,80% | 82,67% | 80,52% | 84,93% | 84,22% |
| 12 | `Gaussian Naive Bayes` | 81,19% | 80,66% | 80,12% | 81,21% | 82,10% |

Tiga temuan utama muncul dari perbandingan tersebut:
1. Kedua varian KNN menempati peringkat teratas di seluruh metrik akurasi uji dan presisi, dan pembobotan jarak pada $K=4$ menaikkan akurasi uji dari $97{,}45\%$ menjadi $97{,}64\%$ serta menaikkan *recall* kelas `berisik` dari $96{,}09\%$ menjadi $96{,}48\%$.
2. Model non-linear lain (`MLP` dan `Extra Trees`) juga melampaui $96{,}6\%$ dengan CV $\ge 96{,}7\%$, menandakan ke-16 fitur PSD memang menyimpan sinyal pembeda yang kuat.
3. Tiga model linear/asumsi independensi (`SVM Linear`, `Logistic Regression`, dan `Gaussian Naive Bayes`) tertinggal jauh pada rentang $81{,}19\% - 83{,}27\%$, yang menegaskan bahwa batas pemisah antara kondisi berisik dan non-berisik di ruang akustik 16 dimensi tidak bersifat linear.

## 3. Laporan Klasifikasi dan Matriks Konfusi WKNN ($K=4$)

Hasil evaluasi rinci model `Tuned KNN (k=4, distance)` pada 1.058 sampel uji adalah sebagai berikut:

```text
                 precision    recall  f1-score   support

non-berisik (0)     0.9677    0.9872    0.9774       547
    berisik (1)     0.9860    0.9648    0.9753       511

       accuracy                         0.9764      1058
      macro avg     0.9769    0.9760    0.9763      1058
   weighted avg     0.9766    0.9764    0.9764      1058
```

Matriks konfusi 2 $\times$ 2 pada himpunan uji:

| Aktual \ Prediksi | Prediksi `non-berisik` (`0`) | Prediksi `berisik` (`1`) | Total Aktual |
|---|---:|---:|---:|
| **Aktual `non-berisik` (`0`)** | **540** ($\text{TN}$) | **7** ($\text{FP}$) | 547 |
| **Aktual `berisik` (`1`)** | **18** ($\text{FN}$) | **493** ($\text{TP}$) | 511 |
| **Total Prediksi** | 558 | 500 | **1.058** |

Dari 1.058 segmen uji, sebanyak **1.033 segmen diprediksi tepat** (akurasi **97,64%**). Dari sisi keandalan operasional di laboratorium:
- **Tingkat alarm palsu ($\text{FPR}$) hanya 1,28%**: dari 547 segmen ruangan tenang, 540 segmen teridentifikasi benar sebagai `non-berisik` (*recall* 98,72%) dan hanya 7 segmen yang keliru masuk kategori `berisik`. Nilai ini menghasilkan presisi kelas `berisik` sebesar **98,60%** ($\frac{493}{493 + 7}$).
- **Kejadian bising terlewat ($\text{FNR}$) sebesar 3,52%**: sebanyak 18 dari 511 segmen `berisik` terklasifikasi sebagai `non-berisik`, umumnya terjadi pada segmen dengan tingkat energi ambang yang mendekati suara latar normal.
- **Skor ROC-AUC mencapai 0,9915** (`0,991544`), menunjukkan pemisahan probabilitas yang tinggi antara kedua kelas di berbagai nilai ambang klasifikasi.

## 4. Stabilitas Validasi Silang (5-Fold CV)

Pengujian ulang 5-Fold Cross Validation terhadap `Tuned KNN (k=4, distance)` pada 4.228 segmen latih menghasilkan rincian skor per lipatan:

| Lipatan (*Fold*) | Akurasi Validasi |
|---|---:|
| Fold 1 | 97,99% |
| Fold 2 | 97,40% |
| Fold 3 | 97,52% |
| Fold 4 | 97,51% |
| Fold 5 | 97,16% |
| **Rata-rata ($\mu_{\text{CV}}$)** | **97,52%** |
| **Simpangan baku ($\sigma_{\text{CV}}$)** | **0,27%** |

Selisih antara rata-rata validasi silang ($97{,}52\%$) dan akurasi data uji ($97{,}64\%$) hanya $0{,}12$ poin persentase dengan simpangan baku $0{,}27\%$, yang menunjukkan model tidak mengalami *overfitting* pada data latih.

## 5. Catatan Evaluasi Komputasi dan Perbandingan Ruang Fitur

Dalam catatan kesimpulan `train.ipynb`, eksperimen pembatasan dimensi pada 16 fitur PSD esensial dilaporkan lebih stabil dibandingkan penambahan fitur statistik acak yang justru menurunkan akurasi akibat *curse of dimensionality* (kutukan dimensi pada algoritma berbasis jarak seperti KNN). Selain itu, waktu komputasi prediksi model di lingkungan notebook dilaporkan kurang dari $0{,}005\text{ detik}$ per jendela 4 detik, sedangkan pada API produksi FastAPI (`backend/app/main.py` dan `predictor.py`), latensi aktual setiap permintaan (mencakup dekode audio, ekstraksi 16 fitur `librosa`, penskalaan, dan inferensi WKNN) diukur secara dinamis melalui `latency_ms` dan header HTTP `X-Process-Time-Ms`.
