# Modeling

Fase *Modeling* merumuskan arsitektur klasifikasi non-*neural network* berbasis **Regularized Weighted Soft Voting Ensemble** yang menggabungkan empat algoritma klasikal di dalam `train_pipeline.py`, disertai alasan regularisasi terhadap versi sebelumnya dan optimasi ambang keputusan.

## 1. Perbaikan Arsitektur dari Versi Sebelumnya

Pada eksperimen terdahulu (`24` fitur dan `main.ipynb`), penggunaan `ExtraTreesClassifier` tanpa batas kedalaman dan `SVC(C=10.0)` menghasilkan akurasi latih $100\%$, namun menyebabkan *overfitting* terhadap warna latar ruangan. Untuk meningkatkan generalisasi ke lingkungan baru dan umpan kamera langsung, seluruh estimator dasar di `train_pipeline.py` diregularisasi dan dipadukan dengan bobot *soft voting* terkalibrasi.

| Estimator Dasar | Kode Nama | Bobot ($w_m$) | Hiperparameter Regularisasi | Peran dalam Ansambel |
|---|---|---:|---|---|
| Support Vector Machine (RBF) | `svm` | $2{,}0$ | `kernel='rbf', C=1.5, gamma='scale', probability=True` | Pemisah batas non-linear utama pada ruang 43 fitur ternormalisasi |
| Extra Trees Classifier | `et` | $2{,}0$ | `n_estimators=200, max_depth=8, min_samples_leaf=3, max_features='sqrt'` | Penekan varians berbasis pemisahan acak dengan kedalaman pohon dibatasi |
| Gradient Boosting Classifier | `gb` | $1{,}5$ | `n_estimators=100, learning_rate=0.05, max_depth=3, min_samples_leaf=5, subsample=0.8` | Korektor kesalahan residual secara bertahap dengan *stochastic subsampling* |
| Logistic Regression | `lr` | $1{,}0$ | `C=0.5, max_iter=1000` | Penstabil batas linear dengan penalti $L_2$ |

## 2. Formulasi Matematis Keempat Estimator Dasar

### 2.1 Support Vector Machine dengan Kernel RBF (`svm`)

Setelah fitur distandardisasi menjadi $\mathbf{z} \in \mathbb{R}^{43}$, SVM kernel *Radial Basis Function* (RBF) memetakan sampel ke ruang berdimensi lebih tinggi menggunakan fungsi kemiripan Gaussian:

$$K(\mathbf{z}, \mathbf{z}_i) = \exp\!\left(-\gamma \|\mathbf{z} - \mathbf{z}_i\|_2^2\right), \qquad \gamma = \frac{1}{43 \cdot \operatorname{Var}(\mathbf{Z})}$$

Fungsi keputusan dual SVM memaksimumkan margin antar-kelas dengan parameter penalti $C = 1{,}5$ (lebih kecil daripada $C = 10{,}0$ pada versi lama agar toleran terhadap *noise* sampel batas):

$$f_{\text{SVM}}(\mathbf{z}) = \sum_{i \in \mathcal{SV}} \alpha_i y_i K(\mathbf{z}, \mathbf{z}_i) + b, \qquad 0 \le \alpha_i \le 1{,}5$$

Nilai $f_{\text{SVM}}(\mathbf{z})$ kemudian dikalibrasi menjadi probabilitas $P_{\text{SVM}}(y=1 \mid \mathbf{z})$ menggunakan *Platt scaling* (`probability=True`).

### 2.2 Extra Trees Classifier Terregularisasi (`et`)

*Extremely Randomized Trees* membangun $B = 200$ pohon keputusan menggunakan $\lfloor\sqrt{43}\rfloor = 6$ fitur kandidat per simpul dan memilih ambang pemisahan secara acak untuk setiap fitur kandidat. Kemurnian simpul diukur dengan indeks *Gini Impurity*:

$$G(t) = 1 - \sum_{c \in \{0, 1\}} p(c \mid t)^2$$

Pembatasan `max_depth=8` dan `min_samples_leaf=3` mencegah terbentuknya daun berisikan satu sampel tunggal yang menghafal pencahayaan foto tertentu.

### 2.3 Gradient Boosting Classifier (`gb`)

Gradient Boosting membangun model aditif $F_M(\mathbf{z})$ secara bertahap sebanyak $M = 100$ pohon dangkal (`max_depth=3`) dengan laju pembelajaran $\eta = 0{,}05$ dan subsampling $80\%$ baris latih per iterasi:

$$F_m(\mathbf{z}) = F_{m-1}(\mathbf{z}) + \eta \cdot h_m(\mathbf{z}), \qquad \eta = 0{,}05$$

dengan $h_m(\mathbf{z})$ adalah pohon regresi yang dilatih pada gradien negatif fungsi kerugian log-likelihood (*binary cross-entropy*):

$$\mathcal{L}(y, F) = -\left[y \log(\sigma(F)) + (1 - y)\log(1 - \sigma(F))\right], \qquad \sigma(F) = \frac{1}{1 + e^{-F}}$$

### 2.4 Logistic Regression (`lr`)

Regresi logistik memodelkan probabilitas kelas `rapi` sebagai fungsi sigmoid atas kombinasi linear fitur dengan regularisasi $L_2$ ($C = 0{,}5$, setara kekuatan penalti $\lambda = 1/C = 2{,}0$):

$$P_{\text{LR}}(y = 1 \mid \mathbf{z}) = \frac{1}{1 + \exp\!\left(-(\mathbf{w}^\top \mathbf{z} + b)\right)}, \qquad \min_{\mathbf{w}, b} \sum_{i=1}^{N} \mathcal{L}\!\left(y_i, \mathbf{w}^\top \mathbf{z}_i + b\right) + \frac{1}{2C}\|\mathbf{w}\|_2^2$$

## 3. Weighted Soft Voting Ensemble dan Penalaan Ambang Keputusan

Keempat model digabungkan menggunakan `VotingClassifier(voting='soft', weights=[2.0, 2.0, 1.5, 1.0])`. Probabilitas kelas `rapi` gabungan dihitung sebagai rata-rata tertimbang probabilitas dari masing-masing estimator:

$$P_{\text{ens}}(y = 1 \mid \mathbf{z}) = \frac{2{,}0\,P_{\text{SVM}} + 2{,}0\,P_{\text{ET}} + 1{,}5\,P_{\text{GB}} + 1{,}0\,P_{\text{LR}}}{2{,}0 + 2{,}0 + 1{,}5 + 1{,}0} = \frac{\sum_{m=1}^{4} w_m P_m(y = 1 \mid \mathbf{z})}{6{,}5}$$

Untuk menentukan batas keputusan akhir pada kondisi foto statis dan kamera *live* sekaligus, `train_pipeline.py` mengevaluasi 41 kandidat ambang $\tau \in [0{,}40,\; 0{,}60]$ (selang $0{,}005$) terhadap prediksi *out-of-fold* `10-Fold StratifiedGroupKFold`:

$$\tau^* = \arg\max_{\tau \in [0{,}40, 0{,}60]} \frac{1}{2}\left[\text{Acc}_{\text{Clean}}(\tau) + \text{Acc}_{\text{SimLive}}(\tau)\right] = 0{,}48$$

Dengan ambang $\tau^* = 0{,}48$, aturan keputusan akhir pada sistem produksi berbunyi:

$$\hat{y} = \begin{cases} 1 \; (\text{rapi}), & \text{jika } P_{\text{ens}}(y = 1 \mid \mathbf{z}) \ge 0{,}48 \\ 0 \; (\text{berantakan}), & \text{jika } P_{\text{ens}}(y = 1 \mid \mathbf{z}) < 0{,}48 \end{cases}$$

Seluruh objek terlatih (`final_model`, `final_scaler`, daftar 43 `fitur_cols`, `optimal_threshold`, serta metrik evaluasi) disatukan ke dalam bundel `model_terbaik_penataan_sepatu.pkl` berukuran **2.403.601 byte** ($\approx 2{,}40\text{ MB}$).
