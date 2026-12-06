# Modeling

Fase *Modeling* membandingkan 12 algoritma klasifikasi *Machine Learning* pada fitur 16 dimensi hasil penskalaan `RobustScaler`, kemudian merumuskan algoritma terpilih yaitu **Weighted K-Nearest Neighbors (WKNN)** dengan $K=4$ dan pembobotan jarak terbalik.

## 1. Desain Eksperimen 12 Model

Di dalam `train.ipynb`, seluruh algoritma dilatih pada himpunan latih yang sama (`X_train_scaled`, 4.228 segmen) dan dievaluasi pada himpunan uji independen yang sama (`X_test_scaled`, 1.058 segmen) serta melalui `cross_val_score(..., cv=5, scoring='accuracy')`. Kedua belas model tersebut mewakili enam keluarga metode klasifikasi:

| No | Nama Model di `train.ipynb` | Paradigma | Konfigurasi Parameter |
|---:|---|---|---|
| 1 | `Tuned KNN (k=4, distance)` | Berbasis instans | `n_neighbors=4, weights='distance', metric='euclidean'` |
| 2 | `Baseline KNN (k=5, uniform)` | Berbasis instans | `n_neighbors=5, weights='uniform'` |
| 3 | `MLP (Neural Network)` | Jaringan saraf | `hidden_layer_sizes=(64, 32), max_iter=500, random_state=42` |
| 4 | `Extra Trees` | Ansambel pohon acak | `n_estimators=100, random_state=42` |
| 5 | `Random Forest` | Ansambel *bagging* | `n_estimators=100, random_state=42` |
| 6 | `Decision Tree` | Pohon tunggal | Parameter default scikit-learn (`random_state=42`) |
| 7 | `Support Vector Machine (RBF)` | Mesin kernel non-linear | `kernel='rbf', probability=True, random_state=42` |
| 8 | `Gradient Boosting` | Ansambel *boosting* | Parameter default (`random_state=42`) |
| 9 | `AdaBoost` | *Adaptive boosting* | Parameter default (`random_state=42`) |
| 10 | `Support Vector Machine (Linear)` | Margin linear | `kernel='linear', probability=True, random_state=42` |
| 11 | `Logistic Regression` | Model linear probabilistik | `max_iter=1000, random_state=42` |
| 12 | `Gaussian Naive Bayes` | Probabilistik Bayesian | Parameter default `GaussianNB()` |

## 2. Formulasi Matematis Weighted K-Nearest Neighbors (WKNN)

WKNN termasuk kelompok metode non-parametrik berbasis instans (*lazy learner*). Alih-alih membentuk batas hyperplane tunggal saat pelatihan, model menyimpan seluruh $4.228$ titik data latih yang telah dinormalisasi ke dalam ruang vektor berdimensi 16 ($\mathbf{x}_i \in \mathbb{R}^{16}$).

### 2.1 Metrik Jarak Euclidean

Ketika vektor segmen uji baru $\mathbf{x} = (x_1, x_2, \dots, x_{16})^\top$ masuk, jarak geometris terhadap setiap titik latih $\mathbf{x}_i = (x_{i,1}, x_{i,2}, \dots, x_{i,16})^\top$ dihitung menggunakan jarak Minkowski orde $p=2$ (jarak Euclidean):

$$d(\mathbf{x}, \mathbf{x}_i) = \|\mathbf{x} - \mathbf{x}_i\|_2 = \sqrt{\sum_{j=1}^{16} (x_j - x_{i,j})^2}$$

Dari seluruh $4.228$ titik latih, dipilih himpunan $\mathcal{N}_K(\mathbf{x})$ yang berisi $K=4$ tetangga dengan nilai $d(\mathbf{x}, \mathbf{x}_i)$ terkecil.

### 2.2 Pembobotan Jarak Terbalik (Inverse Distance Weighting)

Pada KNN standar (`weights='uniform'`), setiap tetangga di dalam $\mathcal{N}_K(\mathbf{x})$ mendapat suara sama besar bernilai $1$, sehingga tetangga yang berada lebih jauh di tepi klaster memiliki pengaruh setara dengan tetangga yang sangat rapat di dekat $\mathbf{x}$. Pada WKNN (`weights='distance'`), setiap tetangga $i \in \mathcal{N}_K(\mathbf{x})$ diberi bobot berbanding terbalik dengan jaraknya:

$$w_i(\mathbf{x}) = \begin{cases} \dfrac{1}{d(\mathbf{x}, \mathbf{x}_i)}, & \text{jika } d(\mathbf{x}, \mathbf{x}_i) > 0 \\ +\infty, & \text{jika } d(\mathbf{x}, \mathbf{x}_i) = 0 \end{cases}$$

Jika terdapat titik latih yang jaraknya tepat nol terhadap $\mathbf{x}$, kelas titik tersebut langsung terpilih dengan probabilitas $1{,}0$. Untuk kasus umum $d(\mathbf{x}, \mathbf{x}_i) > 0$, estimasi probabilitas posterior kelas $c \in \{0, 1\}$ adalah rasio akumulasi bobot kelas $c$ terhadap total bobot $K$ tetangga:

$$P(y = c \mid \mathbf{x}) = \frac{\sum_{i \in \mathcal{N}_K(\mathbf{x})} w_i(\mathbf{x}) \, \mathbb{I}(y_i = c)}{\sum_{i \in \mathcal{N}_K(\mathbf{x})} w_i(\mathbf{x})}$$

dengan $\mathbb{I}(y_i = c)$ bernilai $1$ bila $y_i = c$ dan $0$ selainnya. Label akhir ditentukan melalui aturan maksimum probabilitas terboboti:

$$\hat{y} = \arg\max_{c \in \{0, 1\}} P(y = c \mid \mathbf{x})$$

## 3. Penalaan Hiperparameter: Pemilihan $K=4$ dan Penanganan Seri (Tie)

Pada klasifikasi biner dengan pembobotan seragam, nilai $K$ genap sering dihindari karena dua suara kelas `0` dan dua suara kelas `1` menghasilkan hasil imbang. Namun pada WKNN, bobot $w_i = 1 / d(\mathbf{x}, \mathbf{x}_i)$ berasal dari jarak bilangan riil kontinu di ruang $\mathbb{R}^{16}$. Karena peluang dua pasangan tetangga memiliki jumlah invers jarak riil yang persis sama bernilai mendekati nol:

$$P\left(\sum_{i \in \mathcal{N}_4, \, y_i=0} \frac{1}{d(\mathbf{x}, \mathbf{x}_i)} = \sum_{i \in \mathcal{N}_4, \, y_i=1} \frac{1}{d(\mathbf{x}, \mathbf{x}_i)}\right) = 0$$

nilai $K=4$ tetap menghasilkan keputusan tegas sekaligus menjaga ketajaman lokalisasi batas keputusan. Nilai $K=1$ terlalu peka terhadap satu pencilan (*outlier*), sedangkan $K$ yang terlalu besar cenderung mengaburkan batas antara suara berisik bervolume sedang dan suara ruangan tenang.

## 4. Ringkasan Matematis Model Pembanding Utama

Sebagai pembanding perilaku ruang keputusan, model lain dalam benchmark memisahkan fitur dengan mekanisme berbeda:

- **Model Linear (*Logistic Regression* & *Linear SVM*)**: memetakan kombinasi linear $\mathbf{w}^\top \mathbf{x} + b$ melalui fungsi sigmoid $\sigma(z) = \frac{1}{1 + e^{-z}}$ atau hyperplane bermargin maksimal. Karena distribusi kelas `berisik` dan `non-berisik` di ruang 16 fitur PSD membentuk klaster non-linear, kinerja batas linear tertahan di kisaran $82{,}80\% - 83{,}27\%$.
- **Support Vector Machine (Kernel RBF)**: memproyeksikan fitur ke ruang dimensi lebih tinggi melalui kernel Gaussian $K(\mathbf{x}, \mathbf{x}_i) = \exp(-\gamma \|\mathbf{x} - \mathbf{x}_i\|_2^2)$, sehingga akurasi meningkat dari $83{,}27\%$ (Linear) menjadi $93{,}38\%$ (RBF).
- **Model Berbasis Pohon (*Decision Tree*, *Random Forest*, *Extra Trees*)**: mempartisi ruang fitur secara ortogonal per sumbu dengan meminimalkan *Gini Impurity*:
  $$G(t) = 1 - \sum_{c \in \{0, 1\}} p(c \mid t)^2$$
  Pendekatan ansambel pohon mencapai akurasi $95{,}27\% - 96{,}69\%$, masih sedikit di bawah WKNN ($97{,}64\%$) yang langsung memanfaatkan jarak Euclidean kontinu antarsampel.

## 5. Penyimpanan Artefak Model

Setelah eksperimen di `train.ipynb`, objek `chosen_model` (`Tuned KNN (k=4, distance)`) diserialisasi menggunakan `joblib.dump`:

```python
joblib.dump(chosen_model, "model_k_nearest_neighbors_knn.pkl")
joblib.dump(scaler, "scaler_audio.pkl")
```

Berkas `model_k_nearest_neighbors_knn.pkl` memiliki ukuran **575.812 byte** ($\approx 575{,}8\text{ KB}$) dan menyimpan struktur pencarian tetangga beserta 4.228 vektor fitur latih siap muat oleh skrip terminal maupun server FastAPI.
