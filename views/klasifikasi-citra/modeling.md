# Modeling

Fase *Modeling* merumuskan tiga komponen kecerdasan utama di dalam repositori `image-classification-realtime`: (1) **Engine Classical ML** berbasis *Regularized Weighted Soft Voting Ensemble* pada 43 fitur *domain-invariant* (`train_pipeline.py`), (2) **Engine Deep Learning** berbasis *Vision Transformer* (`ViT-Small`) + *Regularized MLP Head* + *2-View Flip TTA* (`train_dl_pipeline.py` & `dl_model_utils.py`), serta (3) **Gerbang Deteksi Manusia YOLO** (`human_presence_gate.py`) untuk pengawasan *real-time* bebas *false trigger*.

## 1. Engine Classical ML (`train_pipeline.py`)

Pada eksperimen awal (`24` fitur dan `main.ipynb`), penggunaan `ExtraTreesClassifier` tanpa batas kedalaman dan `SVC(C=10.0)` menghasilkan akurasi latih $100\%$, tetapi *overfitting* terhadap warna latar ruangan. Untuk menjaga kemampuan generalisasi tanpa *neural network*, seluruh estimator dasar di `train_pipeline.py` diregularisasi dan digabungkan dengan *soft voting* berbobot:

| Estimator Dasar | Kode Nama | Bobot ($w_m$) | Hiperparameter Regularisasi | Peran dalam Ansambel |
|---|---|---:|---|---|
| Support Vector Machine (RBF) | `svm` | $2{,}0$ | `kernel='rbf', C=1.5, gamma='scale', probability=True` | Pemisah batas non-linear utama pada ruang 43 fitur ternormalisasi |
| Extra Trees Classifier | `et` | $2{,}0$ | `n_estimators=200, max_depth=8, min_samples_leaf=3, max_features='sqrt'` | Penekan varians berbasis pemisahan acak dengan kedalaman terbatas |
| Gradient Boosting Classifier | `gb` | $1{,}5$ | `n_estimators=100, learning_rate=0.05, max_depth=3, min_samples_leaf=5, subsample=0.8` | Korektor kesalahan residual bertahap dengan *stochastic subsampling* |
| Logistic Regression | `lr` | $1{,}0$ | `C=0.5, max_iter=1000` | Penstabil batas linear dengan penalti $L_2$ |

### 1.1 Formulasi Estimator Dasar

1. **SVM Kernel RBF (`svm`)**:
   Dengan vektor ternormalisasi $\mathbf{z} \in \mathbb{R}^{43}$ dan parameter penalti $C = 1{,}5$:

$$K(\mathbf{z}, \mathbf{z}_i) = \exp\!\left(-\gamma \|\mathbf{z} - \mathbf{z}_i\|_2^2\right), \qquad \gamma = \frac{1}{43 \cdot \operatorname{Var}(\mathbf{Z})}$$

$$f_{\text{SVM}}(\mathbf{z}) = \sum_{i \in \mathcal{SV}} \alpha_i y_i K(\mathbf{z}, \mathbf{z}_i) + b, \qquad 0 \le \alpha_i \le 1{,}5$$

   Skor $f_{\text{SVM}}(\mathbf{z})$ dikalibrasi menjadi $P_{\text{SVM}}(y=1 \mid \mathbf{z})$ melalui *Platt scaling* (`probability=True`).

2. **Extra Trees Classifier (`et`)**:
   Membangun $B = 200$ pohon acak menggunakan $\lfloor\sqrt{43}\rfloor = 6$ fitur kandidat per simpul dengan kriteria *Gini Impurity*:

$$G(t) = 1 - \sum_{c \in \{0, 1\}} p(c \mid t)^2$$

3. **Gradient Boosting Classifier (`gb`)**:
   Model aditif $M = 100$ pohon regresi dangkal (`max_depth=3`, `subsample=0.8`) pada gradien negatif *binary cross-entropy*:

$$F_m(\mathbf{z}) = F_{m-1}(\mathbf{z}) + 0{,}05 \cdot h_m(\mathbf{z}), \qquad \mathcal{L}(y, F) = -\left[y \log(\sigma(F)) + (1 - y)\log(1 - \sigma(F))\right]$$

4. **Logistic Regression (`lr`)**:
   Regresi logistik dengan regularisasi $L_2$ ($C = 0{,}5$, setara $\lambda = 2{,}0$):

$$P_{\text{LR}}(y = 1 \mid \mathbf{z}) = \frac{1}{1 + \exp\!\left(-(\mathbf{w}^\top \mathbf{z} + b)\right)}, \qquad \min_{\mathbf{w}, b} \sum_{i=1}^{N} \mathcal{L}\!\left(y_i, \mathbf{w}^\top \mathbf{z}_i + b\right) + \frac{1}{2C}\|\mathbf{w}\|_2^2$$

### 1.2 Weighted Soft Voting dan Ambang Keputusan ($\tau_{\text{ML}} = 0{,}48$)

Probabilitas gabungan dari keempat model dihitung sebagai rata-rata tertimbang:

$$P_{\text{ML}}(y = 1 \mid \mathbf{z}) = \frac{2{,}0\,P_{\text{SVM}} + 2{,}0\,P_{\text{ET}} + 1{,}5\,P_{\text{GB}} + 1{,}0\,P_{\text{LR}}}{6{,}5}$$

Melalui pencarian 41 kandidat ambang $\tau \in [0{,}40,\; 0{,}60]$ (selang $0{,}005$) terhadap prediksi *out-of-fold* `10-Fold StratifiedGroupKFold`, diperoleh ambang seimbang:

$$\tau^*_{\text{ML}} = \arg\max_{\tau \in [0{,}40, 0{,}60]} \frac{1}{2}\left[\text{Acc}_{\text{Clean}}(\tau) + \text{Acc}_{\text{SimLive}}(\tau)\right] = 0{,}48$$

Bundel model akhir (`final_model`, `final_scaler`, `fitur_cols`, `optimal_threshold`, dan metrik) disimpan ke `model_terbaik_penataan_sepatu.pkl` (dan salinannya `model_augmented_penataan_sepatu.pkl`) berukuran **2.403.601 byte** ($\approx 2{,}40\text{ MB}$).

---

## 2. Engine Deep Learning (`train_dl_pipeline.py` & `dl_model_utils.py`)

Untuk menangkap struktur global susunan sepatu yang sulit diwakili oleh statistik lokal *hand-crafted*, `train_dl_pipeline.py` membandingkan **9 arsitektur Deep Learning**:
- **Baseline *From Scratch***: `CustomCNN` (4 blok `Conv2d(3->16->32->64->128)` + `BatchNorm2d` + `ReLU` + `MaxPool2d` + `AdaptiveAvgPool2d(1)`, diikuti `Linear(128->48->1)` pada masukan $80 \times 80$, dilatih 10 epoch per fold dengan `AdamW` `lr=2e-3`).
- **8 *Pretrained Backbones* (`timm`, `num_classes=0`)**: `MobileNetV3-Large` ($1280\text{D}$), `EfficientNet-B0` ($1280\text{D}$), `ResNet-50` ($2048\text{D}$), `DenseNet-121` ($1024\text{D}$), `ConvNeXt-Tiny` ($768\text{D}$), `Swin-Tiny` ($768\text{D}$), `ViT-Small` ($384\text{D}$), dan `DINOv2-Small` ($384\text{D}$).

### 2.1 Arsitektur Terpilih: `ViT-Small (IN-21k)` + Regularized `MLPClassifierHead`

Berdasarkan hasil benchmark `10-Fold StratifiedGroupKFold`, arsitektur terpilih adalah **`vit_small_patch16_224.augreg_in21k_ft_in1k`** (*Pure Vision Transformer* dengan mekanisme *global self-attention* antar-patch $16 \times 16$, menghasilkan $14 \times 14 = 196$ patch spasial pada citra $224 \times 224$ dan vektor `[CLS]` berdimensi $d = 384$).

Di atas representasi embedding ternormalisasi $L_2$ ($\hat{\mathbf{e}} \in \mathbb{R}^{384}$), dipasang kepala klasifikasi terregularisasi `MLPClassifierHead`:

```text
Input 224x224 (Center-Crop 1:1) -> ViT-Small Backbone -> Embedding e (384D)
  │
  ▼
L2-Norm(384) -> LayerNorm(384) -> Dropout(0,45) -> Linear(384 -> 256) -> GELU
  │
  ▼
LayerNorm(256) -> Dropout(0,315) -> Linear(256 -> 1) -> Sigmoid -> P(rapi)
```

### 2.2 Strategi Pelatihan, Regularisasi, dan Label Smoothing

Untuk mencegah *overfitting* pada dataset berukuran 290 citra unik, `train_mlp_head` di `train_dl_pipeline.py` membekukan bobot *backbone* terlatih dan melatih `MLPClassifierHead` saja menggunakan:
- **Optimizer**: `AdamW` dengan `lr = 1e-3` dan `weight_decay = 1e-2`, ukuran batch `128`, selama `35` epoch per fold.
- **Penjadwal Laju Belajar**: `CosineAnnealingLR(T_max = 35)`:

$$\eta_t = \frac{1}{2}\eta_0 \left(1 + \cos\!\left(\frac{\pi t}{T_{\max}}\right)\right)$$

- **Fungsi Kerugian dengan *Label Smoothing***: `BCEWithLogitsLoss` menggunakan target terhalus $\tilde{y} = 0{,}95\,y + 0{,}025$ (sehingga target `0` menjadi `0,025` dan target `1` menjadi `0,975`), yang membatasi keyakinan logit berlebih:

$$\mathcal{L}_{\text{smooth}} = -\left[\tilde{y}\log(\sigma(z)) + (1 - \tilde{y})\log(1 - \sigma(z))\right]$$

### 2.3 Inferensi *2-View Horizontal Flip TTA* dan Ambang $\tau_{\text{DL}} = 0{,}55$

Pada saat validasi dan produksi (`predict_dl_bgr`), probabilitas kelas `rapi` dihitung sebagai rata-rata dari citra persegi asli dan versi pencerminan horizontalnya (*2-View Horizontal Flip Test-Time Augmentation*):

$$P_{\text{DL}}(y = 1 \mid I) = \frac{1}{2}\left[\sigma\!\left(h(\hat{\mathbf{e}}_{\text{orig}})\right) + \sigma\!\left(h(\hat{\mathbf{e}}_{\text{flip}})\right)\right]$$

Selain skor prediksi, sistem juga menghitung metrik konsistensi TTA (`tta_consistency` $= 1 - |P_{\text{orig}} - P_{\text{flip}}|$). Penalaan ambang seimbang pada rentang $[0{,}40,\; 0{,}60]$ menghasilkan ambang optimal $\tau^*_{\text{DL}} = 0{,}55$:

$$\hat{y}_{\text{DL}} = \begin{cases} 1 \; (\text{rapi}), & \text{jika } P_{\text{DL}}(y = 1 \mid I) \ge 0{,}55 \\ 0 \; (\text{berantakan}), & \text{jika } P_{\text{DL}}(y = 1 \mid I) < 0{,}55 \end{cases}$$

Seluruh bobot *backbone* `ViT-Small`, *head* MLP terlatih, `data_cfg`, dan metrik disimpan secara mandiri (*offline-ready*, tanpa perlu mengunduh bobot dari internet saat server berjalan) ke `model_dl_terbaik_penataan_sepatu.pt` berukuran **87.129.671 byte** ($\approx 87{,}13\text{ MB}$).

---

## 3. Pemodelan Gerbang Keberadaan Manusia (`human_presence_gate.py`)

Pada aplikasi *real-time*, pengklasifikasi sepatu tidak dijalankan terus-menerus setiap *frame*. Modul `human_presence_gate.py` memodelkan kendali pemicu menggunakan dua kelas utama:

1. **`YoloHumanDetector`**: membungkus model **YOLOv11 Nano (`yolo11n.pt`, `5,61 MB`)** secara *thread-safe* (`_load_lock`, `_infer_lock`), dengan penyaringan khusus kelas COCO `0` (`person`), ambang kepercayaan `conf = 0.25`, dan resolusi inferensi `imgsz = 480`.
2. **`HumanExitGate` (*State Machine*)**: mengelola empat status transisi per sesi kamera (`enter_frames = 2`, `exit_settle_sec = 1.0` detik, `trigger_on_initial = True`):

```text
[initial] ──(kosong & trigger_on_initial)──► 1x Predict ──► [idle]
    │                                                           │
    └──(manusia >= 2 frame)─────────┐    ┌──(manusia >= 2 frame)┘
                                    ▼    ▼
                             [person_present] (prediksi & alarm ditahan)
                                    │
                                    ├──(manusia hilang dari frame)
                                    ▼
                             [waiting_exit] (hitung mundur 1,0 detik)
                                    │
         ┌──(manusia muncul lagi)───┴──(kosong >= 1,0 detik)──► 1x Predict ──► [idle]
         ▼
  [person_present]
```

Dengan *state machine* ini, getaran kamera maupun perubahan pencahayaan tidak akan memicu klasifikasi ulang, dan model sepatu hanya menilai rak setelah manusia yang menaruh/mengambil sepatu benar-benar keluar dari bingkai kamera.
