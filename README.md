# Leakage-Free Lung Histopathology Classification on LC25000

> **Note:** Undergraduate coursework project for the Molecular Biotechnology program at Turkish-German University. This repository critically reproduces and extends the lung histopathology CNN benchmark of **Baranwal, Doravari & Kachhoria (2021)** on the LC25000 dataset, quantifying the impact of slide-level data leakage while adding Grad-CAM explainability and leak-free hybrid CNN + ML classifiers.
>
> **Extended 5-Fold Audit:** In addition to the initial single-split coursework study (Sections 1–4), `extended_5fold/` provides a **5-fold `LC25000-clean` source-group-disjoint benchmark** (`Custom CNN`, `ResNet50`, `DenseNet121`, 4 hybrid classifiers, exact McNemar tests) together with a **Quantitative H&E Deconvolution Grad-CAM & Top-15% Superpixel Deletion Audit** exposing slide-memorization redundancy — see **[Section 5](#5-extended-5-fold-lc25000-clean-audit--causal-grad-cam-memorization-proof)**.

---

## 1. Motivation & Problem Statement

The **LC25000** dataset contains 15,000 H&E-stained lung histopathology images evenly distributed across three classes:
* **Normal Lung Tissue (`lung_n`)**
* **Lung Adenocarcinoma (`lung_aca`)**
* **Lung Squamous Cell Carcinoma (`lung_scc`)**

Although 15,000 images are provided, the dataset was constructed by applying random rotations and flips to **750 unique microscopy slides** (250 prototypes per class) to generate 20 augmented copies per slide, without releasing source slide identifiers (**Borkowski et al., 2019**). Standard image-level random splits (`80/20`) leak rotated and mirrored duplicates of the exact same tissue slide across training and test sets (**Type-1 Data Leakage**). Consequently, early benchmark studies—such as our primary reference study by **Baranwal, Doravari & Kachhoria (2021)**, which reported **99.4% (Cross-Entropy)** and **99.08% (Triplet Loss + KNN)** on `DenseNet121` (up to **99.7%** on `Inception-ResNetV2`) using a 2-way `80/20` image-level split—reflect slide memorization rather than true histological generalization.

### Project Overview
1. **Reference Baseline Replication (`Baranwal et al., 2021`):** Reproduces standard image-level random splitting on **DenseNet121**, confirming the inflated **99.4%–100.00%** test accuracy reported under leaky evaluation.
2. **Rotation-Invariant Slide Clustering (`src_en/01_prepare_data.py`):** Extracts concentric radial intensity profiles and RGB statistics invariant to rotation and mirroring, grouping the 15,000 images back into **750 slide clusters** via Ward-linkage Agglomerative Clustering.
3. **Leak-Free 3-Way Evaluation Protocol (`StratifiedGroupKFold`):** Ensures all images of a given slide cluster reside exclusively in either `train` (~70%), `val` (~10%), or `test` (~20%) with balanced class distributions. Checkpoints are selected strictly on `val` Macro-F1 to prevent test-set selection leakage.
4. **Architecture & Capacity Comparison (`src_en/02_train_models.py`):** Compares a lightweight 4-block CNN trained from scratch (**Custom CNN**, `0.39M` parameters) against pre-trained **DenseNet121** (`6.96M` parameters) across both leaky and leak-free splits.
5. **Biological Explainability (`src_en/03_gradcam_analysis.py`):** Applies hook-based **Grad-CAM** saliency mapping to inspect both class-level representations and misclassified test samples (`gradcam_errors_en.png`).
6. **Hybrid Feature-Extractor Evaluation (`src_en/04_hybrid_classifiers.py`):** Extracts 1024-dimensional embeddings from the leak-free `DenseNet121` backbone and tunes **RBF-SVM**, **HistGradientBoosting**, and **Random Forest** classifiers via 5-fold `StratifiedGroupKFold` `GridSearchCV` on training embeddings only.

---

## 2. Quantitative Benchmark Results

### A. End-to-End CNN Models (Leaky vs. Leak-Free)

| Experiment | Architecture | Split Strategy | Params (M) | Accuracy (%) | Precision (%) | Recall (%) | Macro-F1 (%) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `Custom_CNN_leaky` | Custom CNN (4-Block) | Leaky (Random Split) | 0.39 | 98.20 | 98.20 | 98.20 | 98.20 |
| `Custom_CNN_leakfree` | Custom CNN (4-Block) | **Leak-Free (Group Split)** | 0.39 | **95.63** | **95.75** | **95.63** | **95.58** |
| `DenseNet121_leaky` | DenseNet121 (Pre-trained) | Leaky (Random Split) | 6.96 | 100.00 | 100.00 | 100.00 | 100.00 |
| `DenseNet121_leakfree` | DenseNet121 (Pre-trained) | **Leak-Free (Group Split)** | 6.96 | **96.73** | **96.72** | **96.73** | **96.73** |

### B. Hybrid Classifiers on Leak-Free `DenseNet121` Embeddings (1024-D)

| Hybrid Model | Accuracy (%) | Precision (%) | Recall (%) | Macro-F1 (%) | ROC-AUC (%) | Test Errors | Fit Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DenseNet121 + RBF-SVM** | **96.97** | **96.96** | **96.97** | **96.96** | 99.55 | **91** | 44.15 |
| **DenseNet121 + HistGradientBoosting** | 96.77 | 96.77 | 96.77 | 96.75 | **99.59** | 97 | 287.75 |
| **DenseNet121 + RandomForest** | 96.53 | 96.55 | 96.53 | 96.52 | 99.24 | 104 | **35.45** |

### Key Findings
* **Reproducing the Reference Paper Illusion (`Baranwal et al., 2021`):** Under standard random splitting, `DenseNet121` achieves **100.00%** accuracy, replicating the near-perfect scores reported by Baranwal et al. (`99.4%` with Cross-Entropy; `99.08%` with Triplet Loss + KNN on a 2-way `80/20` split). Notably, KNN classification on leaked splits is doubly vulnerable because nearest-neighbor lookup matches a test patch directly to its rotated sibling in the training set.
* **True Generalization Gap:** Once slide-level leakage is removed (with stratified 3-way group splits and validation-based checkpoint selection), `DenseNet121` drops by **3.27 percentage points** to **96.73%** (`Macro-F1: 96.73%`), and `Custom CNN` drops by **2.57 percentage points** to **95.63%** (`Macro-F1: 95.58%`).
* **Cross-Study Comparison Pitfall:** A leaky 0.39M-parameter `Custom CNN` (`98.20%`) appears to outperform a leak-free 6.96M-parameter `DenseNet121` (`96.73%`), illustrating why leakage control is essential for fair benchmarking.
* **Leak-Free Hybrid Embeddings vs. Leaky Triplet + KNN:** Unlike Baranwal et al.'s leaky `DenseNet121 + Triplet + KNN` pipeline (`99.08%`, which actually scored slightly below their Cross-Entropy baseline of `99.4%`), our leak-free group-CV tuned `DenseNet121 + RBF-SVM` (`C=10.0, gamma='scale'`) achieves **96.97%** accuracy (`Macro-F1: 96.96%`, `91` errors) on unseen slides, slightly improving over the end-to-end linear head (`96.73%`) and reducing `Adeno -> Normal` false negatives from **10** down to **6**.

---

## 3. Error Distribution & Explainability (Grad-CAM)

### Confusion Matrices (Leaky vs. Leak-Free)
* Both models achieve **100% recall** on `Normal` lung tissue across all splits due to distinct alveolar airspaces.
* Under leak-free evaluation, misclassifications concentrate between the two malignant subtypes (`Adenocarcinoma` vs. `Squamous Cell Carcinoma`). Notably, `DenseNet121` reduces clinically critical false negatives (malignant `Adeno` misclassified as `Normal`) from **41 cases** (Custom CNN) down to **10 cases** (and **6 cases** with the tuned `DenseNet121 + RBF-SVM` hybrid classifier).

![Confusion Matrices](results/confusion_matrices_en.png)

![Hybrid Classifier Confusion Matrices](results/hybrid_confusion_matrices_en.png)

### Grad-CAM Saliency Maps (Leak-Free Test Set)
Grad-CAM is computed on the last post-activation feature map of each network (`Custom CNN`: final `BatchNorm2d` + `ReLU` block; `DenseNet121`: `norm5` followed by `ReLU`).

* **Normal Lung (`lung_n`):** `DenseNet121` concentrates on the central alveolar septa, including the nuclei and erythrocyte-filled capillaries, and gives low weight to the empty airspaces near the image borders. `Custom CNN` produces a broader, more diffuse map: it follows the septal walls but also partly covers the empty airspace in the upper-left region.
* **Adenocarcinoma (`lung_aca`):** `Custom CNN` responds with scattered, small hotspots along the elongated tumor-cell strands in the centre of the image. `DenseNet121` (84.0% confidence) focuses on one compact cluster of hyperchromatic nuclei in the upper-left region and largely ignores the pale fibrous stroma on the right.
* **Squamous Cell Carcinoma (`lung_scc`):** `Custom CNN` mainly highlights the eosinophilic (pink) cytoplasm and intercellular areas on the left side, while the nuclei themselves receive low weight. `DenseNet121` focuses on one compact central region covering pleomorphic nuclei and the surrounding cytoplasm.

![Grad-CAM Saliency Comparison](results/gradcam_comparison_en.png)

### Grad-CAM of Misclassified Samples (`DenseNet121`, Leak-Free Test Set)
To avoid showing rotated copies of the same slide, the three examples come from different slide clusters, and different error types are preferred. For each example, the map for the predicted class is shown next to the map for the true class.

* **Adeno → Normal (`lung_aca_163`, 48.5%):** The prediction is low-confidence (borderline). Evidence for `Normal` comes from a central cell cluster, while evidence for `Adeno` is limited to a few nuclei at the top edge.
* **Adeno → Squamous (`lung_aca_032`, 62.3%):** The two classes rely on different regions of the same image. `Squamous` evidence comes from a dense, solid cell nest on the left, and `Adeno` evidence from the right side. This suggests a mixed-looking field.
* **Squamous → Adeno (`lung_scc_051`, 95.2%):** This is a confident error. The crowded central nuclei drive the `Adeno` prediction, while `Squamous` evidence is weak and confined to the right edge.

These errors are consistent with the confusion matrices: errors concentrate between the two malignant subtypes, whose morphology can overlap in single 768×768 fields.

![Grad-CAM Misclassification Analysis](results/gradcam_errors_en.png)

> **Note:** These Grad-CAM observations are qualitative and are based on a single example per class/error type. They have not been validated by a pathologist and should not be read as general model behaviour.

---

## 4. Dataset Provenance, Repository Structure & Reproduction

### Dataset Source (`LC25000`)
The 15,000 lung histopathology images (`lung_n`, `lung_aca`, `lung_scc`; 5,000 images per class, 768×768 JPEG, CC-BY-4.0) originate from the **LC25000** dataset released by Andrew A. Borkowski et al. (James A. Haley Veterans' Hospital, Tampa, Florida):
* **Official Zenodo Archive (DOI):** https://doi.org/10.5281/zenodo.14998042 (`https://zenodo.org/records/14998042`)
* **Official Author Repository:** https://github.com/tampapath/lung_colon_image_set
* **Dataset Descriptor Paper:** https://arxiv.org/abs/1912.12142

Place the extracted lung image folders under `data/lung_image_sets/{lung_n,lung_aca,lung_scc}` (or `data/{train,val,test}/{lung_n,lung_aca,lung_scc}`).

### Repository Structure
```text
├── src_en/
│   ├── models.py                   # Shared CNN definitions, seeding, and path utilities
│   ├── 01_prepare_data.py          # Rotation-invariant fingerprinting & stratified 3-way group splitting
│   ├── 02_train_models.py          # Training & validation-selected evaluation across leaky vs. leak-free splits
│   ├── 03_gradcam_analysis.py      # Hook-based Grad-CAM & misclassification saliency visualization
│   └── 04_hybrid_classifiers.py    # 1024-D embedding extraction & group-CV tuned SVM/RF/HistGB evaluation
├── results/
│   ├── data_splits.csv             # Slide cluster IDs and train/val/test assignments
│   ├── results_summary.csv         # End-to-end CNN benchmark metrics
│   ├── hybrid_results.csv          # Hybrid classifier benchmark metrics
│   ├── confusion_matrices_en.png
│   ├── gradcam_comparison_en.png
│   ├── gradcam_errors_en.png
│   └── hybrid_confusion_matrices_en.png
├── extended_5fold/                 # 5-fold LC25000-clean benchmark & causal Top-15% Grad-CAM audit
│   ├── data/lc25000_image_groups.csv
│   ├── src/                        # 5-fold training, statistical tests & H&E deconvolution Grad-CAM scripts
│   ├── results/                    # Per-fold & summary CSVs, McNemar & Wilcoxon JSON reports
│   └── figures/                    # 300-DPI 5-fold & causal superpixel deletion figures (fig1–fig5)
├── requirements.txt
└── README.md
```

### Step-by-Step Reproduction
```bash
pip install -r requirements.txt
python src_en/01_prepare_data.py
python src_en/02_train_models.py
python src_en/03_gradcam_analysis.py
python src_en/04_hybrid_classifiers.py
```

---

## 5. Extended 5-Fold `LC25000-clean` Audit & Causal Grad-CAM Memorization Proof

To eliminate any residual clustering noise from unsupervised radial heuristics and move beyond single-split estimates, `extended_5fold/` re-evaluates all 15,000 lung tiles using the manually verified **`LC25000-clean`** source-tile group annotations (**Batchkala, Li & Rittscher, 2025**) under a nested 3-way (`~70% train / 10% val / 20% test`) **5-fold cross-validation** protocol (`15,000` pooled out-of-fold test predictions).

### 5.1 Source-Tile Contamination Audit & 5-Fold CNN / Hybrid Benchmark

Matching all 15,000 lung tiles against `LC25000-clean` maps the dataset to **740 unique source tissue captures** (`249 lung_n`, `243 lung_aca`, `248 lung_scc`; median `20` tiles/group):
* **Image-Level Random 5-Fold Split:** **100.00%** of test tiles share an underlying source capture with the training fold.
* **Unsupervised Radial-Ring Clustering (`src_en/01_prepare_data.py`):** Achieves `NMI = 0.9477` (`ARI = 0.7483`), but leaves **27.64%** residual test-tile overlap because `Augmentor` performs zoom-cropping after non-orthogonal rotations, altering peripheral pixel rings.
* **`LC25000-clean` Group-Disjoint 5-Fold Split:** Enforces **0.00%** source-group overlap across `train`, `val`, and `test`.

| Architecture | Params (M) | 5-Fold Protocol | Accuracy (% ± SD) | Macro-F1 (% ± SD) | ROC-AUC (% ± SD) | 95% Cluster CI (%) | `Adeno → Normal` FN (/5,000) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `Custom CNN` (4-Block) | 0.39 | Leaky (Random) | 98.37 ± 0.14 | 98.37 ± 0.14 | 99.91 ± 0.03 | [97.60, 98.98] | 3 |
| `Custom CNN` (4-Block) | 0.39 | **Leak-Free (Group)** | **94.61 ± 1.38** | **94.60 ± 1.40** | **99.27 ± 0.57** | **[93.16, 96.02]** | **41** |
| `ResNet50` (Pre-trained) | 23.51 | Leaky (Random) | 99.98 ± 0.03 | 99.98 ± 0.03 | 100.00 ± 0.00 | [99.95, 100.00] | 2 |
| `ResNet50` (Pre-trained) | 23.51 | **Leak-Free (Group)** | **96.85 ± 0.86** | **96.84 ± 0.87** | **99.52 ± 0.52** | **[95.74, 97.91]** | **16** |
| `DenseNet121` (Pre-trained) | 6.96 | Leaky (Random) | 99.99 ± 0.01 | 99.99 ± 0.01 | 100.00 ± 0.00 | [99.97, 100.00] | 0 |
| `DenseNet121` (Pre-trained) | 6.96 | **Leak-Free (Group)** | **97.55 ± 1.33** | **97.55 ± 1.33** | **99.68 ± 0.32** | **[96.59, 98.45]** | **8** |

* **Architectural Generalization (`Exact McNemar Test`, `n = 15,000`):** Despite having **3.4× fewer parameters** than `ResNet50` (`6.96M` vs. `23.51M`), leak-free `DenseNet121` significantly outperforms both `Custom CNN` (`+2.94%`, `618` vs. `177` discordant tiles, `p < 0.0001`) and `ResNet50` (`+0.71%`, `237` vs. `131` discordant tiles, `p < 0.0001`), while cutting malignant `Adenocarcinoma → Normal` false negatives fivefold (`8` vs. `41`, `p < 0.0001`).
* **Post-Hoc Hybrid Heads Under Full 5-Fold CV:** Across all 15,000 out-of-fold predictions on leak-free `1024-D` `DenseNet121` embeddings, secondary classifiers (`RBF-SVM`: `97.56 ± 1.49%`; `KNN`: `97.69 ± 1.93%`; `RandomForest`: `97.39 ± 1.53%`; `HistGradBoost`: `97.29 ± 1.73%` with only `3` `Adeno → Normal` FN) show **no statistically significant accuracy gain** over the end-to-end linear head (`97.55%`, McNemar `p = 1.00` for `RBF-SVM` vs. linear; `p = 0.1127` vs. `KNN`), whereas `KNN` exhibits the highest inter-fold variance (`±1.93%`) and lowest `ROC-AUC` (`98.55%` vs. `99.68%`) once augmented twins are isolated.

![5-Fold Accuracy Drop and Contamination Audit](extended_5fold/figures/fig1_leakage_and_5fold_drop.png)

![Pooled 15,000-Tile Out-of-Fold Confusion Matrices](extended_5fold/figures/fig2_pooled_confusion_matrices.png)

---

### 5.2 Quantitative H&E Deconvolution Grad-CAM & Top-15% Superpixel Deletion Audit (Memorization vs. True Learning)

A common argument in medical imaging studies is that if a 99.9%-accurate model's Grad-CAM heatmap highlights cell nuclei rather than empty background, the model is not relying on data leakage. To test this claim quantitatively (`extended_5fold/src/05_quant_gradcam_memorization.py`), we segmented every test tile via **Ruifrok–Johnston H&E optical-density color deconvolution** into **Hematoxylin-rich nuclear chromatin**, **Eosin-rich cytoplasm/stroma**, **empty non-tissue lumen**, and an **outer 12% peripheral crop-border ring**, and evaluated both:
1. All **2,998 unseen Fold-0 leak-free test tiles**, and
2. The **575 strictly held-out intersection files (`T_both = Test_leaky ∩ Test_leakfree`)** — exact image files never seen during training by *any* checkpoint, whose underlying source slides were **memorized** by `Leaky` models (`~14` rotated twins in training) but **completely unseen** by `Leak-Free` models (`0` twins in training).

| Architecture | Evaluation Cohort | Training | Nuclear Focus % (`NER`) | Empty Lumen Spillover % | Outer Border % | 90° Rot. CAM IoU % | Top-15% / Rand-15% Patch Deletion Drop (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Custom CNN` (0.39M) | Unseen Fold-0 (`n = 2,998`) | Leak-Free | 27.80 (`0.86×`) | 35.21 | 38.89 | 62.11 | 8.73 / 0.93 |
| `ResNet50` (23.51M) | Unseen Fold-0 (`n = 2,998`) | Leak-Free | 30.74 (`1.06×`) | 25.78 | 19.75 | 36.16 | 5.85 / 1.73 |
| `DenseNet121` (6.96M) | Unseen Fold-0 (`n = 2,998`) | Leak-Free | 30.10 (`1.02×`) | 27.48 | 31.56 | 55.29 | 5.06 / 3.25 |
| `Custom CNN` (0.39M) | Matched `T_both` (`n = 575`) | Leaky | 28.83 (`0.93×`) | 33.44 | 36.33 | 55.92 | 9.30 / 2.07 |
| `Custom CNN` (0.39M) | Matched `T_both` (`n = 575`) | Leak-Free | 28.76 (`0.86×`) | 35.49 | 38.96 | 61.94 | 8.00 / 0.80 |
| `ResNet50` (23.51M) | Matched `T_both` (`n = 575`) | **Leaky** | **31.77 (`1.08×`)** | 25.53 | 18.12 | 37.23 | **1.86** / 0.77 |
| `ResNet50` (23.51M) | Matched `T_both` (`n = 575`) | **Leak-Free** | **31.70 (`1.06×`)** | 26.34 | 19.66 | 37.03 | **6.08** / 1.74 |
| `DenseNet121` (6.96M) | Matched `T_both` (`n = 575`) | **Leaky** | **30.94 (`1.03×`)** | 27.96 | 31.59 | 55.97 | **2.61** / 1.72 |
| `DenseNet121` (6.96M) | Matched `T_both` (`n = 575`) | **Leak-Free** | **30.97 (`1.02×`)** | 28.26 | 31.34 | 55.90 | **5.02** / 3.45 |

#### Key Findings from the Top-15% Causal Occlusion Audit
1. **Static Grad-CAM Cannot Detect Augmentation Data Leakage:** On the exact same 575 held-out files (`T_both`), leaked `DenseNet121` (`100.00%` accuracy) and leak-free `DenseNet121` (`95.83%`) allocate **virtually identical Grad-CAM saliency to Hematoxylin-stained cell nuclei** (`30.94%` vs. `30.97%`, paired Wilcoxon `p = 0.83`; `ResNet50`: `31.77%` vs. `31.70%`, `p = 0.17`). Memorizing slide-specific nuclear constellations still illuminates nuclei, making visual heatmap inspection blind to slide leakage.
2. **Top-15% Superpixel Deletion Exposes Whole-Tile Memorization Redundancy:** When the **top 15.3% (`30/196`) highest-Grad-CAM `16×16` patches** are occluded with tile-mean RGB color:
   * In **Leak-Free** `ResNet50` and `DenseNet121` (genuinely unseen slides), erasing the primary diagnostic focus drops prediction confidence by **`6.08%`** and **`5.02%`** (far exceeding random 15% patch occlusion at `1.74%` and `3.45%`), confirming causal reliance on localized diagnostic morphology.
   * In **Leaky** `ResNet50` and `DenseNet121` (rotated twins of memorized training slides), erasing the top-15% Grad-CAM hotspot barely affects confidence (**only `1.86%` and `2.61%` drop**, paired Wilcoxon **`p = 1.20 × 10⁻¹⁰`** and **`p = 3.46 × 10⁻⁶`**, alongside worse Expected Calibration Error: `3.76%` vs. `2.76%` and `3.21%` vs. `2.29%`). High-capacity leaked networks memorize redundant whole-tile slide signatures, recognizing the training capture even from the remaining 85% of the patch.
3. **Background Shortcut Spillover & Rotation Equivariance (`n = 2,998` Unseen Tiles):** Scratch `Custom CNN` (`0.39M`) spills **35.21%** of its saliency into empty non-tissue lumina and **38.89%** into outer rotation-crop borders (`Nuclear Enrichment Ratio = 0.86× < 1.0`), whereas pretrained `ResNet50` and `DenseNet121` enrich focus on nuclear chromatin (`NER = 1.06×` and `1.02×`, `p < 0.0001`). Under `90°` slide rotation, `DenseNet121` maintains substantially higher spatial CAM equivariance than `ResNet50` (`Top-20% IoU: 55.29%` vs. `36.16%`, Pearson `r = 0.848` vs. `0.603`, `p < 0.0001`).

![Quantitative H&E Grad-CAM and Superpixel Deletion Audit](extended_5fold/figures/fig5_quant_gradcam_audit.png)

![3-Architecture Leak-Free Grad-CAM Comparison](extended_5fold/figures/fig3_gradcam_3arch.png)

### 5.3 Reproducing the Extended 5-Fold Audit
```bash
python extended_5fold/src/01_build_clean_folds.py
python extended_5fold/src/02_run_5fold_cnn.py
python extended_5fold/src/03_run_5fold_hybrid_and_stats.py
python extended_5fold/src/04_generate_figures.py
python extended_5fold/src/05_quant_gradcam_memorization.py
```

---

## 6. References

1. **Baranwal, N., Doravari, P., & Kachhoria, R. (2021).** *Classification of Histopathology Images of Lung Cancer Using Convolutional Neural Network (CNN).* arXiv preprint `arXiv:2112.13553` (also in *Disruptive Developments in Biomedical Applications*, CRC Press, 2022). https://doi.org/10.48550/arXiv.2112.13553
2. **Borkowski, A. A., Bui, M. M., Thomas, L. B., Wilson, C. P., DeLand, L. A., & Mastorides, S. M. (2019).** *Lung and Colon Cancer Histopathological Image Dataset (LC25000).* arXiv preprint `arXiv:1912.12142`. https://doi.org/10.48550/arXiv.1912.12142
3. **Batchkala, G., Li, B., & Rittscher, J. (2025).** *Evaluating Histopathology Foundation Models for Few-Shot Tissue Clustering: An Application to LC25000 Augmented Dataset Cleaning.* In *Data Engineering in Medical Imaging (DEMI)*, Lecture Notes in Computer Science, Springer, pp. 11–21. https://doi.org/10.1007/978-3-031-73748-0_2
4. **He, K., Zhang, X., Ren, S., & Sun, J. (2016).** *Deep Residual Learning for Image Recognition.* IEEE CVPR, pp. 770–778.
5. **Huang, G., Liu, Z., Van Der Maaten, L., & Weinberger, K. Q. (2017).** *Densely Connected Convolutional Networks.* IEEE CVPR, pp. 4700–4708.
6. **Dietterich, T. G. (1998).** *Approximate Statistical Tests for Comparing Supervised Classification Learning Algorithms.* Neural Computation, 10(7), 1895–1923.
7. **Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017).** *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.* IEEE ICCV, pp. 618–626.
8. **Ruifrok, A. C., & Johnston, D. A. (2001).** *Quantification of Histochemical Staining by Color Deconvolution.* Analytical and Quantitative Cytology and Histology, 23(4), 291–299.
9. **Petsiuk, V., Das, A., & Saenko, K. (2018).** *RISE: Randomized Input Sampling for Explanation of Black-Box Models.* British Machine Vision Conference (BMVC).