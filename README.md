# Leakage-Free Lung Histopathology Classification on LC25000

> **Note:** Undergraduate coursework project for the Molecular Biotechnology program at Turkish-German University. This repository reproduces a lung histopathology CNN benchmark on the LC25000 dataset and evaluates the impact of slide-level data leakage, Grad-CAM explainability, and hybrid CNN + ML classifiers.

---

## 1. Motivation & Problem Statement

The **LC25000** dataset contains 15,000 H&E-stained lung histopathology images evenly distributed across three classes:
* **Normal Lung Tissue (`lung_n`)**
* **Lung Adenocarcinoma (`lung_aca`)**
* **Lung Squamous Cell Carcinoma (`lung_scc`)**

Although 15,000 images are provided, the dataset was constructed by applying random rotations and flips to **750 unique microscopy slides** (250 prototypes per class) to generate 20 augmented copies per slide, without releasing source slide identifiers. Standard image-level random splits (`80/20`) leak rotated and mirrored duplicates of the exact same tissue slide across training and test sets (**Type-1 Data Leakage**). Consequently, early benchmark studies (e.g., 2020–2021 literature) report near-perfect **99%–100%** accuracy that reflects slide memorization rather than true histological generalization.

### Project Overview
1. **Literature Baseline Replication:** Reproduces standard image-level random splitting on **DenseNet121**, confirming the inflated **100.00%** test accuracy reported in early benchmarks.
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
* **Reproducing the Literature Illusion:** Under standard random splitting, `DenseNet121` achieves **100.00%** accuracy, replicating the inflated scores reported in early LC25000 literature.
* **True Generalization Gap:** Once slide-level leakage is removed (with stratified 3-way group splits and validation-based checkpoint selection), `DenseNet121` drops by **3.27 percentage points** to **96.73%** (`Macro-F1: 96.73%`), and `Custom CNN` drops by **2.57 percentage points** to **95.63%** (`Macro-F1: 95.58%`).
* **Cross-Study Comparison Pitfall:** A leaky 0.39M-parameter `Custom CNN` (`98.20%`) appears to outperform a leak-free 6.96M-parameter `DenseNet121` (`96.73%`), illustrating why leakage control is essential for fair benchmarking.
* **Decision Boundary Geometry:** Tuned `RBF-SVM` (`C=10.0, gamma='scale'`) achieves **96.97%** accuracy (`Macro-F1: 96.96%`, `91` errors), slightly outperforming the end-to-end linear head (`96.73%`) and reducing `Adeno -> Normal` false negatives from **10** down to **6**.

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

## 4. Repository Structure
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
├── requirements.txt
└── README.md