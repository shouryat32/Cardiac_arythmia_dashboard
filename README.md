# Cardiac Arrhythmia Prediction using Machine Learning

**Published Research:** Springer ERCICA 2020

A comparative study of machine learning classification algorithms for predicting cardiac arrhythmias from ECG data, implementing multiple feature selection techniques.

## Publication

> **Thapliyal, S. et al.** "Cardiac Arrhythmia Prediction Using Machine Learning"
> *Springer ERCICA Volume 1*
> International Conference on Emerging Research in Computing, Information, Communication and Applications (ERCICA), 2020

## Overview

This project predicts **13 different types of cardiac conditions** (normal + 12 arrhythmia types) from electrocardiogram (ECG) data. It systematically compares **4 classification algorithms** combined with **2 feature selection approaches** to identify the most effective model for arrhythmia detection.

## Dataset

- **Source:** UCI Machine Learning Repository - Cardiac Arrhythmia Dataset
- **Samples:** 452 patients
- **Features:** 279 attributes (278 after preprocessing)
- **Classes:** 13 cardiac conditions

| Class | Condition | Samples |
|-------|-----------|---------|
| 1 | Normal | 245 |
| 2 | Ischemic changes (CAD) | 44 |
| 3 | Old Anterior Myocardial Infarction | 15 |
| 4 | Old Inferior Myocardial Infarction | 15 |
| 5 | Sinus Tachycardia | 13 |
| 6 | Sinus Bradycardia | 25 |
| 7 | Ventricular Premature Contraction | 3 |
| 8 | Supraventricular Premature Contraction | 2 |
| 9 | Left Bundle Branch Block | 9 |
| 10 | Right Bundle Branch Block | 50 |
| 11 | Left Ventricular Hypertrophy | 4 |
| 12 | Atrial Fibrillation/Flutter | 5 |
| 13 | Others | 22 |

## Project Structure

```
Prediction of cardiac arrhytmia/
├── pca/                              # PCA-based feature reduction
│   ├── knn/                          # K-Nearest Neighbors + PCA
│   ├── logistic_regression/          # Logistic Regression + PCA
│   ├── naive_bayes/                  # Naive Bayes + PCA
│   └── svm/                          # Support Vector Machine + PCA
│
├── random_forest/                    # Random Forest feature selection
│   ├── knn/                          # K-Nearest Neighbors + RF
│   ├── logistic_regression/          # Logistic Regression + RF
│   ├── naive_bayes/                  # Naive Bayes + RF
│   └── svm/                          # Support Vector Machine + RF
│
└── README.md
```

## Methodology

### 1. Data Preprocessing (`read_csv.py`)

- Load raw ECG data from `arrhythmia.csv`
- Handle missing values (marked as `?`) using statistical imputation
- Impute missing values with random samples from normal distribution (mean ± std)
- Remove column 13 (excessive missing values)
- Generate `feature.csv` (452 × 278) and `target_output.csv`

### 2. Feature Selection / Dimensionality Reduction

#### Approach A: Principal Component Analysis (PCA)
- Reduces 278 features → **50 principal components**
- Unsupervised dimensionality reduction
- Captures maximum variance in the data

#### Approach B: Random Forest Feature Importance
- Uses `ExtraTreesClassifier` to compute feature importance scores
- Selects features where `importance × 1000 ≥ 4.5`
- Reduces 278 features → **~70 important features**
- Supervised feature selection based on predictive power

### 3. Classification Algorithms

| Algorithm | Parameters | Train/Test Split |
|-----------|------------|------------------|
| **K-Nearest Neighbors** | k=13, uniform & distance-weighted | 80/20 |
| **Support Vector Machine** | C=1, kernel="linear" | 80/20 |
| **Logistic Regression** | max_iter=100, C=1 | 80/20 |
| **Naive Bayes** | Gaussian NB | 70/30 |

## Technologies Used

- **Python 3.x**
- **scikit-learn** - ML algorithms (KNN, SVM, Naive Bayes, Logistic Regression, PCA)
- **NumPy** - Numerical computations
- **Pandas** - Data manipulation
- **Matplotlib** - Visualization

## How to Run

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/cardiac-arrhythmia-prediction.git
   cd cardiac-arrhythmia-prediction
   ```

2. **Install dependencies**
   ```bash
   pip install numpy pandas scikit-learn matplotlib
   ```

3. **Run a model** (example: KNN with PCA)
   ```bash
   cd pca/knn
   python read_csv.py          # Preprocess data
   python KNN_PCA.py           # Run KNN classifier
   ```

## Pipeline Workflow

```
┌─────────────────────┐
│   arrhythmia.csv    │
│   (Raw ECG Data)    │
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│  Data Preprocessing │
│    (read_csv.py)    │
│  - Handle missing   │
│  - Feature extract  │
└──────────┬──────────┘
           │
     ┌─────┴─────┐
     ▼           ▼
┌─────────┐ ┌─────────┐
│   PCA   │ │ Random  │
│(50 dims)│ │ Forest  │
│         │ │(~70 dim)│
└────┬────┘ └────┬────┘
     │           │
     └─────┬─────┘
           │
           ▼
┌─────────────────────┐
│   Classification    │
│  KNN | SVM | LR | NB│
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│     Evaluation      │
│  Accuracy & Error   │
└─────────────────────┘
```

## Key Features

- **Comparative Analysis:** 8 model variants (4 algorithms × 2 feature selection methods)
- **Missing Value Handling:** Statistical imputation using normal distribution
- **Multiple Kernels:** KNN with both uniform and distance-weighted voting
- **Visualization:** t-SNE plots with decision boundaries

## Files Description

| File | Purpose |
|------|---------|
| `read_csv.py` | Data loading and preprocessing |
| `select_feature.py` | Feature selection (PCA or RF) |
| `*_PCA.py` / `*_RF.py` | Main classifier with feature selection |
| `plot.py` | Visualization and plotting |
| `arrhythmia.csv` | Original dataset |
| `feature.csv` | Preprocessed features |
| `reduced_features.csv` | Dimensionality-reduced features |
| `target_output.csv` | Class labels |

## Results

The models are evaluated on:
- **Training Accuracy** - Performance on training data
- **Test Accuracy** - Performance on unseen test data
- **Error Rate** - Misclassification percentage

*Note: Results may vary due to random train/test splits*

## Future Improvements

- [ ] Implement k-fold cross-validation for robust evaluation
- [ ] Add confusion matrix and classification report
- [ ] Include ROC curves and AUC scores
- [ ] Handle class imbalance with SMOTE or class weights
- [ ] Add hyperparameter tuning with GridSearchCV
- [ ] Create unified pipeline script

## Author

**S. Thapliyal** et al.

## Citation

If you use this work, please cite:
```
Thapliyal, S. et al. "Cardiac Arrhythmia Prediction Using Machine Learning."
Springer ERCICA Volume 1, International Conference on Emerging Research in
Computing, Information, Communication and Applications (ERCICA), 2020.
```

## License

This project is for educational and research purposes.

## Acknowledgments

- UCI Machine Learning Repository for the Cardiac Arrhythmia Dataset
- scikit-learn documentation and community
