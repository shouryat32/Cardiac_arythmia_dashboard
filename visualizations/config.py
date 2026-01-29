"""Configuration for cardiac arrhythmia visualizations."""
import os

# Base project path
BASE_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Class labels mapping
CLASS_LABELS = {
    1: 'Normal',
    2: 'Ischemic Changes (CAD)',
    3: 'Old Anterior MI',
    4: 'Old Inferior MI',
    5: 'Sinus Tachycardia',
    6: 'Sinus Bradycardia',
    7: 'Ventricular PVC',
    8: 'Supraventricular PVC',
    9: 'Left Bundle Branch Block',
    10: 'Right Bundle Branch Block',
    11: 'Left Ventricular Hypertrophy',
    12: 'Atrial Fibrillation/Flutter',
    13: 'Others'
}

# Short labels for plots with limited space
CLASS_LABELS_SHORT = {
    1: 'Normal',
    2: 'CAD',
    3: 'Ant. MI',
    4: 'Inf. MI',
    5: 'Sinus Tachy',
    6: 'Sinus Brady',
    7: 'V-PVC',
    8: 'SV-PVC',
    9: 'LBBB',
    10: 'RBBB',
    11: 'LVH',
    12: 'AFib/Flutter',
    13: 'Others'
}

# Model combinations
MODEL_COMBINATIONS = [
    ('PCA', 'KNN'),
    ('PCA', 'Logistic Regression'),
    ('PCA', 'Naive Bayes'),
    ('PCA', 'SVM'),
    ('Random Forest', 'KNN'),
    ('Random Forest', 'Logistic Regression'),
    ('Random Forest', 'Naive Bayes'),
    ('Random Forest', 'SVM'),
]

# Folder mapping for models
MODEL_FOLDERS = {
    'KNN': 'knn',
    'Logistic Regression': 'logistic_regression',
    'Naive Bayes': 'naive_bayes',
    'SVM': 'svm'
}

FEATURE_FOLDERS = {
    'PCA': 'pca',
    'Random Forest': 'random_forest'
}

# Color palette (colorblind-safe)
CLASS_COLORS = [
    '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
    '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf',
    '#aec7e8', '#ffbb78', '#98df8a'
]

# Data file paths
def get_data_path(feature_type, model_name, filename):
    """Get path to a data file."""
    feature_folder = FEATURE_FOLDERS[feature_type]
    model_folder = MODEL_FOLDERS[model_name]
    return os.path.join(BASE_PATH, feature_folder, model_folder, filename)

# Results path
RESULTS_PATH = os.path.join(BASE_PATH, 'results')
FIGURES_PATH = os.path.join(RESULTS_PATH, 'figures')
