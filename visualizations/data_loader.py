"""Data loading utilities for cardiac arrhythmia visualization."""
import pandas as pd
import numpy as np
import os
from .config import BASE_PATH, get_data_path, CLASS_LABELS

class DataLoader:
    """Unified data loader for the arrhythmia dataset."""

    def __init__(self):
        self.base_path = BASE_PATH

    def load_target_output(self):
        """Load class labels for all 452 samples."""
        path = get_data_path('PCA', 'KNN', 'target_output.csv')
        df = pd.read_csv(path, header=None, names=['class'])
        return df['class'].values

    def load_features(self, feature_type='PCA', model='KNN'):
        """Load reduced features for a specific feature reduction method."""
        path = get_data_path(feature_type, model, 'reduced_features.csv')
        return pd.read_csv(path, header=None).values

    def load_original_features(self):
        """Load original 278 features."""
        # feature.csv exists in random_forest/knn/ and pca/logistic_regression/
        path = get_data_path('Random Forest', 'KNN', 'feature.csv')
        return pd.read_csv(path, header=None).values

    def load_feature_importance(self):
        """Load Random Forest feature importance scores."""
        path = get_data_path('Random Forest', 'KNN', 'randforrests.csv')
        importance = pd.read_csv(path, header=None, names=['importance'])
        return importance['importance'].values

    def get_class_distribution(self):
        """Get class distribution as a DataFrame."""
        targets = self.load_target_output()
        unique, counts = np.unique(targets, return_counts=True)

        df = pd.DataFrame({
            'class_id': unique,
            'class_name': [CLASS_LABELS.get(c, f'Class {c}') for c in unique],
            'count': counts
        })
        return df.sort_values('count', ascending=False)

    def get_train_test_split(self, X, y, test_size=0.2, random_state=42):
        """Get reproducible train/test split."""
        from sklearn.model_selection import train_test_split
        return train_test_split(X, y, test_size=test_size, random_state=random_state)
