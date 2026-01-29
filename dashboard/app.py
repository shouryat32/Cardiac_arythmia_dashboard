"""
Cardiac Arrhythmia Prediction Dashboard
Main Streamlit application entry point.
"""
import streamlit as st
import sys
import os

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

# Page config
st.set_page_config(
    page_title="Cardiac Arrhythmia Prediction",
    page_icon="heart",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Main page content
st.title("Cardiac Arrhythmia Prediction Dashboard")

st.markdown("""
## Welcome to the Cardiac Arrhythmia Analysis Dashboard

This dashboard provides comprehensive visualizations for analyzing the performance of machine learning models
in predicting cardiac arrhythmia from ECG data.

### Dataset Overview
- **Patients**: 452
- **Original Features**: 278 ECG measurements
- **Classes**: 13 different arrhythmia types
- **Challenge**: Highly imbalanced dataset (Normal class = 54%)

### Feature Reduction Methods
1. **PCA**: Reduces 278 features to 50 principal components
2. **Random Forest**: Selects ~70 most important features

### Classification Models
- K-Nearest Neighbors (KNN)
- Logistic Regression
- Naive Bayes
- Support Vector Machine (SVM)

---

### Navigation
Use the sidebar to navigate between pages:

1. **Overview**: Class distribution, model comparison heatmap, and radar charts
2. **Feature Analysis**: PCA variance, t-SNE visualization, feature importance
3. **Model Performance**: Detailed metrics, confusion matrices, and ROC-AUC curves
4. **Dataset Overview**: Feature statistics, distributions, and correlation analysis
5. **Model Diagnostics**: Learning curves, PR curves, bias/variance analysis
6. **Error Analysis**: Misclassification patterns, confidence distribution, error insights

---

### Quick Start
1. Run `python run_evaluation.py` to generate model metrics
2. Navigate through the pages to explore results
""")

# Check if results exist
results_path = os.path.join(project_root, 'results', 'model_metrics.json')
if os.path.exists(results_path):
    st.success("Model results found! Navigate to other pages to explore.")
else:
    st.warning("""
    No model results found. Please run the evaluation script first:
    ```bash
    python run_evaluation.py
    ```
    """)

# Sidebar info
st.sidebar.markdown("""
### About
This dashboard visualizes cardiac arrhythmia prediction results using:
- 2 feature reduction methods
- 4 classification algorithms
- 8 total model combinations

### Arrhythmia Classes
1. Normal
2. Ischemic Changes (CAD)
3. Old Anterior MI
4. Old Inferior MI
5. Sinus Tachycardia
6. Sinus Bradycardia
7. Ventricular PVC
8. Supraventricular PVC
9. Left Bundle Branch Block
10. Right Bundle Branch Block
11. Left Ventricular Hypertrophy
12. Atrial Fibrillation/Flutter
13. Others
""")
