"""
Model Performance Page: Detailed metrics, confusion matrices, and ROC curves.
"""
import streamlit as st
import sys
import os
import json

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)

from visualizations.confusion_matrix import (
    plot_confusion_matrix_plotly,
    plot_per_class_metrics_plotly,
    get_classification_report
)
from visualizations.model_comparison import load_model_results
from visualizations.config import CLASS_LABELS_SHORT
from visualizations.roc_analysis import (
    plot_roc_curves_plotly,
    plot_roc_summary_plotly,
    get_auc_table
)

st.set_page_config(page_title="Model Performance", page_icon="target", layout="wide")

# Custom CSS for healthcare theme
st.markdown("""
<style>
    .metric-card {
        background-color: #F8F9FA;
        border-left: 4px solid #0066CC;
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
    }
    .metric-card h3 {
        color: #0066CC;
        margin: 0;
        font-size: 1rem;
    }
    .metric-card p {
        color: #262730;
        font-size: 1.8rem;
        font-weight: bold;
        margin: 0.5rem 0 0 0;
    }
    .success-border { border-left-color: #28A745; }
    .success-border h3 { color: #28A745; }
    .warning-border { border-left-color: #FFC107; }
    .warning-border h3 { color: #856404; }
    .danger-border { border-left-color: #DC3545; }
    .danger-border h3 { color: #DC3545; }
    .info-border { border-left-color: #17A2B8; }
    .info-border h3 { color: #17A2B8; }
</style>
""", unsafe_allow_html=True)

st.title("Model Performance Analysis")
st.markdown("Detailed performance metrics for individual models.")

# Load results
results = load_model_results()

if results is None:
    st.error("""
    No model results found. Please run the evaluation script first:
    ```bash
    python run_evaluation.py
    ```
    """)
    st.stop()

# Model selector
st.sidebar.header("Model Selection")
model_names = list(results.keys())
selected_model = st.sidebar.selectbox("Select Model", model_names)

model_data = results[selected_model]

# Header with model info
st.header(f"Analysis: {selected_model}")

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.markdown(f"""
    <div class="metric-card">
        <h3>Training Accuracy</h3>
        <p>{model_data['train_accuracy']}%</p>
    </div>
    """, unsafe_allow_html=True)
with col2:
    st.markdown(f"""
    <div class="metric-card success-border">
        <h3>Test Accuracy</h3>
        <p>{model_data['test_accuracy']}%</p>
    </div>
    """, unsafe_allow_html=True)
with col3:
    st.markdown(f"""
    <div class="metric-card info-border">
        <h3>Training Samples</h3>
        <p>{model_data['train_size']}</p>
    </div>
    """, unsafe_allow_html=True)
with col4:
    st.markdown(f"""
    <div class="metric-card warning-border">
        <h3>Test Samples</h3>
        <p>{model_data['test_size']}</p>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")

# Create tabs for different analysis views
analysis_tab1, analysis_tab2, analysis_tab3 = st.tabs([
    "Confusion Matrix",
    "Per-Class Metrics",
    "ROC-AUC Analysis"
])

y_true = model_data['y_true']
y_pred = model_data['y_pred']

# Tab 1: Confusion Matrix
with analysis_tab1:
    st.header("1. Confusion Matrix")

    col1, col2 = st.columns([1, 1])

    with col1:
        normalize = st.checkbox("Normalize (show proportions)", value=True)

    fig = plot_confusion_matrix_plotly(
        y_true, y_pred,
        normalize=normalize,
        title=f"Confusion Matrix: {selected_model}"
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("""
    **How to read**:
    - Rows = True class, Columns = Predicted class
    - Diagonal = Correct predictions
    - Off-diagonal = Misclassifications
    - Darker blue = Higher values
    """)

# Tab 2: Per-Class Metrics
with analysis_tab2:
    st.header("2. Per-Class Performance")
    st.markdown("""
    This chart shows precision, recall, and F1-score for each arrhythmia class.
    Low scores for minority classes indicate the model struggles with rare conditions.
    """)

    fig = plot_per_class_metrics_plotly(
        y_true, y_pred,
        title=f"Per-Class Metrics: {selected_model}"
    )
    st.plotly_chart(fig, use_container_width=True)

    # Classification Report Table
    st.subheader("Classification Report")

    report = get_classification_report(y_true, y_pred)

    # Convert to DataFrame
    import pandas as pd

    # Extract per-class metrics
    class_metrics = []
    for class_name, metrics in report.items():
        if class_name not in ['accuracy', 'macro avg', 'weighted avg']:
            class_metrics.append({
                'Class': class_name,
                'Precision': round(metrics['precision'], 3),
                'Recall': round(metrics['recall'], 3),
                'F1-Score': round(metrics['f1-score'], 3),
                'Support': int(metrics['support'])
            })

    df_classes = pd.DataFrame(class_metrics)
    st.dataframe(df_classes, use_container_width=True, hide_index=True)

    # Summary metrics
    st.subheader("Summary Metrics")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Macro Avg F1", f"{report['macro avg']['f1-score']:.3f}")
    with col2:
        st.metric("Weighted Avg F1", f"{report['weighted avg']['f1-score']:.3f}")
    with col3:
        st.metric("Overall Accuracy", f"{report['accuracy']:.3f}")

# Tab 3: ROC-AUC Analysis
with analysis_tab3:
    st.header("3. ROC-AUC Analysis")
    st.markdown("""
    ROC (Receiver Operating Characteristic) curves show the trade-off between
    True Positive Rate and False Positive Rate for each class using One-vs-Rest strategy.

    **Note**: Since we only have class predictions (not probabilities), the ROC curves
    are approximated from the confusion matrix.
    """)

    # ROC Curves
    st.subheader("ROC Curves (One-vs-Rest)")
    try:
        fig = plot_roc_curves_plotly(
            y_true, y_pred,
            title=f"ROC Curves: {selected_model}"
        )
        st.plotly_chart(fig, use_container_width=True)
    except Exception as e:
        st.warning(f"Could not generate ROC curves: {e}")

    st.markdown("---")

    # AUC Summary Bar Chart
    st.subheader("AUC Scores by Class")
    try:
        fig = plot_roc_summary_plotly(
            y_true, y_pred,
            title=f"AUC Scores: {selected_model}"
        )
        st.plotly_chart(fig, use_container_width=True)
    except Exception as e:
        st.warning(f"Could not generate AUC summary: {e}")

    st.markdown("""
    **Interpreting AUC Scores**:
    - **0.9-1.0**: Excellent
    - **0.8-0.9**: Good
    - **0.7-0.8**: Fair
    - **0.5-0.7**: Poor
    - **< 0.5**: Worse than random
    """)

    # AUC Table
    st.subheader("AUC Scores Table")
    try:
        auc_data = get_auc_table(y_true, y_pred)
        df_auc = pd.DataFrame(auc_data)
        st.dataframe(df_auc, use_container_width=True, hide_index=True)
    except Exception as e:
        st.warning(f"Could not generate AUC table: {e}")

    # Summary cards for AUC
    st.subheader("AUC Summary")
    try:
        auc_data = get_auc_table(y_true, y_pred)
        macro_auc = [d for d in auc_data if d['Class'] == 'Macro Average'][0]['AUC']
        weighted_auc = [d for d in auc_data if d['Class'] == 'Weighted Average'][0]['AUC']

        col1, col2 = st.columns(2)
        with col1:
            st.markdown(f"""
            <div class="metric-card success-border">
                <h3>Macro Average AUC</h3>
                <p>{macro_auc:.4f}</p>
            </div>
            """, unsafe_allow_html=True)
        with col2:
            st.markdown(f"""
            <div class="metric-card info-border">
                <h3>Weighted Average AUC</h3>
                <p>{weighted_auc:.4f}</p>
            </div>
            """, unsafe_allow_html=True)
    except Exception as e:
        pass

st.markdown("---")

# Model Comparison Quick View
st.header("4. Compare All Models")

compare_df = pd.DataFrame([
    {
        'Model': k,
        'Test Accuracy (%)': v['test_accuracy'],
        'Macro F1': round(get_classification_report(v['y_true'], v['y_pred'])['macro avg']['f1-score'], 3)
    }
    for k, v in results.items() if 'error' not in v
]).sort_values('Test Accuracy (%)', ascending=False)

st.dataframe(compare_df, use_container_width=True, hide_index=True)

# Highlight selected model
current_rank = list(compare_df['Model']).index(selected_model) + 1
st.info(f"**{selected_model}** ranks #{current_rank} out of {len(compare_df)} models by test accuracy.")

# Sidebar: Quick navigation between models
st.sidebar.markdown("---")
st.sidebar.subheader("Quick Compare")

# Show top 3 models
top_models = compare_df.head(3)
st.sidebar.markdown("**Top 3 Models:**")
for _, row in top_models.iterrows():
    st.sidebar.markdown(f"- {row['Model'].split(' + ')[1]}: {row['Test Accuracy (%)']}%")

# Model performance indicators in sidebar
st.sidebar.markdown("---")
st.sidebar.subheader("Current Model Stats")
report = get_classification_report(y_true, y_pred)

st.sidebar.markdown(f"""
- **Accuracy**: {model_data['test_accuracy']}%
- **Macro F1**: {report['macro avg']['f1-score']:.3f}
- **Weighted F1**: {report['weighted avg']['f1-score']:.3f}
""")

# Performance quality indicator
accuracy = model_data['test_accuracy']
if accuracy >= 80:
    st.sidebar.success("High Performance")
elif accuracy >= 60:
    st.sidebar.warning("Moderate Performance")
else:
    st.sidebar.error("Low Performance")
