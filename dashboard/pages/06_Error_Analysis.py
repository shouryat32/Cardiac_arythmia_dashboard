"""
Error Analysis Page: Misclassification analysis, confidence distribution, error patterns.
"""
import streamlit as st
import sys
import os
import numpy as np
import pandas as pd

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)

from visualizations.model_comparison import load_model_results
from visualizations.data_loader import DataLoader
from visualizations.error_analysis import (
    plot_misclassification_matrix,
    plot_top_misclassifications,
    plot_confidence_distribution,
    plot_class_error_rates,
    get_top_misclassifications,
    get_error_summary,
    get_error_samples,
    plot_error_by_feature
)
from visualizations.config import CLASS_LABELS_SHORT

st.set_page_config(page_title="Error Analysis", page_icon="magnifying_glass_tilted_left", layout="wide")

# Custom CSS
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
        font-size: 1.5rem;
        font-weight: bold;
        margin: 0.5rem 0 0 0;
    }
    .error-high { border-left-color: #DC3545; }
    .error-high h3 { color: #DC3545; }
    .error-medium { border-left-color: #FFC107; }
    .error-medium h3 { color: #856404; }
    .error-low { border-left-color: #28A745; }
    .error-low h3 { color: #28A745; }
</style>
""", unsafe_allow_html=True)

st.title("Error Analysis")
st.markdown("Deep dive into model errors: which classes are confused, why predictions fail, and where to improve.")

# Load data and results
loader = DataLoader()
results = load_model_results()

if results is None:
    st.error("No model results found. Please run evaluation first.")
    st.stop()

valid_results = {k: v for k, v in results.items() if 'error' not in v}

# Model selector in sidebar
st.sidebar.header("Model Selection")
selected_model = st.sidebar.selectbox("Select Model", list(valid_results.keys()))
model_data = valid_results[selected_model]

y_true = np.array(model_data['y_true'])
y_pred = np.array(model_data['y_pred'])

# Error Summary Cards
st.header("Error Overview")

error_summary = get_error_summary(y_true, y_pred)

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown(f"""
    <div class="metric-card error-low">
        <h3>Correct Predictions</h3>
        <p>{error_summary['correct']}</p>
        <small>{error_summary['accuracy']:.1f}% accuracy</small>
    </div>
    """, unsafe_allow_html=True)

with col2:
    error_class = "error-high" if error_summary['error_rate'] > 30 else "error-medium" if error_summary['error_rate'] > 15 else "error-low"
    st.markdown(f"""
    <div class="metric-card {error_class}">
        <h3>Incorrect Predictions</h3>
        <p>{error_summary['incorrect']}</p>
        <small>{error_summary['error_rate']:.1f}% error rate</small>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown(f"""
    <div class="metric-card error-high">
        <h3>Hardest Class</h3>
        <p>{error_summary['hardest_class']}</p>
        <small>{error_summary['hardest_error_rate']:.1f}% error rate</small>
    </div>
    """, unsafe_allow_html=True)

with col4:
    st.markdown(f"""
    <div class="metric-card error-low">
        <h3>Easiest Class</h3>
        <p>{error_summary['easiest_class']}</p>
        <small>{error_summary['easiest_error_rate']:.1f}% error rate</small>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")

# Section 1: Misclassification Matrix
st.header("1. Misclassification Matrix")
st.markdown("""
This heatmap shows **only the errors** (off-diagonal elements).
Darker red indicates more frequent confusion between two classes.
""")

try:
    fig = plot_misclassification_matrix(
        y_true, y_pred,
        title=f"Misclassification Patterns: {selected_model}"
    )
    st.plotly_chart(fig, use_container_width=True)
except Exception as e:
    st.warning(f"Could not generate misclassification matrix: {e}")

st.markdown("---")

# Section 2: Top Misclassification Pairs
st.header("2. Most Common Errors")

col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("Top Error Pairs")
    top_errors = get_top_misclassifications(y_true, y_pred, top_n=10)

    if top_errors:
        df_errors = pd.DataFrame(top_errors)
        st.dataframe(df_errors, use_container_width=True, hide_index=True)
    else:
        st.success("No misclassifications found!")

with col2:
    st.subheader("Error Pair Distribution")
    try:
        fig = plot_top_misclassifications(
            y_true, y_pred, top_n=8,
            title="Most Frequent Misclassification Pairs"
        )
        st.plotly_chart(fig, use_container_width=True)
    except Exception as e:
        st.warning(f"Could not generate chart: {e}")

st.markdown("---")

# Section 3: Error Rate by Class
st.header("3. Error Rate by Class")
st.markdown("""
This shows how well the model performs on each arrhythmia class.
High error rates often correlate with minority classes (less training data).
""")

try:
    fig = plot_class_error_rates(y_true, y_pred, title="Error Rate per Class")
    st.plotly_chart(fig, use_container_width=True)
except Exception as e:
    st.warning(f"Could not generate error rate chart: {e}")

# Class-wise breakdown table
st.subheader("Class-wise Breakdown")
class_breakdown = error_summary['class_breakdown']
breakdown_df = pd.DataFrame([
    {
        'Class': name,
        'Total Samples': data['total'],
        'Correct': data['correct'],
        'Errors': data['total'] - data['correct'],
        'Error Rate (%)': data['error_rate']
    }
    for name, data in class_breakdown.items()
]).sort_values('Error Rate (%)', ascending=False)

st.dataframe(breakdown_df, use_container_width=True, hide_index=True)

st.markdown("---")

# Section 4: Confidence Distribution
st.header("4. Prediction Confidence Analysis")
st.markdown("""
Distribution of prediction confidence for correct vs incorrect predictions.
Ideally, correct predictions should have high confidence and errors should have low confidence.
""")

try:
    fig = plot_confidence_distribution(
        y_true, y_pred,
        title="Confidence Distribution: Correct vs Incorrect"
    )
    st.plotly_chart(fig, use_container_width=True)
except Exception as e:
    st.warning(f"Could not generate confidence distribution: {e}")

st.markdown("""
**Note**: Since probability scores aren't available, confidence is approximated.
With probability estimates, this would show actual model confidence.
""")

st.markdown("---")

# Section 5: Error Samples
st.header("5. Sample Misclassified Cases")
st.markdown("Examine individual cases where the model made errors.")

try:
    # Load features for error sample display
    # Parse feature type from selected model (e.g., "Random Forest + KNN" -> "Random Forest")
    feature_type = selected_model.split(' + ')[0]
    model_type = selected_model.split(' + ')[1]

    X_full = loader.load_features(feature_type, model_type)
    y_full = loader.load_target_output()

    # Use same train_test_split as evaluation (random_state=42, test_size=0.2)
    from sklearn.model_selection import train_test_split
    _, X_test, _, _ = train_test_split(X_full, y_full, test_size=0.2, random_state=42)

    # Get error samples using test set features
    error_df = get_error_samples(
        X_test, y_true, y_pred,
        feature_names=[f'Feature_{i+1}' for i in range(X_test.shape[1])],
        n_samples=10
    )

    if not error_df.empty:
        st.dataframe(error_df, use_container_width=True, hide_index=True)

        # Feature analysis for errors
        st.subheader("Feature Distribution for Errors")

        col1, col2 = st.columns([1, 3])

        with col1:
            feature_idx = st.selectbox(
                "Select Feature",
                options=list(range(min(20, X_test.shape[1]))),
                format_func=lambda x: f'Feature {x+1}'
            )

        with col2:
            try:
                fig = plot_error_by_feature(
                    X_test, y_true, y_pred, feature_idx,
                    feature_name=f'Feature {feature_idx + 1}',
                    title=f"Feature {feature_idx + 1}: Correct vs Incorrect Predictions"
                )
                st.plotly_chart(fig, use_container_width=True)
            except Exception as e:
                st.warning(f"Could not generate feature analysis: {e}")
    else:
        st.success("No misclassified samples to display!")

except Exception as e:
    st.warning(f"Could not load feature data: {e}")

st.markdown("---")

# Section 6: Actionable Insights
st.header("6. Actionable Insights")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Problem Classes")

    # Find classes with >50% error rate
    problem_classes = [name for name, data in class_breakdown.items()
                       if data['error_rate'] > 50 and data['total'] > 0]

    if problem_classes:
        st.markdown("Classes with error rate >50%:")
        for cls in problem_classes:
            st.markdown(f"- **{cls}**: {class_breakdown[cls]['error_rate']:.1f}% errors ({class_breakdown[cls]['total']} samples)")

        st.markdown("""
        **Recommendations:**
        - These are likely minority classes with few training samples
        - Consider SMOTE or other oversampling techniques
        - Try cost-sensitive learning with higher weights
        - Collect more data for these classes if possible
        """)
    else:
        st.success("No classes have >50% error rate.")

with col2:
    st.subheader("Common Confusion Patterns")

    if top_errors:
        st.markdown("Most confused class pairs:")
        for i, err in enumerate(top_errors[:3], 1):
            st.markdown(f"{i}. **{err['True Class']}** often misclassified as **{err['Predicted As']}** ({err['Count']} times)")

        st.markdown("""
        **Recommendations:**
        - These classes may have similar ECG patterns
        - Consider adding features that distinguish them
        - Review clinical criteria for these classes
        - May benefit from hierarchical classification
        """)
    else:
        st.success("No significant confusion patterns detected.")

# Sidebar stats
st.sidebar.markdown("---")
st.sidebar.subheader("Quick Stats")
st.sidebar.markdown(f"""
- **Model**: {selected_model.split(' + ')[1]}
- **Features**: {selected_model.split(' + ')[0]}
- **Accuracy**: {error_summary['accuracy']:.1f}%
- **Total Errors**: {error_summary['incorrect']}
""")

st.sidebar.markdown("---")
st.sidebar.subheader("Error Thresholds")
st.sidebar.markdown("""
- **Good**: <20% error rate
- **Fair**: 20-50% error rate
- **Poor**: >50% error rate
""")
