"""
Dataset Overview Page: Feature statistics, distributions, and correlations.
"""
import streamlit as st
import sys
import os
import pandas as pd
import numpy as np

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)

from visualizations.data_loader import DataLoader
from visualizations.advanced_charts import (
    plot_feature_correlation_heatmap,
    plot_feature_distribution_histograms,
    HEALTHCARE_COLORS
)
from visualizations.config import CLASS_LABELS

st.set_page_config(page_title="Dataset Overview", page_icon="bar_chart", layout="wide")

# Custom CSS for healthcare theme cards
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
        font-size: 1.2rem;
    }
    .metric-card p {
        color: #262730;
        font-size: 2rem;
        font-weight: bold;
        margin: 0.5rem 0 0 0;
    }
    .success-card {
        border-left-color: #28A745;
    }
    .success-card h3 {
        color: #28A745;
    }
    .warning-card {
        border-left-color: #FFC107;
    }
    .warning-card h3 {
        color: #856404;
    }
    .info-card {
        border-left-color: #17A2B8;
    }
    .info-card h3 {
        color: #17A2B8;
    }
</style>
""", unsafe_allow_html=True)

st.title("Dataset Overview")
st.markdown("Explore the cardiac arrhythmia dataset characteristics, feature statistics, and correlations.")

# Initialize data loader
loader = DataLoader()

# Load data
try:
    original_features = loader.load_original_features()
    targets = loader.load_target_output()
    class_distribution = loader.get_class_distribution()
except Exception as e:
    st.error(f"Error loading data: {e}")
    st.stop()

st.markdown("---")

# Dataset Summary Cards
st.header("1. Dataset Summary")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown(f"""
    <div class="metric-card">
        <h3>Total Samples</h3>
        <p>{original_features.shape[0]}</p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown(f"""
    <div class="metric-card success-card">
        <h3>Total Features</h3>
        <p>{original_features.shape[1]}</p>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown(f"""
    <div class="metric-card info-card">
        <h3>Number of Classes</h3>
        <p>{len(np.unique(targets))}</p>
    </div>
    """, unsafe_allow_html=True)

with col4:
    # Check for missing values
    missing_count = np.isnan(original_features).sum()
    card_class = "warning-card" if missing_count > 0 else "success-card"
    st.markdown(f"""
    <div class="metric-card {card_class}">
        <h3>Missing Values</h3>
        <p>{missing_count}</p>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")

# Feature Statistics Table
st.header("2. Feature Statistics")
st.markdown("Summary statistics for all 278 ECG features.")

# Compute statistics
feature_df = pd.DataFrame(original_features)
feature_df.columns = [f'Feature_{i+1}' for i in range(feature_df.shape[1])]

# Create statistics dataframe
stats_df = pd.DataFrame({
    'Feature': feature_df.columns,
    'Mean': feature_df.mean().values,
    'Std': feature_df.std().values,
    'Min': feature_df.min().values,
    'Max': feature_df.max().values,
    'Median': feature_df.median().values,
    'Non-Zero %': ((feature_df != 0).sum() / len(feature_df) * 100).values
})

# Round numeric columns
for col in ['Mean', 'Std', 'Min', 'Max', 'Median', 'Non-Zero %']:
    stats_df[col] = stats_df[col].round(3)

# Display options
col1, col2 = st.columns([1, 3])

with col1:
    show_all = st.checkbox("Show all features", value=False)
    sort_by = st.selectbox("Sort by", ['Feature', 'Mean', 'Std', 'Non-Zero %'])
    ascending = st.checkbox("Ascending order", value=True)

with col2:
    if not show_all:
        st.info("Showing first 50 features. Check 'Show all features' to see all 278.")

# Sort and display
display_df = stats_df.sort_values(sort_by, ascending=ascending)
if not show_all:
    display_df = display_df.head(50)

st.dataframe(display_df, use_container_width=True, hide_index=True)

st.markdown("---")

# Feature Distributions
st.header("3. Feature Distributions")
st.markdown("Histograms of the features with highest variance.")

n_features = st.slider("Number of features to display", min_value=3, max_value=12, value=6)

try:
    fig = plot_feature_distribution_histograms(
        original_features,
        feature_names=[f'Feature {i+1}' for i in range(original_features.shape[1])],
        n_features=n_features,
        title="Distribution of Top Variance Features"
    )
    st.plotly_chart(fig, use_container_width=True)
except Exception as e:
    st.warning(f"Could not generate distribution plots: {e}")

st.markdown("---")

# Correlation Heatmap
st.header("4. Feature Correlation Heatmap")
st.markdown("Correlation matrix of the top correlated features.")

top_n_corr = st.slider("Number of features for correlation analysis", min_value=10, max_value=30, value=20)

try:
    fig = plot_feature_correlation_heatmap(
        original_features,
        feature_names=[f'F{i+1}' for i in range(original_features.shape[1])],
        top_n=top_n_corr,
        title=f"Correlation Heatmap (Top {top_n_corr} Features)"
    )
    st.plotly_chart(fig, use_container_width=True)
except Exception as e:
    st.warning(f"Could not generate correlation heatmap: {e}")

st.markdown("""
**Interpreting the Heatmap:**
- **Dark blue**: Strong positive correlation
- **Dark red**: Strong negative correlation
- **White/Light**: Weak or no correlation
- Highly correlated features may be redundant and candidates for feature selection
""")

st.markdown("---")

# Class-wise Feature Analysis
st.header("5. Class-wise Analysis")
st.markdown("Compare feature statistics across different arrhythmia classes.")

# Class selector
selected_classes = st.multiselect(
    "Select classes to compare",
    options=list(CLASS_LABELS.keys()),
    default=[1, 2],  # Normal and CAD
    format_func=lambda x: CLASS_LABELS.get(x, f'Class {x}')
)

if len(selected_classes) >= 2:
    # Select a feature to compare
    feature_idx = st.selectbox(
        "Select feature to compare",
        options=list(range(min(50, original_features.shape[1]))),
        format_func=lambda x: f'Feature {x+1}'
    )

    # Create comparison data
    import plotly.graph_objects as go

    fig = go.Figure()

    for cls in selected_classes:
        mask = targets == cls
        class_data = original_features[mask, feature_idx]
        class_name = CLASS_LABELS.get(cls, f'Class {cls}')

        fig.add_trace(go.Histogram(
            x=class_data,
            name=class_name,
            opacity=0.7,
            nbinsx=20
        ))

    fig.update_layout(
        title=f'Feature {feature_idx + 1} Distribution by Class',
        xaxis_title=f'Feature {feature_idx + 1} Value',
        yaxis_title='Count',
        barmode='overlay',
        height=400
    )

    st.plotly_chart(fig, use_container_width=True)

    # Show statistics table for selected classes
    st.subheader("Class Statistics Comparison")
    class_stats = []
    for cls in selected_classes:
        mask = targets == cls
        class_data = original_features[mask, feature_idx]
        class_stats.append({
            'Class': CLASS_LABELS.get(cls, f'Class {cls}'),
            'Count': int(mask.sum()),
            'Mean': round(class_data.mean(), 3),
            'Std': round(class_data.std(), 3),
            'Min': round(class_data.min(), 3),
            'Max': round(class_data.max(), 3)
        })

    st.dataframe(pd.DataFrame(class_stats), use_container_width=True, hide_index=True)
else:
    st.info("Select at least 2 classes to compare.")

st.markdown("---")

# Data Quality Summary
st.header("6. Data Quality Summary")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Feature Coverage")

    # Calculate non-zero coverage per feature
    non_zero_pct = (original_features != 0).sum(axis=0) / original_features.shape[0] * 100

    coverage_stats = {
        'Full Coverage (100%)': int((non_zero_pct == 100).sum()),
        'High Coverage (>90%)': int((non_zero_pct > 90).sum()),
        'Medium Coverage (50-90%)': int(((non_zero_pct >= 50) & (non_zero_pct <= 90)).sum()),
        'Low Coverage (<50%)': int((non_zero_pct < 50).sum())
    }

    for label, count in coverage_stats.items():
        pct = count / len(non_zero_pct) * 100
        st.write(f"- **{label}**: {count} features ({pct:.1f}%)")

with col2:
    st.subheader("Class Balance")

    # Show imbalance metrics
    class_counts = class_distribution['count'].values
    max_count = class_counts.max()
    min_count = class_counts.min()

    st.write(f"- **Majority class size**: {max_count} samples")
    st.write(f"- **Minority class size**: {min_count} samples")
    st.write(f"- **Imbalance ratio**: {max_count / min_count:.1f}x")
    st.write(f"- **Recommendation**: Consider using class weights or oversampling techniques")

# Sidebar information
st.sidebar.markdown("---")
st.sidebar.subheader("Dataset Info")
st.sidebar.markdown(f"""
- **Source**: UCI Arrhythmia Dataset
- **Samples**: {original_features.shape[0]}
- **Features**: {original_features.shape[1]}
- **Classes**: {len(np.unique(targets))}
- **Task**: Multi-class Classification
""")

st.sidebar.markdown("---")
st.sidebar.subheader("Feature Types")
st.sidebar.markdown("""
The 278 features include:
- Age, Sex, Height, Weight
- QRS duration
- P-R interval
- Q-T interval
- T interval
- P interval
- Heart rate
- Various ECG channel measurements
""")
