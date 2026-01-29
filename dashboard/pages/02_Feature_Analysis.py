"""
Feature Analysis Page: PCA variance, feature importance, t-SNE visualization, and class-wise analysis.
"""
import streamlit as st
import sys
import os
import numpy as np

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)

from visualizations.feature_importance import (
    plot_feature_importance_plotly,
    get_feature_importance_stats,
    plot_importance_distribution_plotly
)
from visualizations.pca_analysis import (
    plot_pca_scree_plotly,
    get_pca_statistics
)
from visualizations.data_loader import DataLoader
from visualizations.dimensionality_viz import (
    plot_tsne_scatter,
    plot_pca_scatter,
    plot_3d_scatter,
    plot_feature_importance,
    plot_feature_importance_cumulative,
    plot_feature_boxplots,
    plot_parallel_coordinates
)

st.set_page_config(page_title="Feature Analysis", page_icon="bar_chart", layout="wide")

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
</style>
""", unsafe_allow_html=True)

st.title("Feature Analysis")
st.markdown("Analyze feature reduction techniques, dimensionality visualization, and feature importance.")

# Load data
loader = DataLoader()

# Create tabs for different analysis types
tab1, tab2, tab3, tab4 = st.tabs([
    "PCA Analysis",
    "Feature Importance",
    "Dimensionality Visualization",
    "Class-wise Feature Analysis"
])

# ============ TAB 1: PCA Analysis ============
with tab1:
    st.header("1. PCA Variance Analysis")
    st.markdown("""
    Principal Component Analysis (PCA) reduces the original 278 ECG features to 50 principal components.
    This visualization shows how much variance each component captures.
    """)

    col1, col2 = st.columns([3, 1])

    with col1:
        with st.spinner("Computing PCA..."):
            fig = plot_pca_scree_plotly(n_components=50)
            st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("PCA Statistics")
        stats = get_pca_statistics(n_components=50)

        st.metric("Components Used", stats['n_components'])
        st.metric("Total Variance Explained", f"{stats['total_variance_explained']:.1f}%")
        st.metric("First Component", f"{stats['variance_first_component']:.1f}%")
        st.metric("Top 10 Components", f"{stats['variance_top_10']:.1f}%")
        st.metric("Components for 90%", stats['components_for_90_pct'])
        st.metric("Components for 95%", stats['components_for_95_pct'])

    st.markdown("""
    **Key Insight**: The first few principal components capture most of the variance,
    justifying the dimensionality reduction from 278 to 50 features.
    """)

# ============ TAB 2: Feature Importance ============
with tab2:
    st.header("2. Random Forest Feature Importance")
    st.markdown("""
    Random Forest feature selection identifies the most predictive ECG features.
    Features are ranked by their importance score.
    """)

    # Slider for number of features
    top_n = st.slider("Number of top features to display", min_value=10, max_value=50, value=30)

    col1, col2 = st.columns([3, 1])

    with col1:
        fig = plot_feature_importance_plotly(top_n=top_n)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Importance Statistics")
        stats = get_feature_importance_stats()

        st.metric("Total Features", stats['total_features'])
        st.metric("Selected Features", stats['selected_features'])
        st.metric("Features with Zero Importance", stats['features_with_zero'])
        st.metric("Top Feature", f"Feature {stats['top_feature_idx']}")
        st.metric("Max Importance", f"{stats['top_feature_importance']:.4f}")

    st.markdown("---")

    # Feature Importance Distribution
    st.subheader("Feature Importance Distribution")
    st.markdown("""
    This histogram shows the distribution of importance scores across all 278 features.
    """)

    fig = plot_importance_distribution_plotly()
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # Cumulative Feature Importance
    st.subheader("Cumulative Feature Importance")
    st.markdown("How many features are needed to capture most of the predictive power?")

    try:
        X = loader.load_original_features()
        y = loader.load_target_output()

        fig, n_80, n_90 = plot_feature_importance_cumulative(
            X, y,
            feature_names=[f'F{i+1}' for i in range(X.shape[1])],
            title="Cumulative Feature Importance"
        )
        st.plotly_chart(fig, use_container_width=True)

        col1, col2 = st.columns(2)
        with col1:
            st.info(f"**{n_80} features** capture 80% of total importance")
        with col2:
            st.info(f"**{n_90} features** capture 90% of total importance")
    except Exception as e:
        st.warning(f"Could not compute cumulative importance: {e}")

# ============ TAB 3: Dimensionality Visualization ============
with tab3:
    st.header("3. Dimensionality Visualization")
    st.markdown("""
    Visualize high-dimensional data in 2D/3D using t-SNE and PCA.
    These plots help understand how well classes are separated in feature space.
    """)

    # Load data
    try:
        X = loader.load_original_features()
        y = loader.load_target_output()
    except Exception as e:
        st.error(f"Could not load data: {e}")
        st.stop()

    viz_type = st.radio(
        "Visualization Method",
        ["2D PCA", "2D t-SNE", "3D PCA", "3D t-SNE"],
        horizontal=True
    )

    if "t-SNE" in viz_type:
        perplexity = st.slider("t-SNE Perplexity", min_value=5, max_value=50, value=30)

    with st.spinner(f"Computing {viz_type}... (this may take a moment for t-SNE)"):
        try:
            if viz_type == "2D PCA":
                fig, var_exp = plot_pca_scatter(X, y, title="PCA 2D Projection")
                st.plotly_chart(fig, use_container_width=True)
                st.info(f"First 2 components explain {sum(var_exp)*100:.1f}% of variance")

            elif viz_type == "2D t-SNE":
                fig = plot_tsne_scatter(X, y, perplexity=perplexity, title="t-SNE 2D Projection")
                st.plotly_chart(fig, use_container_width=True)

            elif viz_type == "3D PCA":
                fig = plot_3d_scatter(X, y, method='pca', title="PCA 3D Projection")
                st.plotly_chart(fig, use_container_width=True)

            elif viz_type == "3D t-SNE":
                fig = plot_3d_scatter(X, y, method='tsne', title="t-SNE 3D Projection")
                st.plotly_chart(fig, use_container_width=True)

        except Exception as e:
            st.warning(f"Could not generate visualization: {e}")

    st.markdown("""
    **Interpretation:**
    - **Tight clusters** → Classes are well-separated, easier to classify
    - **Overlapping regions** → Classes are similar, harder to distinguish
    - **Outliers** → Potential anomalies or data quality issues

    **t-SNE vs PCA:**
    - PCA preserves global structure and variance
    - t-SNE preserves local structure and reveals clusters
    """)

    st.markdown("---")

    # Parallel Coordinates
    st.subheader("Parallel Coordinates Plot")
    st.markdown("Multi-dimensional view of feature values colored by class.")

    try:
        fig = plot_parallel_coordinates(
            X, y,
            feature_names=[f'F{i+1}' for i in range(X.shape[1])],
            title="Parallel Coordinates (Top 8 Features by Variance)"
        )
        st.plotly_chart(fig, use_container_width=True)
    except Exception as e:
        st.warning(f"Could not generate parallel coordinates: {e}")

# ============ TAB 4: Class-wise Feature Analysis ============
with tab4:
    st.header("4. Class-wise Feature Analysis")
    st.markdown("""
    Compare how feature values differ across arrhythmia classes.
    This helps identify which features discriminate between classes.
    """)

    try:
        X = loader.load_original_features()
        y = loader.load_target_output()
    except Exception as e:
        st.error(f"Could not load data: {e}")
        st.stop()

    st.subheader("Feature Box Plots by Class")
    st.markdown("Distribution of top variance features across different arrhythmia types.")

    try:
        fig = plot_feature_boxplots(
            X, y,
            feature_names=[f'Feature {i+1}' for i in range(X.shape[1])],
            title="Top 6 Features by Variance"
        )
        st.plotly_chart(fig, use_container_width=True)
    except Exception as e:
        st.warning(f"Could not generate box plots: {e}")

    st.markdown("""
    **Interpretation:**
    - **Non-overlapping boxes** → Feature discriminates well between classes
    - **Similar distributions** → Feature doesn't help distinguish classes
    - **Outliers** → Unusual values that may need investigation
    """)

    st.markdown("---")

    # Class-specific Feature Importance
    st.subheader("Feature Importance for Classification")
    st.markdown("Which features are most important for distinguishing arrhythmia types?")

    try:
        fig = plot_feature_importance(
            X, y,
            feature_names=[f'F{i+1}' for i in range(X.shape[1])],
            top_n=20,
            title="Top 20 Most Important Features"
        )
        st.plotly_chart(fig, use_container_width=True)
    except Exception as e:
        st.warning(f"Could not compute feature importance: {e}")

st.markdown("---")

# Comparison Section
st.header("5. PCA vs Random Forest Comparison")

col1, col2 = st.columns(2)

with col1:
    st.subheader("PCA")
    st.markdown("""
    **Approach**: Linear transformation

    **Pros**:
    - Captures maximum variance
    - Components are orthogonal
    - No feature selection bias

    **Cons**:
    - Components are not interpretable
    - May miss non-linear relationships

    **Features**: 50 principal components
    """)

with col2:
    st.subheader("Random Forest Selection")
    st.markdown("""
    **Approach**: Importance-based selection

    **Pros**:
    - Original features are preserved
    - Clinically interpretable
    - Captures non-linear importance

    **Cons**:
    - May introduce selection bias
    - Correlated features may be excluded

    **Features**: ~70 selected features
    """)

# Sidebar info
st.sidebar.markdown("---")
st.sidebar.subheader("Quick Reference")
st.sidebar.markdown("""
**t-SNE Perplexity:**
- Low (5-10): Local structure
- Medium (30): Balanced
- High (50): Global structure

**Feature Importance:**
Higher scores = more predictive
""")
