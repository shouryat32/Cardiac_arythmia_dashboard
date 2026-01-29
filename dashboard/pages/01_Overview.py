"""
Overview Page: Class distribution and model comparison.
"""
import streamlit as st
import sys
import os

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)

from visualizations.class_distribution import (
    plot_class_distribution_plotly,
    get_class_statistics
)
from visualizations.model_comparison import (
    plot_model_comparison_plotly,
    plot_overfitting_analysis,
    load_model_results
)
from visualizations.advanced_charts import (
    plot_class_distribution_pie,
    plot_model_comparison_heatmap,
    plot_model_radar_chart,
    create_metric_card_data
)
from visualizations.data_loader import DataLoader

st.set_page_config(page_title="Overview", page_icon="chart_with_upwards_trend", layout="wide")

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
    .info-border { border-left-color: #17A2B8; }
    .info-border h3 { color: #17A2B8; }
</style>
""", unsafe_allow_html=True)

st.title("Overview")
st.markdown("Explore the dataset characteristics and compare model performance.")

# Class Distribution Section
st.header("1. Class Distribution")
st.markdown("""
The cardiac arrhythmia dataset is **highly imbalanced**, with the Normal class dominating.
This visualization shows the distribution of all 13 arrhythmia classes.
""")

# Load class distribution data
loader = DataLoader()
class_dist_df = loader.get_class_distribution()

# Create tabs for bar chart and pie chart
tab1, tab2 = st.tabs(["Bar Chart", "Pie Chart"])

with tab1:
    col1, col2 = st.columns([2, 1])

    with col1:
        fig = plot_class_distribution_plotly()
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Statistics")
        stats = get_class_statistics()

        st.metric("Total Samples", stats['total_samples'])
        st.metric("Number of Classes", stats['num_classes'])
        st.metric("Majority Class", f"{stats['majority_class']} ({stats['majority_pct']:.1f}%)")
        st.metric("Minority Class", f"{stats['minority_class']} ({stats['minority_pct']:.1f}%)")
        st.metric("Imbalance Ratio", f"{stats['imbalance_ratio']:.1f}x")

with tab2:
    col1, col2 = st.columns([2, 1])

    with col1:
        # Create pie chart from class distribution
        class_counts = dict(zip(class_dist_df['class_name'], class_dist_df['count']))
        fig = plot_class_distribution_pie(class_counts, title="Class Distribution (Percentage)")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Class Breakdown")
        stats = get_class_statistics()

        # Display each class percentage
        total = class_dist_df['count'].sum()
        for _, row in class_dist_df.iterrows():
            pct = row['count'] / total * 100
            st.write(f"**{row['class_name']}**: {row['count']} ({pct:.1f}%)")

st.markdown("---")

# Model Comparison Section
st.header("2. Model Comparison")

results = load_model_results()

if results is None:
    st.warning("""
    No model results found. Please run the evaluation script first:
    ```bash
    python run_evaluation.py
    ```
    """)
else:
    st.markdown("""
    Compare the performance of all 8 model combinations (2 feature reduction methods x 4 classifiers).
    """)

    # Performance Summary Cards
    st.subheader("Performance Summary")

    metric_data = create_metric_card_data(results)

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <h3>Best Model</h3>
            <p>{metric_data['best_model'].split(' + ')[1]}</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="metric-card success-border">
            <h3>Best Accuracy</h3>
            <p>{metric_data['best_accuracy']:.1f}%</p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
        <div class="metric-card info-border">
            <h3>Average Accuracy</h3>
            <p>{metric_data['avg_accuracy']:.1f}%</p>
        </div>
        """, unsafe_allow_html=True)

    with col4:
        st.markdown(f"""
        <div class="metric-card warning-border">
            <h3>Best F1 Score</h3>
            <p>{metric_data['best_f1_score']:.1f}%</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    # Model comparison visualizations with tabs
    st.subheader("Model Performance Visualizations")

    viz_tab1, viz_tab2, viz_tab3 = st.tabs(["Bar Chart", "Heatmap", "Radar Chart"])

    with viz_tab1:
        fig = plot_model_comparison_plotly(results)
        st.plotly_chart(fig, use_container_width=True)

    with viz_tab2:
        st.markdown("""
        The heatmap shows performance across 4 metrics (Accuracy, Precision, Recall, F1-Score)
        for all model combinations.
        """)
        try:
            fig = plot_model_comparison_heatmap(results, title="Model Performance Heatmap")
            st.plotly_chart(fig, use_container_width=True)
        except Exception as e:
            st.warning(f"Could not generate heatmap: {e}")

    with viz_tab3:
        st.markdown("""
        The radar chart compares the top 4 models across multiple performance metrics,
        showing their relative strengths and weaknesses.
        """)
        try:
            fig = plot_model_radar_chart(results, top_n=4, title="Top 4 Models Comparison")
            st.plotly_chart(fig, use_container_width=True)
        except Exception as e:
            st.warning(f"Could not generate radar chart: {e}")

    # Overfitting analysis
    st.markdown("---")
    st.subheader("3. Overfitting Analysis")
    st.markdown("""
    This scatter plot shows training vs test accuracy for each model.
    Points far from the diagonal line indicate overfitting (high training, low test accuracy).
    """)

    fig = plot_overfitting_analysis(results)
    st.plotly_chart(fig, use_container_width=True)

    # Detailed table
    st.subheader("Detailed Results")

    import pandas as pd
    df = pd.DataFrame([
        {
            'Model': k,
            'Feature Reduction': k.split(' + ')[0],
            'Classifier': k.split(' + ')[1],
            'Train Accuracy (%)': v['train_accuracy'],
            'Test Accuracy (%)': v['test_accuracy'],
            'Gap (%)': round(v['train_accuracy'] - v['test_accuracy'], 2)
        }
        for k, v in results.items() if 'error' not in v
    ])

    st.dataframe(
        df.sort_values('Test Accuracy (%)', ascending=False),
        use_container_width=True,
        hide_index=True
    )
