"""Feature importance visualization."""
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np
from .data_loader import DataLoader

def plot_feature_importance_matplotlib(top_n=30, save_path=None):
    """Create feature importance bar chart using matplotlib."""
    loader = DataLoader()
    importance = loader.load_feature_importance()

    # Create feature indices and sort by importance
    feature_indices = np.arange(len(importance))
    sorted_idx = np.argsort(importance)[::-1][:top_n]

    top_importance = importance[sorted_idx]
    top_features = [f'Feature {i}' for i in sorted_idx]

    fig, ax = plt.subplots(figsize=(12, 10))

    colors = plt.cm.Blues(np.linspace(0.4, 0.9, top_n))[::-1]
    bars = ax.barh(range(top_n), top_importance[::-1], color=colors)

    ax.set_yticks(range(top_n))
    ax.set_yticklabels(top_features[::-1])
    ax.set_xlabel('Feature Importance Score', fontsize=12)
    ax.set_ylabel('Feature', fontsize=12)
    ax.set_title(f'Top {top_n} Most Important Features\n(Random Forest Feature Selection)', fontsize=14)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')

    return fig

def plot_feature_importance_plotly(top_n=30):
    """Create interactive feature importance chart using Plotly."""
    loader = DataLoader()
    importance = loader.load_feature_importance()

    # Create DataFrame with all features
    df = pd.DataFrame({
        'feature_id': range(len(importance)),
        'feature_name': [f'Feature {i}' for i in range(len(importance))],
        'importance': importance
    })

    # Sort and get top N
    df_top = df.nlargest(top_n, 'importance')

    fig = px.bar(
        df_top,
        y='feature_name',
        x='importance',
        orientation='h',
        title=f'Top {top_n} Most Important Features (Random Forest)',
        labels={'importance': 'Importance Score', 'feature_name': 'Feature'},
        color='importance',
        color_continuous_scale='Blues'
    )

    fig.update_layout(
        height=600,
        yaxis={'categoryorder': 'total ascending'},
        showlegend=False
    )

    return fig

def get_feature_importance_stats():
    """Get summary statistics about feature importance."""
    loader = DataLoader()
    importance = loader.load_feature_importance()

    # Features selected by RF (threshold: importance * 1000 >= 4.5)
    threshold = 4.5 / 1000
    selected_mask = importance >= threshold
    selected_count = np.sum(selected_mask)

    stats = {
        'total_features': len(importance),
        'selected_features': int(selected_count),
        'max_importance': float(np.max(importance)),
        'min_importance': float(np.min(importance)),
        'mean_importance': float(np.mean(importance)),
        'features_with_zero': int(np.sum(importance == 0)),
        'top_feature_idx': int(np.argmax(importance)),
        'top_feature_importance': float(np.max(importance))
    }
    return stats

def plot_importance_distribution_plotly():
    """Plot histogram of feature importance scores."""
    loader = DataLoader()
    importance = loader.load_feature_importance()

    fig = px.histogram(
        x=importance,
        nbins=50,
        title='Distribution of Feature Importance Scores',
        labels={'x': 'Importance Score', 'count': 'Number of Features'}
    )

    # Add threshold line
    threshold = 4.5 / 1000
    fig.add_vline(x=threshold, line_dash="dash", line_color="red",
                   annotation_text=f"Selection Threshold ({threshold:.4f})")

    fig.update_layout(height=400)

    return fig
