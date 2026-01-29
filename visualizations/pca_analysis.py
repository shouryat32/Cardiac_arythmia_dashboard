"""PCA variance analysis visualization."""
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import numpy as np
from sklearn.decomposition import PCA
from .data_loader import DataLoader

def compute_pca_variance(n_components=50):
    """Compute PCA and return explained variance ratios."""
    loader = DataLoader()
    X = loader.load_original_features()

    pca = PCA(n_components=n_components)
    pca.fit(X)

    return pca.explained_variance_ratio_, pca.explained_variance_

def plot_pca_scree_matplotlib(n_components=50, save_path=None):
    """Create PCA scree plot using matplotlib."""
    variance_ratio, _ = compute_pca_variance(n_components)
    cumulative_variance = np.cumsum(variance_ratio)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Individual variance
    ax1.bar(range(1, len(variance_ratio) + 1), variance_ratio * 100, color='#3498db', alpha=0.7)
    ax1.set_xlabel('Principal Component', fontsize=12)
    ax1.set_ylabel('Variance Explained (%)', fontsize=12)
    ax1.set_title('Individual Variance Explained by Each Component', fontsize=12)
    ax1.set_xticks(range(1, len(variance_ratio) + 1, 5))

    # Cumulative variance
    ax2.plot(range(1, len(cumulative_variance) + 1), cumulative_variance * 100,
             'b-o', markersize=4, linewidth=2, color='#2ecc71')
    ax2.axhline(y=95, color='r', linestyle='--', label='95% threshold')
    ax2.axhline(y=90, color='orange', linestyle='--', label='90% threshold')
    ax2.fill_between(range(1, len(cumulative_variance) + 1), cumulative_variance * 100,
                      alpha=0.3, color='#2ecc71')
    ax2.set_xlabel('Number of Components', fontsize=12)
    ax2.set_ylabel('Cumulative Variance Explained (%)', fontsize=12)
    ax2.set_title('Cumulative Variance Explained', fontsize=12)
    ax2.legend()
    ax2.set_xticks(range(1, len(cumulative_variance) + 1, 5))

    plt.suptitle('PCA Analysis: Variance Explained by 50 Principal Components', fontsize=14, y=1.02)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')

    return fig

def plot_pca_scree_plotly(n_components=50):
    """Create interactive PCA scree plot using Plotly."""
    variance_ratio, _ = compute_pca_variance(n_components)
    cumulative_variance = np.cumsum(variance_ratio)

    fig = go.Figure()

    # Individual variance bars
    fig.add_trace(go.Bar(
        x=list(range(1, len(variance_ratio) + 1)),
        y=variance_ratio * 100,
        name='Individual Variance',
        marker_color='#3498db',
        opacity=0.7
    ))

    # Cumulative variance line
    fig.add_trace(go.Scatter(
        x=list(range(1, len(cumulative_variance) + 1)),
        y=cumulative_variance * 100,
        name='Cumulative Variance',
        mode='lines+markers',
        marker=dict(size=6),
        line=dict(color='#2ecc71', width=2)
    ))

    # Threshold lines
    fig.add_hline(y=95, line_dash="dash", line_color="red",
                   annotation_text="95% threshold")
    fig.add_hline(y=90, line_dash="dash", line_color="orange",
                   annotation_text="90% threshold")

    fig.update_layout(
        title='PCA Scree Plot: Variance Explained by Principal Components',
        xaxis_title='Principal Component',
        yaxis_title='Variance Explained (%)',
        height=500,
        showlegend=True,
        legend=dict(x=0.7, y=0.3)
    )

    return fig

def get_pca_statistics(n_components=50):
    """Get PCA summary statistics."""
    variance_ratio, variance = compute_pca_variance(n_components)
    cumulative_variance = np.cumsum(variance_ratio)

    # Find components needed for thresholds
    components_90 = np.argmax(cumulative_variance >= 0.90) + 1
    components_95 = np.argmax(cumulative_variance >= 0.95) + 1

    stats = {
        'n_components': n_components,
        'total_variance_explained': float(cumulative_variance[-1] * 100),
        'variance_first_component': float(variance_ratio[0] * 100),
        'variance_top_10': float(np.sum(variance_ratio[:10]) * 100),
        'components_for_90_pct': int(components_90) if cumulative_variance[components_90-1] >= 0.90 else n_components,
        'components_for_95_pct': int(components_95) if cumulative_variance[components_95-1] >= 0.95 else n_components
    }
    return stats
