"""Class distribution visualization."""
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from .data_loader import DataLoader
from .config import CLASS_COLORS, CLASS_LABELS

def plot_class_distribution_matplotlib(save_path=None):
    """Create class distribution bar chart using matplotlib."""
    loader = DataLoader()
    df = loader.get_class_distribution()

    fig, ax = plt.subplots(figsize=(12, 8))

    colors = [CLASS_COLORS[i % len(CLASS_COLORS)] for i in range(len(df))]
    bars = ax.barh(df['class_name'], df['count'], color=colors)

    ax.set_xlabel('Number of Samples', fontsize=12)
    ax.set_ylabel('Arrhythmia Type', fontsize=12)
    ax.set_title('Class Distribution in Cardiac Arrhythmia Dataset\n(452 patients, 13 classes)', fontsize=14)

    # Add value labels
    for bar, count in zip(bars, df['count']):
        ax.text(bar.get_width() + 2, bar.get_y() + bar.get_height()/2,
                f'{count}', va='center', fontsize=10)

    ax.set_xlim(0, max(df['count']) * 1.15)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')

    return fig

def plot_class_distribution_plotly():
    """Create interactive class distribution chart using Plotly."""
    loader = DataLoader()
    df = loader.get_class_distribution()

    fig = px.bar(
        df,
        y='class_name',
        x='count',
        orientation='h',
        title='Class Distribution in Cardiac Arrhythmia Dataset',
        labels={'count': 'Number of Samples', 'class_name': 'Arrhythmia Type'},
        color='count',
        color_continuous_scale='Blues'
    )

    fig.update_layout(
        height=500,
        showlegend=False,
        yaxis={'categoryorder': 'total ascending'}
    )

    # Add percentage annotations
    total = df['count'].sum()
    fig.update_traces(
        text=[f"{c} ({c/total*100:.1f}%)" for c in df['count']],
        textposition='outside'
    )

    return fig

def get_class_statistics():
    """Get summary statistics about class distribution."""
    loader = DataLoader()
    df = loader.get_class_distribution()
    total = df['count'].sum()

    stats = {
        'total_samples': total,
        'num_classes': len(df),
        'majority_class': df.iloc[0]['class_name'],
        'majority_count': df.iloc[0]['count'],
        'majority_pct': df.iloc[0]['count'] / total * 100,
        'minority_class': df.iloc[-1]['class_name'],
        'minority_count': df.iloc[-1]['count'],
        'minority_pct': df.iloc[-1]['count'] / total * 100,
        'imbalance_ratio': df.iloc[0]['count'] / df.iloc[-1]['count']
    }
    return stats
