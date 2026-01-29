"""Confusion matrix visualization."""
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.figure_factory as ff
import plotly.express as px
import numpy as np
from sklearn.metrics import confusion_matrix
from .config import CLASS_LABELS, CLASS_LABELS_SHORT

def plot_confusion_matrix_matplotlib(y_true, y_pred, normalize=True, save_path=None, title=None):
    """Create confusion matrix heatmap using matplotlib/seaborn."""
    # Get unique classes
    classes = sorted(list(set(y_true) | set(y_pred)))
    labels = [CLASS_LABELS_SHORT.get(c, f'Class {c}') for c in classes]

    # Compute confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=classes)

    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1, keepdims=True)
        cm = np.nan_to_num(cm)  # Handle division by zero
        fmt = '.2f'
        vmax = 1.0
    else:
        fmt = 'd'
        vmax = None

    fig, ax = plt.subplots(figsize=(12, 10))

    sns.heatmap(cm, annot=True, fmt=fmt, cmap='Blues',
                xticklabels=labels, yticklabels=labels,
                ax=ax, vmax=vmax, cbar_kws={'label': 'Proportion' if normalize else 'Count'})

    ax.set_xlabel('Predicted Class', fontsize=12)
    ax.set_ylabel('True Class', fontsize=12)
    ax.set_title(title or 'Confusion Matrix', fontsize=14)

    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')

    return fig

def plot_confusion_matrix_plotly(y_true, y_pred, normalize=True, title=None):
    """Create interactive confusion matrix using Plotly."""
    classes = sorted(list(set(y_true) | set(y_pred)))
    labels = [CLASS_LABELS_SHORT.get(c, f'Class {c}') for c in classes]

    cm = confusion_matrix(y_true, y_pred, labels=classes)

    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1, keepdims=True)
        cm = np.nan_to_num(cm)

    # Create annotation text
    annotations = []
    for i, row in enumerate(cm):
        for j, val in enumerate(row):
            if normalize:
                text = f'{val:.2f}'
            else:
                text = str(int(val))
            annotations.append(text)

    fig = px.imshow(
        cm,
        labels=dict(x="Predicted Class", y="True Class", color="Proportion" if normalize else "Count"),
        x=labels,
        y=labels,
        color_continuous_scale='Blues',
        title=title or 'Confusion Matrix'
    )

    # Add text annotations
    for i in range(len(labels)):
        for j in range(len(labels)):
            val = cm[i, j]
            text = f'{val:.2f}' if normalize else str(int(val))
            fig.add_annotation(
                x=j, y=i,
                text=text,
                showarrow=False,
                font=dict(color='white' if val > 0.5 else 'black', size=10)
            )

    fig.update_layout(height=600)
    return fig

def get_classification_report(y_true, y_pred):
    """Get per-class precision, recall, and F1 scores."""
    from sklearn.metrics import classification_report
    classes = sorted(list(set(y_true) | set(y_pred)))
    target_names = [CLASS_LABELS_SHORT.get(c, f'Class {c}') for c in classes]
    return classification_report(y_true, y_pred, labels=classes,
                                  target_names=target_names, output_dict=True)

def plot_per_class_metrics_plotly(y_true, y_pred, title=None):
    """Plot precision/recall/F1 per class using Plotly."""
    report = get_classification_report(y_true, y_pred)

    # Extract per-class metrics (exclude averages)
    classes = [k for k in report.keys() if k not in ['accuracy', 'macro avg', 'weighted avg']]

    precision = [report[c]['precision'] for c in classes]
    recall = [report[c]['recall'] for c in classes]
    f1 = [report[c]['f1-score'] for c in classes]

    import plotly.graph_objects as go

    fig = go.Figure()

    fig.add_trace(go.Bar(name='Precision', x=classes, y=precision, marker_color='#3498db'))
    fig.add_trace(go.Bar(name='Recall', x=classes, y=recall, marker_color='#2ecc71'))
    fig.add_trace(go.Bar(name='F1-Score', x=classes, y=f1, marker_color='#e74c3c'))

    fig.update_layout(
        title=title or 'Per-Class Performance Metrics',
        xaxis_title='Arrhythmia Class',
        yaxis_title='Score',
        barmode='group',
        height=500,
        yaxis=dict(range=[0, 1.05])
    )

    return fig
