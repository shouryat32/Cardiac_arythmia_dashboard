"""Advanced chart visualizations: heatmaps, radar charts, and pie charts."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score
from .config import CLASS_LABELS, CLASS_LABELS_SHORT
from .model_comparison import load_model_results
from .confusion_matrix import get_classification_report


# Healthcare theme colors
HEALTHCARE_COLORS = {
    'primary': '#0066CC',
    'secondary': '#28A745',
    'accent': '#17A2B8',
    'warning': '#FFC107',
    'danger': '#DC3545',
    'light': '#F8F9FA',
    'dark': '#343A40'
}


def plot_class_distribution_pie(class_counts, title="Class Distribution"):
    """
    Create a pie chart showing class distribution.

    Parameters:
    -----------
    class_counts : dict or Series
        Dictionary/Series with class labels as keys and counts as values
    title : str
        Plot title

    Returns:
    --------
    plotly.graph_objects.Figure
    """
    if isinstance(class_counts, pd.Series):
        labels = class_counts.index.tolist()
        values = class_counts.values.tolist()
    else:
        labels = list(class_counts.keys())
        values = list(class_counts.values())

    # Map to short labels if numeric
    if isinstance(labels[0], (int, np.integer)):
        labels = [CLASS_LABELS_SHORT.get(l, f'Class {l}') for l in labels]

    # Custom colors for healthcare theme
    colors = [
        '#0066CC', '#28A745', '#DC3545', '#FFC107', '#17A2B8',
        '#6610F2', '#FD7E14', '#20C997', '#E83E8C', '#6C757D',
        '#007BFF', '#6F42C1', '#343A40'
    ]

    fig = go.Figure(data=[go.Pie(
        labels=labels,
        values=values,
        hole=0.4,
        marker=dict(colors=colors[:len(labels)]),
        textinfo='label+percent',
        textposition='outside',
        pull=[0.05 if i == 0 else 0 for i in range(len(labels))]
    )])

    total = sum(values)
    fig.update_layout(
        title=dict(text=title, font=dict(size=16)),
        annotations=[dict(
            text=f'{total}<br>Samples',
            x=0.5, y=0.5,
            font_size=16,
            showarrow=False
        )],
        height=500,
        showlegend=True,
        legend=dict(
            orientation='v',
            yanchor='middle',
            y=0.5,
            xanchor='left',
            x=1.02
        )
    )

    return fig


def plot_model_comparison_heatmap(results=None, title="Model Performance Heatmap"):
    """
    Create a heatmap comparing models across multiple metrics.

    Parameters:
    -----------
    results : dict, optional
        Model results dictionary
    title : str
        Plot title

    Returns:
    --------
    plotly.graph_objects.Figure
    """
    if results is None:
        results = load_model_results()

    if results is None:
        raise ValueError("No model results found. Run run_evaluation.py first.")

    # Compute metrics for each model
    models = []
    accuracy = []
    precision = []
    recall = []
    f1 = []

    for model_name, data in results.items():
        if 'error' in data:
            continue

        models.append(model_name.split(' + ')[1])  # Just classifier name
        y_true = data['y_true']
        y_pred = data['y_pred']

        accuracy.append(data['test_accuracy'] / 100)
        precision.append(precision_score(y_true, y_pred, average='weighted', zero_division=0))
        recall.append(recall_score(y_true, y_pred, average='weighted', zero_division=0))
        f1.append(f1_score(y_true, y_pred, average='weighted', zero_division=0))

    # Add feature reduction method to model names
    model_labels = []
    for model_name in results.keys():
        if 'error' not in results[model_name]:
            parts = model_name.split(' + ')
            model_labels.append(f"{parts[0][:3]} + {parts[1]}")

    # Create heatmap data
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    z_data = np.array([accuracy, precision, recall, f1])

    # Create annotations
    annotations = []
    for i, metric in enumerate(metrics):
        for j, model in enumerate(model_labels):
            annotations.append(
                dict(
                    x=model,
                    y=metric,
                    text=f'{z_data[i, j]:.3f}',
                    font=dict(color='white' if z_data[i, j] > 0.5 else 'black'),
                    showarrow=False
                )
            )

    fig = go.Figure(data=go.Heatmap(
        z=z_data,
        x=model_labels,
        y=metrics,
        colorscale='Blues',
        zmin=0,
        zmax=1,
        colorbar=dict(title='Score')
    ))

    fig.update_layout(
        title=dict(text=title, font=dict(size=16)),
        xaxis_title='Model',
        yaxis_title='Metric',
        height=400,
        annotations=annotations
    )

    return fig


def plot_model_radar_chart(results=None, top_n=4, title="Model Performance Radar"):
    """
    Create a radar chart comparing top models across metrics.

    Parameters:
    -----------
    results : dict, optional
        Model results dictionary
    top_n : int
        Number of top models to show
    title : str
        Plot title

    Returns:
    --------
    plotly.graph_objects.Figure
    """
    if results is None:
        results = load_model_results()

    if results is None:
        raise ValueError("No model results found. Run run_evaluation.py first.")

    # Compute metrics and sort by accuracy
    model_metrics = []
    for model_name, data in results.items():
        if 'error' in data:
            continue

        y_true = data['y_true']
        y_pred = data['y_pred']

        model_metrics.append({
            'name': model_name,
            'accuracy': data['test_accuracy'] / 100,
            'precision': precision_score(y_true, y_pred, average='weighted', zero_division=0),
            'recall': recall_score(y_true, y_pred, average='weighted', zero_division=0),
            'f1': f1_score(y_true, y_pred, average='weighted', zero_division=0),
            'macro_f1': f1_score(y_true, y_pred, average='macro', zero_division=0)
        })

    # Sort by accuracy and take top N
    model_metrics.sort(key=lambda x: x['accuracy'], reverse=True)
    top_models = model_metrics[:top_n]

    # Categories for radar chart
    categories = ['Accuracy', 'Precision', 'Recall', 'F1 (Weighted)', 'F1 (Macro)']

    # Colors for models
    colors = ['#0066CC', '#28A745', '#FFC107', '#DC3545']

    fig = go.Figure()

    for i, model in enumerate(top_models):
        values = [
            model['accuracy'],
            model['precision'],
            model['recall'],
            model['f1'],
            model['macro_f1']
        ]
        # Close the radar chart
        values.append(values[0])
        cats = categories + [categories[0]]

        fig.add_trace(go.Scatterpolar(
            r=values,
            theta=cats,
            fill='toself',
            fillcolor=f'rgba{tuple(list(int(colors[i].lstrip("#")[j:j+2], 16) for j in (0, 2, 4)) + [0.1])}',
            line=dict(color=colors[i], width=2),
            name=model['name'].split(' + ')[1]  # Just classifier name
        ))

    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 1]
            )
        ),
        title=dict(text=title, font=dict(size=16)),
        height=500,
        legend=dict(
            orientation='h',
            yanchor='bottom',
            y=-0.2,
            xanchor='center',
            x=0.5
        )
    )

    return fig


def plot_feature_correlation_heatmap(features, feature_names=None, top_n=20,
                                      title="Feature Correlation Heatmap"):
    """
    Create a correlation heatmap for top correlated features.

    Parameters:
    -----------
    features : array-like
        Feature matrix (samples x features)
    feature_names : list, optional
        Names of features
    top_n : int
        Number of top correlated feature pairs to highlight
    title : str
        Plot title

    Returns:
    --------
    plotly.graph_objects.Figure
    """
    df = pd.DataFrame(features)

    if feature_names is None:
        feature_names = [f'F{i+1}' for i in range(df.shape[1])]

    df.columns = feature_names

    # Compute correlation matrix
    corr_matrix = df.corr()

    # Select top N features based on variance or correlation strength
    # Get features with highest average absolute correlation
    avg_corr = corr_matrix.abs().mean()
    top_features = avg_corr.nlargest(min(top_n, len(avg_corr))).index.tolist()

    # Subset correlation matrix
    corr_subset = corr_matrix.loc[top_features, top_features]

    # Create annotations
    annotations = []
    for i, row in enumerate(top_features):
        for j, col in enumerate(top_features):
            val = corr_subset.loc[row, col]
            annotations.append(
                dict(
                    x=col,
                    y=row,
                    text=f'{val:.2f}',
                    font=dict(
                        color='white' if abs(val) > 0.5 else 'black',
                        size=8
                    ),
                    showarrow=False
                )
            )

    fig = go.Figure(data=go.Heatmap(
        z=corr_subset.values,
        x=top_features,
        y=top_features,
        colorscale='RdBu_r',
        zmin=-1,
        zmax=1,
        colorbar=dict(title='Correlation')
    ))

    fig.update_layout(
        title=dict(text=title, font=dict(size=16)),
        xaxis=dict(tickangle=45),
        height=600,
        annotations=annotations
    )

    return fig


def plot_feature_distribution_histograms(features, feature_names=None, n_features=6,
                                          title="Feature Distributions"):
    """
    Create histograms for top features.

    Parameters:
    -----------
    features : array-like
        Feature matrix (samples x features)
    feature_names : list, optional
        Names of features
    n_features : int
        Number of features to plot
    title : str
        Plot title

    Returns:
    --------
    plotly.graph_objects.Figure
    """
    df = pd.DataFrame(features)

    if feature_names is None:
        feature_names = [f'Feature {i+1}' for i in range(df.shape[1])]

    df.columns = feature_names[:df.shape[1]]

    # Select features with highest variance
    variances = df.var()
    top_features = variances.nlargest(min(n_features, len(variances))).index.tolist()

    # Create subplots
    n_cols = 3
    n_rows = (len(top_features) + n_cols - 1) // n_cols

    fig = make_subplots(
        rows=n_rows, cols=n_cols,
        subplot_titles=top_features
    )

    for i, feature in enumerate(top_features):
        row = i // n_cols + 1
        col = i % n_cols + 1

        fig.add_trace(
            go.Histogram(
                x=df[feature],
                nbinsx=30,
                marker_color=HEALTHCARE_COLORS['primary'],
                showlegend=False
            ),
            row=row, col=col
        )

    fig.update_layout(
        title=dict(text=title, font=dict(size=16)),
        height=300 * n_rows,
        showlegend=False
    )

    return fig


def create_metric_card_data(results=None):
    """
    Create summary data for metric cards display.

    Parameters:
    -----------
    results : dict, optional
        Model results dictionary

    Returns:
    --------
    dict with summary metrics
    """
    if results is None:
        results = load_model_results()

    if results is None:
        return None

    valid_results = {k: v for k, v in results.items() if 'error' not in v}

    # Best model by test accuracy
    best_model = max(valid_results.items(), key=lambda x: x[1]['test_accuracy'])

    # Average metrics
    avg_accuracy = np.mean([v['test_accuracy'] for v in valid_results.values()])

    # Best by each metric
    best_f1 = None
    best_f1_score = 0
    for name, data in valid_results.items():
        f1 = f1_score(data['y_true'], data['y_pred'], average='weighted', zero_division=0)
        if f1 > best_f1_score:
            best_f1_score = f1
            best_f1 = name

    return {
        'best_model': best_model[0],
        'best_accuracy': best_model[1]['test_accuracy'],
        'avg_accuracy': avg_accuracy,
        'best_f1_model': best_f1,
        'best_f1_score': best_f1_score * 100,
        'total_models': len(valid_results)
    }
