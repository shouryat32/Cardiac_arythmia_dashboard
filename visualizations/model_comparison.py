"""Model comparison visualization."""
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import json
import os
from .config import MODEL_COMBINATIONS, RESULTS_PATH

def load_model_results():
    """Load model results from JSON file."""
    results_file = os.path.join(RESULTS_PATH, 'model_metrics.json')
    if os.path.exists(results_file):
        with open(results_file, 'r') as f:
            return json.load(f)
    return None

def plot_model_comparison_matplotlib(results=None, save_path=None):
    """Create model comparison bar chart using matplotlib."""
    if results is None:
        results = load_model_results()

    if results is None:
        raise ValueError("No model results found. Run run_evaluation.py first.")

    # Prepare data
    models = list(results.keys())
    train_acc = [results[m]['train_accuracy'] for m in models]
    test_acc = [results[m]['test_accuracy'] for m in models]

    x = range(len(models))
    width = 0.35

    fig, ax = plt.subplots(figsize=(14, 8))

    bars1 = ax.bar([i - width/2 for i in x], train_acc, width, label='Training Accuracy', color='#2ecc71')
    bars2 = ax.bar([i + width/2 for i in x], test_acc, width, label='Test Accuracy', color='#3498db')

    ax.set_xlabel('Model Combination', fontsize=12)
    ax.set_ylabel('Accuracy (%)', fontsize=12)
    ax.set_title('Model Performance Comparison\n(8 Feature Reduction + Classifier Combinations)', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=45, ha='right')
    ax.legend()
    ax.set_ylim(0, 105)

    # Add value labels
    for bar in bars1 + bars2:
        height = bar.get_height()
        ax.annotate(f'{height:.1f}%',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=8)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')

    return fig

def plot_model_comparison_plotly(results=None):
    """Create interactive model comparison chart using Plotly."""
    if results is None:
        results = load_model_results()

    if results is None:
        raise ValueError("No model results found. Run run_evaluation.py first.")

    models = list(results.keys())
    train_acc = [results[m]['train_accuracy'] for m in models]
    test_acc = [results[m]['test_accuracy'] for m in models]

    fig = go.Figure()

    fig.add_trace(go.Bar(
        name='Training Accuracy',
        x=models,
        y=train_acc,
        marker_color='#2ecc71',
        text=[f'{a:.1f}%' for a in train_acc],
        textposition='outside'
    ))

    fig.add_trace(go.Bar(
        name='Test Accuracy',
        x=models,
        y=test_acc,
        marker_color='#3498db',
        text=[f'{a:.1f}%' for a in test_acc],
        textposition='outside'
    ))

    fig.update_layout(
        title='Model Performance Comparison',
        xaxis_title='Model Combination',
        yaxis_title='Accuracy (%)',
        barmode='group',
        height=500,
        yaxis=dict(range=[0, 105])
    )

    return fig

def plot_overfitting_analysis(results=None):
    """Visualize overfitting (gap between train and test accuracy)."""
    if results is None:
        results = load_model_results()

    if results is None:
        raise ValueError("No model results found. Run run_evaluation.py first.")

    models = list(results.keys())
    train_acc = [results[m]['train_accuracy'] for m in models]
    test_acc = [results[m]['test_accuracy'] for m in models]
    gap = [t - s for t, s in zip(train_acc, test_acc)]

    df = pd.DataFrame({
        'Model': models,
        'Training': train_acc,
        'Test': test_acc,
        'Overfitting Gap': gap
    })

    fig = px.scatter(
        df,
        x='Training',
        y='Test',
        text='Model',
        title='Overfitting Analysis: Training vs Test Accuracy',
        labels={'Training': 'Training Accuracy (%)', 'Test': 'Test Accuracy (%)'}
    )

    # Add diagonal line (perfect generalization)
    fig.add_trace(go.Scatter(
        x=[0, 100], y=[0, 100],
        mode='lines',
        line=dict(dash='dash', color='gray'),
        name='Perfect Generalization'
    ))

    fig.update_traces(textposition='top center', marker=dict(size=12))
    fig.update_layout(height=500)

    return fig
