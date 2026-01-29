"""
Diagnostic visualizations: Learning curves, PR curves, calibration curves, CV analysis.
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from sklearn.model_selection import learning_curve, StratifiedKFold, cross_val_predict
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, average_precision_score
from sklearn.preprocessing import label_binarize, StandardScaler
from sklearn.pipeline import Pipeline
from .config import CLASS_LABELS_SHORT

# Healthcare color palette
COLORS = ['#0066CC', '#28A745', '#DC3545', '#FFC107', '#17A2B8',
          '#6610F2', '#FD7E14', '#20C997', '#E83E8C', '#6C757D']


def plot_learning_curve(estimator, X, y, title="Learning Curve", cv=5, n_jobs=-1,
                        train_sizes=np.linspace(0.1, 1.0, 10)):
    """
    Plot learning curve showing training and validation scores vs training set size.

    Parameters:
    -----------
    estimator : sklearn estimator
        The model to evaluate
    X : array-like
        Features
    y : array-like
        Target labels
    title : str
        Plot title
    cv : int
        Number of cross-validation folds

    Returns:
    --------
    plotly.graph_objects.Figure
    """
    # Create pipeline with scaling
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('classifier', estimator)
    ])

    train_sizes_abs, train_scores, val_scores = learning_curve(
        pipeline, X, y,
        cv=StratifiedKFold(n_splits=cv, shuffle=True, random_state=42),
        n_jobs=n_jobs,
        train_sizes=train_sizes,
        scoring='accuracy'
    )

    train_mean = train_scores.mean(axis=1) * 100
    train_std = train_scores.std(axis=1) * 100
    val_mean = val_scores.mean(axis=1) * 100
    val_std = val_scores.std(axis=1) * 100

    fig = go.Figure()

    # Training score
    fig.add_trace(go.Scatter(
        x=train_sizes_abs,
        y=train_mean,
        mode='lines+markers',
        name='Training Score',
        line=dict(color='#0066CC', width=2),
        marker=dict(size=8)
    ))

    # Training confidence band
    fig.add_trace(go.Scatter(
        x=np.concatenate([train_sizes_abs, train_sizes_abs[::-1]]),
        y=np.concatenate([train_mean + train_std, (train_mean - train_std)[::-1]]),
        fill='toself',
        fillcolor='rgba(0, 102, 204, 0.2)',
        line=dict(color='rgba(255,255,255,0)'),
        showlegend=False,
        name='Training CI'
    ))

    # Validation score
    fig.add_trace(go.Scatter(
        x=train_sizes_abs,
        y=val_mean,
        mode='lines+markers',
        name='Cross-Validation Score',
        line=dict(color='#28A745', width=2),
        marker=dict(size=8)
    ))

    # Validation confidence band
    fig.add_trace(go.Scatter(
        x=np.concatenate([train_sizes_abs, train_sizes_abs[::-1]]),
        y=np.concatenate([val_mean + val_std, (val_mean - val_std)[::-1]]),
        fill='toself',
        fillcolor='rgba(40, 167, 69, 0.2)',
        line=dict(color='rgba(255,255,255,0)'),
        showlegend=False,
        name='Validation CI'
    ))

    fig.update_layout(
        title=dict(text=title, font=dict(size=16)),
        xaxis_title='Training Set Size',
        yaxis_title='Accuracy (%)',
        height=500,
        legend=dict(x=0.7, y=0.1)
    )

    return fig


def plot_precision_recall_curves(y_true, y_scores, classes=None,
                                  title="Precision-Recall Curves"):
    """
    Plot precision-recall curves for multi-class classification.

    Parameters:
    -----------
    y_true : array-like
        True class labels
    y_scores : array-like
        Predicted probabilities (n_samples, n_classes)
    classes : list, optional
        List of class labels
    title : str
        Plot title

    Returns:
    --------
    plotly.graph_objects.Figure
    """
    if classes is None:
        classes = sorted(list(set(y_true)))

    n_classes = len(classes)

    # Binarize labels
    y_true_bin = label_binarize(y_true, classes=classes)
    if n_classes == 2:
        y_true_bin = np.hstack([1 - y_true_bin, y_true_bin])

    fig = go.Figure()

    avg_precisions = []

    for i, cls in enumerate(classes):
        if y_scores is not None and len(y_scores.shape) > 1:
            precision, recall, _ = precision_recall_curve(y_true_bin[:, i], y_scores[:, i])
            ap = average_precision_score(y_true_bin[:, i], y_scores[:, i])
        else:
            # Approximate from predictions
            y_pred_bin = (np.array(y_true) == cls).astype(int)
            precision = [1.0, (y_pred_bin & (np.array(y_true) == cls)).sum() / max(y_pred_bin.sum(), 1)]
            recall = [0.0, (y_pred_bin & (np.array(y_true) == cls)).sum() / max((np.array(y_true) == cls).sum(), 1)]
            ap = precision[1] * recall[1]

        avg_precisions.append(ap)
        class_name = CLASS_LABELS_SHORT.get(cls, f'Class {cls}')
        color = COLORS[i % len(COLORS)]

        fig.add_trace(go.Scatter(
            x=recall if isinstance(recall, np.ndarray) else recall,
            y=precision if isinstance(precision, np.ndarray) else precision,
            mode='lines',
            name=f'{class_name} (AP={ap:.3f})',
            line=dict(color=color, width=2)
        ))

    # Add iso-F1 curves
    f1_values = [0.2, 0.4, 0.6, 0.8]
    for f1 in f1_values:
        x = np.linspace(0.01, 1, 100)
        y = f1 * x / (2 * x - f1)
        y[y < 0] = np.nan
        y[y > 1] = np.nan

        fig.add_trace(go.Scatter(
            x=x, y=y,
            mode='lines',
            line=dict(color='gray', width=1, dash='dot'),
            showlegend=False,
            hoverinfo='skip'
        ))

    fig.update_layout(
        title=dict(text=title, font=dict(size=16)),
        xaxis_title='Recall',
        yaxis_title='Precision',
        xaxis=dict(range=[0, 1.05]),
        yaxis=dict(range=[0, 1.05]),
        height=600,
        legend=dict(x=1.02, y=0.5, xanchor='left')
    )

    return fig, np.mean(avg_precisions)


def plot_precision_recall_from_predictions(y_true, y_pred, title="Precision-Recall Summary"):
    """
    Create PR summary from hard predictions (approximation).

    Parameters:
    -----------
    y_true : array-like
        True class labels
    y_pred : array-like
        Predicted class labels
    title : str
        Plot title

    Returns:
    --------
    plotly.graph_objects.Figure
    """
    from sklearn.metrics import precision_score, recall_score

    classes = sorted(list(set(y_true) | set(y_pred)))

    precisions = []
    recalls = []
    class_names = []

    for cls in classes:
        y_true_bin = (np.array(y_true) == cls).astype(int)
        y_pred_bin = (np.array(y_pred) == cls).astype(int)

        p = precision_score(y_true_bin, y_pred_bin, zero_division=0)
        r = recall_score(y_true_bin, y_pred_bin, zero_division=0)

        precisions.append(p)
        recalls.append(r)
        class_names.append(CLASS_LABELS_SHORT.get(cls, f'Class {cls}'))

    fig = go.Figure()

    # Scatter plot of precision vs recall per class
    fig.add_trace(go.Scatter(
        x=recalls,
        y=precisions,
        mode='markers+text',
        text=class_names,
        textposition='top center',
        marker=dict(
            size=15,
            color=COLORS[:len(classes)],
            line=dict(width=2, color='white')
        ),
        showlegend=False
    ))

    # Add quadrant lines
    fig.add_hline(y=0.5, line_dash="dash", line_color="gray", opacity=0.5)
    fig.add_vline(x=0.5, line_dash="dash", line_color="gray", opacity=0.5)

    fig.update_layout(
        title=dict(text=title, font=dict(size=16)),
        xaxis_title='Recall',
        yaxis_title='Precision',
        xaxis=dict(range=[0, 1.05]),
        yaxis=dict(range=[0, 1.05]),
        height=500
    )

    return fig


def plot_calibration_curve(y_true, y_prob, n_bins=10, title="Calibration Curve"):
    """
    Plot calibration curve (reliability diagram).

    Parameters:
    -----------
    y_true : array-like
        True binary labels
    y_prob : array-like
        Predicted probabilities
    n_bins : int
        Number of bins
    title : str
        Plot title

    Returns:
    --------
    plotly.graph_objects.Figure
    """
    try:
        fraction_of_positives, mean_predicted_value = calibration_curve(
            y_true, y_prob, n_bins=n_bins, strategy='uniform'
        )
    except:
        # Fallback for edge cases
        fraction_of_positives = np.array([0.5])
        mean_predicted_value = np.array([0.5])

    fig = go.Figure()

    # Perfect calibration line
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1],
        mode='lines',
        name='Perfectly Calibrated',
        line=dict(color='gray', dash='dash', width=2)
    ))

    # Actual calibration
    fig.add_trace(go.Scatter(
        x=mean_predicted_value,
        y=fraction_of_positives,
        mode='lines+markers',
        name='Model Calibration',
        line=dict(color='#0066CC', width=2),
        marker=dict(size=10)
    ))

    fig.update_layout(
        title=dict(text=title, font=dict(size=16)),
        xaxis_title='Mean Predicted Probability',
        yaxis_title='Fraction of Positives',
        xaxis=dict(range=[0, 1]),
        yaxis=dict(range=[0, 1]),
        height=500
    )

    return fig


def plot_cv_boxplot(cv_results, title="Cross-Validation Results"):
    """
    Plot box plot of cross-validation results across models.

    Parameters:
    -----------
    cv_results : dict
        Dictionary with model names as keys and CV scores as values
    title : str
        Plot title

    Returns:
    --------
    plotly.graph_objects.Figure
    """
    fig = go.Figure()

    models = list(cv_results.keys())

    for i, (model, scores) in enumerate(cv_results.items()):
        fig.add_trace(go.Box(
            y=scores * 100 if isinstance(scores, np.ndarray) else scores,
            name=model.split(' + ')[-1],  # Just classifier name
            marker_color=COLORS[i % len(COLORS)],
            boxmean=True
        ))

    fig.update_layout(
        title=dict(text=title, font=dict(size=16)),
        yaxis_title='Accuracy (%)',
        height=500,
        showlegend=False
    )

    return fig


def plot_model_stability(results, title="Model Stability Analysis"):
    """
    Visualize model stability: train vs test accuracy gap and CV variance.

    Parameters:
    -----------
    results : dict
        Model results dictionary
    title : str
        Plot title

    Returns:
    --------
    plotly.graph_objects.Figure
    """
    models = []
    train_acc = []
    test_acc = []
    cv_std = []

    for name, data in results.items():
        if 'error' in data:
            continue
        models.append(name.split(' + ')[-1])
        train_acc.append(data['train_accuracy'])
        test_acc.append(data['test_accuracy'])
        cv_std.append(data.get('cv_std_accuracy', 0))

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=['Overfitting Gap (Train - Test)', 'CV Standard Deviation']
    )

    # Overfitting gap
    gaps = [t - s for t, s in zip(train_acc, test_acc)]
    colors = ['#DC3545' if g > 20 else '#FFC107' if g > 10 else '#28A745' for g in gaps]

    fig.add_trace(go.Bar(
        x=models,
        y=gaps,
        marker_color=colors,
        text=[f'{g:.1f}%' for g in gaps],
        textposition='outside',
        showlegend=False
    ), row=1, col=1)

    # CV std
    fig.add_trace(go.Bar(
        x=models,
        y=cv_std,
        marker_color='#17A2B8',
        text=[f'{s:.1f}%' for s in cv_std],
        textposition='outside',
        showlegend=False
    ), row=1, col=2)

    fig.update_layout(
        title=dict(text=title, font=dict(size=16)),
        height=400
    )

    return fig


def get_learning_curve_analysis(train_sizes, train_scores, val_scores):
    """
    Analyze learning curve for bias/variance diagnosis.

    Returns:
    --------
    dict with diagnosis
    """
    final_train = train_scores[-1]
    final_val = val_scores[-1]
    gap = final_train - final_val

    if final_val < 0.6:
        if gap < 0.1:
            diagnosis = "High Bias (Underfitting)"
            suggestion = "Try more complex model, add features, or reduce regularization"
        else:
            diagnosis = "High Variance (Overfitting)"
            suggestion = "Try more training data, regularization, or simpler model"
    else:
        if gap < 0.1:
            diagnosis = "Good Fit"
            suggestion = "Model is well-balanced"
        else:
            diagnosis = "Slight Overfitting"
            suggestion = "Consider regularization or more data"

    return {
        'diagnosis': diagnosis,
        'suggestion': suggestion,
        'train_score': final_train,
        'val_score': final_val,
        'gap': gap
    }
