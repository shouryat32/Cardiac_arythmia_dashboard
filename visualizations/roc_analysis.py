"""ROC-AUC analysis and visualization for multi-class classification."""
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize
from .config import CLASS_LABELS_SHORT


def compute_roc_curves(y_true, y_score, classes=None):
    """
    Compute ROC curves for multi-class classification using One-vs-Rest.

    Parameters:
    -----------
    y_true : array-like
        True class labels
    y_score : array-like
        Predicted probabilities or decision function scores
    classes : list, optional
        List of class labels

    Returns:
    --------
    dict with per-class and average ROC data
    """
    if classes is None:
        classes = sorted(list(set(y_true)))

    n_classes = len(classes)

    # Binarize the labels
    y_true_bin = label_binarize(y_true, classes=classes)

    # Handle binary case
    if n_classes == 2:
        y_true_bin = np.hstack([1 - y_true_bin, y_true_bin])

    # Compute ROC curve and AUC for each class
    fpr = {}
    tpr = {}
    roc_auc = {}

    for i, cls in enumerate(classes):
        if y_score is not None and len(y_score.shape) > 1:
            fpr[cls], tpr[cls], _ = roc_curve(y_true_bin[:, i], y_score[:, i])
        else:
            # If no probability scores, use binary predictions
            y_pred_bin = (np.array(y_true) == cls).astype(int)
            fpr[cls], tpr[cls], _ = roc_curve(y_true_bin[:, i], y_pred_bin)
        roc_auc[cls] = auc(fpr[cls], tpr[cls])

    # Compute micro-average ROC curve
    if y_score is not None and len(y_score.shape) > 1:
        fpr['micro'], tpr['micro'], _ = roc_curve(y_true_bin.ravel(), y_score.ravel())
        roc_auc['micro'] = auc(fpr['micro'], tpr['micro'])

    # Compute macro-average ROC curve
    all_fpr = np.unique(np.concatenate([fpr[cls] for cls in classes]))
    mean_tpr = np.zeros_like(all_fpr)
    for cls in classes:
        mean_tpr += np.interp(all_fpr, fpr[cls], tpr[cls])
    mean_tpr /= n_classes

    fpr['macro'] = all_fpr
    tpr['macro'] = mean_tpr
    roc_auc['macro'] = auc(fpr['macro'], tpr['macro'])

    return {
        'fpr': fpr,
        'tpr': tpr,
        'roc_auc': roc_auc,
        'classes': classes
    }


def compute_roc_from_predictions(y_true, y_pred, classes=None):
    """
    Compute approximate ROC curves from hard predictions (no probabilities).
    This creates a single-point ROC based on the confusion matrix.

    Parameters:
    -----------
    y_true : array-like
        True class labels
    y_pred : array-like
        Predicted class labels
    classes : list, optional
        List of class labels

    Returns:
    --------
    dict with per-class AUC approximations
    """
    from sklearn.metrics import confusion_matrix

    if classes is None:
        classes = sorted(list(set(y_true) | set(y_pred)))

    n_classes = len(classes)

    # Compute one-vs-rest metrics for each class
    fpr = {}
    tpr = {}
    roc_auc = {}

    for cls in classes:
        # Binary labels: class vs rest
        y_true_bin = (np.array(y_true) == cls).astype(int)
        y_pred_bin = (np.array(y_pred) == cls).astype(int)

        # Compute confusion matrix for binary case
        tn = np.sum((y_true_bin == 0) & (y_pred_bin == 0))
        fp = np.sum((y_true_bin == 0) & (y_pred_bin == 1))
        fn = np.sum((y_true_bin == 1) & (y_pred_bin == 0))
        tp = np.sum((y_true_bin == 1) & (y_pred_bin == 1))

        # TPR (Sensitivity) and FPR (1 - Specificity)
        tpr_val = tp / (tp + fn) if (tp + fn) > 0 else 0
        fpr_val = fp / (fp + tn) if (fp + tn) > 0 else 0

        # Create ROC points: (0,0), (fpr, tpr), (1,1)
        fpr[cls] = np.array([0, fpr_val, 1])
        tpr[cls] = np.array([0, tpr_val, 1])

        # Approximate AUC using trapezoidal rule
        roc_auc[cls] = (1 + tpr_val - fpr_val) / 2

    # Compute macro-average AUC
    roc_auc['macro'] = np.mean([roc_auc[cls] for cls in classes])

    # Weighted average by class support
    class_counts = {cls: np.sum(np.array(y_true) == cls) for cls in classes}
    total = sum(class_counts.values())
    roc_auc['weighted'] = sum(roc_auc[cls] * class_counts[cls] / total for cls in classes)

    return {
        'fpr': fpr,
        'tpr': tpr,
        'roc_auc': roc_auc,
        'classes': classes
    }


def plot_roc_curves_plotly(y_true, y_pred, title="ROC Curves (One-vs-Rest)"):
    """
    Create interactive ROC curve plot using Plotly.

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
    roc_data = compute_roc_from_predictions(y_true, y_pred)

    classes = roc_data['classes']
    fpr = roc_data['fpr']
    tpr = roc_data['tpr']
    roc_auc = roc_data['roc_auc']

    # Color palette for classes
    colors = [
        '#0066CC', '#28A745', '#DC3545', '#FFC107', '#17A2B8',
        '#6C757D', '#6610F2', '#E83E8C', '#FD7E14', '#20C997',
        '#007BFF', '#6F42C1', '#343A40'
    ]

    fig = go.Figure()

    # Plot ROC curve for each class
    for i, cls in enumerate(classes):
        class_name = CLASS_LABELS_SHORT.get(cls, f'Class {cls}')
        color = colors[i % len(colors)]

        fig.add_trace(go.Scatter(
            x=fpr[cls],
            y=tpr[cls],
            mode='lines+markers',
            name=f'{class_name} (AUC={roc_auc[cls]:.3f})',
            line=dict(color=color, width=2),
            marker=dict(size=8)
        ))

    # Add diagonal reference line
    fig.add_trace(go.Scatter(
        x=[0, 1],
        y=[0, 1],
        mode='lines',
        name='Random Classifier',
        line=dict(color='gray', width=1, dash='dash')
    ))

    fig.update_layout(
        title=dict(text=title, font=dict(size=16)),
        xaxis_title='False Positive Rate',
        yaxis_title='True Positive Rate',
        xaxis=dict(range=[-0.02, 1.02], constrain='domain'),
        yaxis=dict(range=[-0.02, 1.02], scaleanchor='x', scaleratio=1),
        height=600,
        legend=dict(
            x=1.02,
            y=0.5,
            xanchor='left',
            yanchor='middle'
        ),
        margin=dict(r=200)
    )

    return fig


def plot_roc_summary_plotly(y_true, y_pred, title="ROC-AUC Summary"):
    """
    Create a summary bar chart of AUC scores per class.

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
    roc_data = compute_roc_from_predictions(y_true, y_pred)

    classes = roc_data['classes']
    roc_auc = roc_data['roc_auc']

    class_names = [CLASS_LABELS_SHORT.get(cls, f'Class {cls}') for cls in classes]
    auc_values = [roc_auc[cls] for cls in classes]

    # Add averages
    class_names.extend(['Macro Avg', 'Weighted Avg'])
    auc_values.extend([roc_auc['macro'], roc_auc['weighted']])

    # Color coding
    colors = ['#0066CC' if v >= 0.7 else '#FFC107' if v >= 0.5 else '#DC3545'
              for v in auc_values[:-2]]
    colors.extend(['#28A745', '#28A745'])  # Green for averages

    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=class_names,
        y=auc_values,
        marker_color=colors,
        text=[f'{v:.3f}' for v in auc_values],
        textposition='outside'
    ))

    # Add reference lines
    fig.add_hline(y=0.5, line_dash="dash", line_color="red",
                  annotation_text="Random (0.5)")
    fig.add_hline(y=0.7, line_dash="dash", line_color="orange",
                  annotation_text="Fair (0.7)")

    fig.update_layout(
        title=dict(text=title, font=dict(size=16)),
        xaxis_title='Class',
        yaxis_title='AUC Score',
        yaxis=dict(range=[0, 1.1]),
        height=500,
        showlegend=False
    )

    return fig


def get_auc_table(y_true, y_pred):
    """
    Get AUC scores as a dictionary for display in tables.

    Parameters:
    -----------
    y_true : array-like
        True class labels
    y_pred : array-like
        Predicted class labels

    Returns:
    --------
    list of dicts with class names and AUC scores
    """
    roc_data = compute_roc_from_predictions(y_true, y_pred)

    classes = roc_data['classes']
    roc_auc = roc_data['roc_auc']

    table_data = []
    for cls in classes:
        class_name = CLASS_LABELS_SHORT.get(cls, f'Class {cls}')
        auc_score = roc_auc[cls]
        quality = 'Excellent' if auc_score >= 0.9 else 'Good' if auc_score >= 0.8 else 'Fair' if auc_score >= 0.7 else 'Poor' if auc_score >= 0.5 else 'Fail'
        table_data.append({
            'Class': class_name,
            'AUC': round(auc_score, 4),
            'Quality': quality
        })

    # Add averages
    table_data.append({
        'Class': 'Macro Average',
        'AUC': round(roc_auc['macro'], 4),
        'Quality': '-'
    })
    table_data.append({
        'Class': 'Weighted Average',
        'AUC': round(roc_auc['weighted'], 4),
        'Quality': '-'
    })

    return table_data
