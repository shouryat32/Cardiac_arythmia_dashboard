"""
Dimensionality reduction visualizations: t-SNE, UMAP, PCA scatter plots, feature importance.
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from .config import CLASS_LABELS, CLASS_LABELS_SHORT

# Color palette for classes
CLASS_COLORS = [
    '#0066CC', '#28A745', '#DC3545', '#FFC107', '#17A2B8',
    '#6610F2', '#FD7E14', '#20C997', '#E83E8C', '#6C757D',
    '#007BFF', '#6F42C1', '#343A40'
]


def plot_tsne_scatter(X, y, perplexity=30, random_state=42,
                       title="t-SNE Visualization"):
    """
    Create t-SNE 2D scatter plot colored by class.

    Parameters:
    -----------
    X : array-like
        Feature matrix
    y : array-like
        Class labels
    perplexity : int
        t-SNE perplexity parameter
    random_state : int
        Random state for reproducibility
    title : str
        Plot title

    Returns:
    --------
    plotly.graph_objects.Figure
    """
    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Apply t-SNE
    tsne = TSNE(n_components=2, perplexity=perplexity, random_state=random_state,
                n_iter=1000, init='pca', learning_rate='auto')
    X_tsne = tsne.fit_transform(X_scaled)

    # Create DataFrame for plotting
    df = pd.DataFrame({
        'x': X_tsne[:, 0],
        'y': X_tsne[:, 1],
        'class': y,
        'class_name': [CLASS_LABELS_SHORT.get(c, f'Class {c}') for c in y]
    })

    fig = go.Figure()

    classes = sorted(df['class'].unique())

    for i, cls in enumerate(classes):
        mask = df['class'] == cls
        class_name = CLASS_LABELS_SHORT.get(cls, f'Class {cls}')
        color = CLASS_COLORS[i % len(CLASS_COLORS)]

        fig.add_trace(go.Scatter(
            x=df.loc[mask, 'x'],
            y=df.loc[mask, 'y'],
            mode='markers',
            name=class_name,
            marker=dict(
                size=8,
                color=color,
                opacity=0.7,
                line=dict(width=1, color='white')
            ),
            hovertemplate=f'{class_name}<br>x: %{{x:.2f}}<br>y: %{{y:.2f}}<extra></extra>'
        ))

    fig.update_layout(
        title=dict(text=title, font=dict(size=16)),
        xaxis_title='t-SNE Dimension 1',
        yaxis_title='t-SNE Dimension 2',
        height=600,
        legend=dict(
            x=1.02,
            y=0.5,
            xanchor='left',
            yanchor='middle'
        ),
        margin=dict(r=150)
    )

    return fig


def plot_pca_scatter(X, y, title="PCA Visualization (First 2 Components)"):
    """
    Create PCA 2D scatter plot colored by class.

    Parameters:
    -----------
    X : array-like
        Feature matrix
    y : array-like
        Class labels
    title : str
        Plot title

    Returns:
    --------
    tuple (plotly.graph_objects.Figure, explained_variance_ratio)
    """
    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Apply PCA
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)

    # Create DataFrame for plotting
    df = pd.DataFrame({
        'x': X_pca[:, 0],
        'y': X_pca[:, 1],
        'class': y,
        'class_name': [CLASS_LABELS_SHORT.get(c, f'Class {c}') for c in y]
    })

    fig = go.Figure()

    classes = sorted(df['class'].unique())

    for i, cls in enumerate(classes):
        mask = df['class'] == cls
        class_name = CLASS_LABELS_SHORT.get(cls, f'Class {cls}')
        color = CLASS_COLORS[i % len(CLASS_COLORS)]

        fig.add_trace(go.Scatter(
            x=df.loc[mask, 'x'],
            y=df.loc[mask, 'y'],
            mode='markers',
            name=class_name,
            marker=dict(
                size=8,
                color=color,
                opacity=0.7,
                line=dict(width=1, color='white')
            )
        ))

    var_explained = pca.explained_variance_ratio_

    fig.update_layout(
        title=dict(text=title, font=dict(size=16)),
        xaxis_title=f'PC1 ({var_explained[0]*100:.1f}% variance)',
        yaxis_title=f'PC2 ({var_explained[1]*100:.1f}% variance)',
        height=600,
        legend=dict(
            x=1.02,
            y=0.5,
            xanchor='left',
            yanchor='middle'
        ),
        margin=dict(r=150)
    )

    return fig, var_explained


def plot_3d_scatter(X, y, method='pca', title=None):
    """
    Create 3D scatter plot using PCA or t-SNE.

    Parameters:
    -----------
    X : array-like
        Feature matrix
    y : array-like
        Class labels
    method : str
        'pca' or 'tsne'
    title : str
        Plot title

    Returns:
    --------
    plotly.graph_objects.Figure
    """
    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    if method == 'pca':
        reducer = PCA(n_components=3, random_state=42)
        X_reduced = reducer.fit_transform(X_scaled)
        if title is None:
            title = "3D PCA Visualization"
    else:
        reducer = TSNE(n_components=3, perplexity=30, random_state=42,
                       n_iter=1000, init='pca', learning_rate='auto')
        X_reduced = reducer.fit_transform(X_scaled)
        if title is None:
            title = "3D t-SNE Visualization"

    df = pd.DataFrame({
        'x': X_reduced[:, 0],
        'y': X_reduced[:, 1],
        'z': X_reduced[:, 2],
        'class': y,
        'class_name': [CLASS_LABELS_SHORT.get(c, f'Class {c}') for c in y]
    })

    fig = go.Figure()

    classes = sorted(df['class'].unique())

    for i, cls in enumerate(classes):
        mask = df['class'] == cls
        class_name = CLASS_LABELS_SHORT.get(cls, f'Class {cls}')
        color = CLASS_COLORS[i % len(CLASS_COLORS)]

        fig.add_trace(go.Scatter3d(
            x=df.loc[mask, 'x'],
            y=df.loc[mask, 'y'],
            z=df.loc[mask, 'z'],
            mode='markers',
            name=class_name,
            marker=dict(
                size=5,
                color=color,
                opacity=0.7
            )
        ))

    fig.update_layout(
        title=dict(text=title, font=dict(size=16)),
        height=700,
        scene=dict(
            xaxis_title='Dimension 1',
            yaxis_title='Dimension 2',
            zaxis_title='Dimension 3'
        )
    )

    return fig


def compute_feature_importance(X, y, feature_names=None, n_estimators=100):
    """
    Compute feature importance using Random Forest.

    Parameters:
    -----------
    X : array-like
        Feature matrix
    y : array-like
        Class labels
    feature_names : list, optional
        Names of features
    n_estimators : int
        Number of trees

    Returns:
    --------
    pandas.DataFrame with feature importances
    """
    if feature_names is None:
        feature_names = [f'Feature_{i+1}' for i in range(X.shape[1])]

    rf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=10,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )
    rf.fit(X, y)

    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': rf.feature_importances_
    }).sort_values('Importance', ascending=False)

    return importance_df


def plot_feature_importance(X, y, feature_names=None, top_n=20,
                            title="Feature Importance (Random Forest)"):
    """
    Plot top N most important features.

    Parameters:
    -----------
    X : array-like
        Feature matrix
    y : array-like
        Class labels
    feature_names : list, optional
        Names of features
    top_n : int
        Number of top features to show
    title : str
        Plot title

    Returns:
    --------
    plotly.graph_objects.Figure
    """
    importance_df = compute_feature_importance(X, y, feature_names)
    top_features = importance_df.head(top_n)

    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=top_features['Importance'],
        y=top_features['Feature'],
        orientation='h',
        marker_color='#0066CC',
        text=[f'{v:.4f}' for v in top_features['Importance']],
        textposition='outside'
    ))

    fig.update_layout(
        title=dict(text=title, font=dict(size=16)),
        xaxis_title='Importance Score',
        yaxis_title='Feature',
        height=max(400, top_n * 25),
        yaxis=dict(autorange='reversed')
    )

    return fig


def plot_feature_importance_cumulative(X, y, feature_names=None,
                                        title="Cumulative Feature Importance"):
    """
    Plot cumulative feature importance.

    Parameters:
    -----------
    X : array-like
        Feature matrix
    y : array-like
        Class labels
    feature_names : list, optional
        Names of features
    title : str
        Plot title

    Returns:
    --------
    plotly.graph_objects.Figure
    """
    importance_df = compute_feature_importance(X, y, feature_names)
    importance_df['Cumulative'] = importance_df['Importance'].cumsum()

    fig = go.Figure()

    # Cumulative line
    fig.add_trace(go.Scatter(
        x=list(range(1, len(importance_df) + 1)),
        y=importance_df['Cumulative'],
        mode='lines+markers',
        name='Cumulative Importance',
        line=dict(color='#0066CC', width=2),
        marker=dict(size=4)
    ))

    # Reference lines
    fig.add_hline(y=0.8, line_dash="dash", line_color="green",
                  annotation_text="80% threshold")
    fig.add_hline(y=0.9, line_dash="dash", line_color="orange",
                  annotation_text="90% threshold")

    # Find number of features for 80% and 90%
    n_80 = (importance_df['Cumulative'] >= 0.8).idxmax() + 1
    n_90 = (importance_df['Cumulative'] >= 0.9).idxmax() + 1

    fig.update_layout(
        title=dict(text=title, font=dict(size=16)),
        xaxis_title='Number of Features',
        yaxis_title='Cumulative Importance',
        height=500,
        annotations=[
            dict(x=n_80, y=0.8, text=f'{n_80} features', showarrow=True, arrowhead=2),
            dict(x=n_90, y=0.9, text=f'{n_90} features', showarrow=True, arrowhead=2)
        ]
    )

    return fig, n_80, n_90


def plot_feature_boxplots(X, y, feature_indices=None, feature_names=None,
                          title="Feature Distribution by Class"):
    """
    Create box plots of features grouped by class.

    Parameters:
    -----------
    X : array-like
        Feature matrix
    y : array-like
        Class labels
    feature_indices : list, optional
        Indices of features to plot (default: top 6 by variance)
    feature_names : list, optional
        Names of features
    title : str
        Plot title

    Returns:
    --------
    plotly.graph_objects.Figure
    """
    if feature_names is None:
        feature_names = [f'Feature {i+1}' for i in range(X.shape[1])]

    if feature_indices is None:
        # Select top 6 by variance
        variances = X.var(axis=0)
        feature_indices = np.argsort(variances)[-6:][::-1]

    n_features = len(feature_indices)
    n_cols = min(3, n_features)
    n_rows = (n_features + n_cols - 1) // n_cols

    fig = make_subplots(
        rows=n_rows, cols=n_cols,
        subplot_titles=[feature_names[i] for i in feature_indices]
    )

    classes = sorted(list(set(y)))

    for idx, feat_idx in enumerate(feature_indices):
        row = idx // n_cols + 1
        col = idx % n_cols + 1

        for i, cls in enumerate(classes):
            mask = np.array(y) == cls
            class_name = CLASS_LABELS_SHORT.get(cls, f'Class {cls}')

            fig.add_trace(go.Box(
                y=X[mask, feat_idx],
                name=class_name,
                marker_color=CLASS_COLORS[i % len(CLASS_COLORS)],
                showlegend=(idx == 0)
            ), row=row, col=col)

    fig.update_layout(
        title=dict(text=title, font=dict(size=16)),
        height=300 * n_rows,
        showlegend=True,
        legend=dict(
            orientation='h',
            yanchor='bottom',
            y=-0.15,
            xanchor='center',
            x=0.5
        )
    )

    return fig


def plot_parallel_coordinates(X, y, feature_indices=None, feature_names=None,
                              title="Parallel Coordinates Plot"):
    """
    Create parallel coordinates plot for multi-dimensional visualization.

    Parameters:
    -----------
    X : array-like
        Feature matrix
    y : array-like
        Class labels
    feature_indices : list, optional
        Indices of features to include
    feature_names : list, optional
        Names of features
    title : str
        Plot title

    Returns:
    --------
    plotly.graph_objects.Figure
    """
    if feature_names is None:
        feature_names = [f'F{i+1}' for i in range(X.shape[1])]

    if feature_indices is None:
        # Select top 8 by variance
        variances = X.var(axis=0)
        feature_indices = np.argsort(variances)[-8:][::-1]

    # Scale features for visualization
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X[:, feature_indices])

    # Create DataFrame
    df = pd.DataFrame(X_scaled, columns=[feature_names[i] for i in feature_indices])
    df['Class'] = [CLASS_LABELS_SHORT.get(c, f'Class {c}') for c in y]

    # Map class to numeric for coloring
    class_mapping = {name: i for i, name in enumerate(df['Class'].unique())}
    df['Class_num'] = df['Class'].map(class_mapping)

    dimensions = [
        dict(range=[df[col].min(), df[col].max()], label=col, values=df[col])
        for col in df.columns if col not in ['Class', 'Class_num']
    ]

    fig = go.Figure(data=go.Parcoords(
        line=dict(
            color=df['Class_num'],
            colorscale='Viridis',
            showscale=True,
            colorbar=dict(
                title='Class',
                tickvals=list(class_mapping.values()),
                ticktext=list(class_mapping.keys())
            )
        ),
        dimensions=dimensions
    ))

    fig.update_layout(
        title=dict(text=title, font=dict(size=16)),
        height=600
    )

    return fig
