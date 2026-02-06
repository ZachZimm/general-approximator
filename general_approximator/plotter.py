"""
Plotting utilities for data and model visualization using PyTorch models.

Functions:
    plot_1d(X, y, model, save_path)
    plot_2d(X, y, model, save_path)
    plot_pca_scatter(X_pca, y, save_path, pca?)
    generate_plots(X, y, model, output_dir) -> list of saved paths
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from .model import predict


def plot_1d(
    X: np.ndarray,
    y: np.ndarray,
    model,
    save_path: str,
    hyperparams: dict = None
) -> None:
    """Line plot for 1D input: data scatter + model curve."""
    plt.figure(figsize=(8, 6))
    # Scatter data
    n_outputs = y.shape[1]
    colors = ['blue', 'green', 'orange', 'purple', 'brown']
    for i in range(n_outputs):
        plt.scatter(X, y[:, i], color=colors[i % len(colors)], label=f'Data (output_{i+1})', alpha=0.6)

    # Model curve: generate dense predictions
    x_range = np.linspace(X.min() - 0.1, X.max() + 0.1, 500).reshape(-1, 1)
    device = 'cpu'
    if hyperparams:
        device = hyperparams.get('training', {}).get('device', 'cpu')
    y_pred = predict(model, x_range, device=device)  # shape (500, n_outputs)

    # Plot model prediction for each output
    for i in range(n_outputs):
        plt.plot(x_range, y_pred[:, i], color=colors[i % len(colors)], linewidth=2, label=f'Model (output_{i+1})')

    plt.xlabel('X')
    plt.ylabel('y')
    plt.title('1D Regression')
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_2d(
    X: np.ndarray,
    y: np.ndarray,
    model,
    save_path: str,
    hyperparams: dict = None
) -> None:
    """
    Surface plot for 2D input (single output).
    If y is multi-output, plot first output only.
    """
    # Use first output for visualization
    if y.shape[1] > 1:
        y_vis = y[:, 0]
    else:
        y_vis = y.ravel()

    plt.figure(figsize=(10, 8))
    # Create meshgrid
    x1_min, x1_max = X[:, 0].min() - 0.1, X[:, 0].max() + 0.1
    x2_min, x2_max = X[:, 1].min() - 0.1, X[:, 1].max() + 0.1
    xx1, xx2 = np.meshgrid(
        np.linspace(x1_min, x1_max, 100),
        np.linspace(x2_min, x2_max, 100)
    )
    X_grid = np.c_[xx1.ravel(), xx2.ravel()]
    device = 'cpu'
    if hyperparams:
        device = hyperparams.get('training', {}).get('device', 'cpu')
    y_grid_full = predict(model, X_grid, device=device)
    # Take first output for surface
    y_grid = y_grid_full[:, 0].reshape(xx1.shape)

    # Surface plot
    ax = plt.axes(projection='3d')
    ax.plot_surface(xx1, xx2, y_grid, alpha=0.6, cmap='viridis')
    ax.scatter(X[:, 0], X[:, 1], y_vis, color='red', s=20, label='Data')
    ax.set_xlabel('X1')
    ax.set_ylabel('X2')
    ax.set_zlabel('y')
    ax.set_title('2D Regression Surface')
    ax.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_pca_scatter(
    X_pca: np.ndarray,
    y: np.ndarray,
    save_path: str,
    pca=None
) -> None:
    """Scatter plot of PCA-reduced data colored by output."""
    plt.figure(figsize=(9, 7))
    # Use first output for coloring
    if y.shape[1] > 1:
        c = y[:, 0]
    else:
        c = y.ravel()
    scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=c, cmap='coolwarm', alpha=0.7, s=30)
    plt.colorbar(scatter, label='Output value')
    plt.xlabel('PC1')
    plt.ylabel('PC2')
    title = 'PCA Visualization (colored by output)'
    if pca is not None:
        var1, var2 = pca.explained_variance_ratio_[:2] * 100
        title += f' (PC1: {var1:.1f}%, PC2: {var2:.1f}%)'
    plt.title(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def generate_plots(
    X: np.ndarray,
    y: np.ndarray,
    model,
    output_dir: str,
    hyperparams: dict = None
) -> list:
    """
    Generate appropriate plots based on input dimensions.
    Returns list of saved file paths.
    """
    os.makedirs(output_dir, exist_ok=True)
    paths = []

    n_features = X.shape[1]

    if n_features == 1:
        path = os.path.join(output_dir, 'plot_1d.png')
        plot_1d(X, y, model, path, hyperparams)
        paths.append(path)
    elif n_features == 2:
        path = os.path.join(output_dir, 'plot_2d_surface.png')
        plot_2d(X, y, model, path, hyperparams)
        paths.append(path)
    else:
        # High-D: use PCA
        from .pca_utils import reduce_for_visualization, plot_pca_variance
        X_pca, pca = reduce_for_visualization(X, n_components=2)
        path_scatter = os.path.join(output_dir, 'plot_pca_scatter.png')
        plot_pca_scatter(X_pca, y, path_scatter, pca)
        paths.append(path_scatter)
        if pca is not None:
            path_var = os.path.join(output_dir, 'plot_pca_variance.png')
            plot_pca_variance(pca, path_var)
            paths.append(path_var)

    return paths
