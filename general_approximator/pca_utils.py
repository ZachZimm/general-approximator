"""
PCA utilities for dimensionality reduction and visualization.

Functions:
    reduce_for_visualization(X, n_components=2) -> (X_reduced, pca)
    plot_pca_variance(pca, save_path)
"""

from typing import Tuple
import numpy as np
from sklearn.decomposition import PCA
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt


def reduce_for_visualization(
    X: np.ndarray,
    n_components: int = 2
) -> Tuple[np.ndarray, PCA]:
    """
    Reduce X to n_components using PCA.
    If X already has <= n_components, returns X unchanged and None for pca.
    """
    if X.shape[1] <= n_components:
        return X, None
    pca = PCA(n_components=n_components)
    X_reduced = pca.fit_transform(X)
    return X_reduced, pca


def plot_pca_variance(pca: PCA, save_path: str) -> None:
    """Plot explained variance ratio of PCA components."""
    if pca is None:
        return
    plt.figure(figsize=(6, 4))
    components = range(1, len(pca.explained_variance_ratio_) + 1)
    plt.bar(components, pca.explained_variance_ratio_)
    plt.xlabel('Principal Component')
    plt.ylabel('Explained Variance Ratio')
    plt.title('PCA Explained Variance')
    plt.xticks(components)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
