"""Tests for pca_utils module."""

import pytest
import numpy as np
from general_approximator.pca_utils import reduce_for_visualization, plot_pca_variance


def test_reduce_for_visualization_low_dim():
    """Test that low-dimensional data is returned unchanged."""
    X = np.array([[1.0, 2.0], [3.0, 4.0]])
    X_reduced, pca = reduce_for_visualization(X, n_components=2)
    assert np.array_equal(X_reduced, X)
    assert pca is None


def test_reduce_for_visualization_high_dim():
    """Test PCA reduction for high-dimensional data."""
    X = np.random.randn(100, 10)
    X_reduced, pca = reduce_for_visualization(X, n_components=2)
    assert X_reduced.shape == (100, 2)
    assert pca is not None
    # Check that variance is explained
    total_var = np.sum(pca.explained_variance_ratio_)
    assert total_var > 0


def test_plot_pca_variance_creates_file(tmp_path):
    """Test that variance plot is saved."""
    from sklearn.decomposition import PCA
    pca = PCA(n_components=3)
    X = np.random.randn(100, 5)
    pca.fit(X)
    out_path = tmp_path / "variance.png"
    plot_pca_variance(pca, str(out_path))
    assert out_path.exists()
