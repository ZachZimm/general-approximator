"""Tests for model module."""

import pytest
import numpy as np
from general_approximator.model import PyTorchModelWrapper, select_model
from sklearn.metrics import mean_squared_error, r2_score


def test_select_model_single_output():
    """Test model selection returns a wrapper with fit/predict."""
    X = np.array([[1.0], [2.0], [3.0]])
    y = np.array([[2.0], [4.0], [6.0]])
    model = select_model(X, y)
    assert hasattr(model, 'fit')
    assert hasattr(model, 'predict')


def test_select_model_multi_output():
    """Test model selection for multi-output regression."""
    X = np.array([[1.0], [2.0], [3.0]])
    y = np.array([[2.0, 3.0], [4.0, 5.0], [6.0, 7.0]])
    model = select_model(X, y)
    assert hasattr(model, 'fit')
    assert hasattr(model, 'predict')


def test_model_training_and_metrics():
    """Test training and that model can predict."""
    X = np.array([[1.0], [2.0], [3.0]])
    y = np.array([[2.0], [4.0], [6.0]])
    model = select_model(X, y)
    model.fit(X, y)
    y_pred = model.predict(X)
    # Check shape
    assert y_pred.shape == y.shape
    # Compute MSE and R2
    mse = mean_squared_error(y, y_pred)
    r2 = r2_score(y, y_pred)
    assert isinstance(mse, float)
    assert isinstance(r2, float)
    # Linear data should fit well
    assert r2 > 0.9


def test_predict_returns_correct_shape():
    """Test prediction returns correct shape."""
    X = np.array([[1.0], [2.0], [3.0]])
    y = np.array([[2.0], [4.0], [6.0]])
    model = select_model(X, y)
    model.fit(X, y)
    y_pred = model.predict(X)
    assert y_pred.shape == y.shape
