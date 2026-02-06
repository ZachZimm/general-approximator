"""Tests for data_loader module."""

import json
import pytest
import numpy as np
from general_approximator.data_loader import (
    load_json,
    extract_features,
    extract_outputs,
    validate_data
)


def test_load_json(tmp_path):
    """Test loading a JSON file."""
    data = [{"x": 1.0, "output_1": 2.0}]
    p = tmp_path / "test.json"
    p.write_text(json.dumps(data))
    result = load_json(str(p))
    assert result == data


def test_extract_features_simple():
    """Test feature extraction."""
    data = [
        {"x": 1.0, "y": 2.0, "output_1": 3.0},
        {"x": 4.0, "y": 5.0, "output_1": 6.0}
    ]
    X = extract_features(data)
    assert X.shape == (2, 2)
    assert np.allclose(X, [[1.0, 2.0], [4.0, 5.0]])


def test_extract_outputs_single():
    """Test output extraction with single output."""
    data = [
        {"x": 1.0, "output_1": 2.0},
        {"x": 2.0, "output_1": 3.0}
    ]
    y = extract_outputs(data)
    assert y.shape == (2, 1)
    assert np.allclose(y, [[2.0], [3.0]])


def test_extract_outputs_multi():
    """Test output extraction with multiple outputs."""
    data = [
        {"x": 1.0, "output_1": 2.0, "output_2": 3.0},
        {"x": 2.0, "output_1": 4.0, "output_2": 5.0}
    ]
    y = extract_outputs(data)
    assert y.shape == (2, 2)
    assert np.allclose(y, [[2.0, 3.0], [4.0, 5.0]])


def test_validate_data_success():
    """Test validation passes with good data."""
    data = [{"x": 1.0, "output_1": 2.0}]
    validate_data(data)  # should not raise


def test_validate_data_empty():
    """Test validation fails on empty dataset."""
    with pytest.raises(ValueError, match="empty"):
        validate_data([])


def test_validate_data_non_numeric():
    """Test validation fails on non-numeric values."""
    data = [{"x": "not a number", "output_1": 2.0}]
    with pytest.raises(ValueError, match="Non-numeric"):
        validate_data(data)


def test_validate_data_missing_outputs():
    """Test validation fails when no output_* keys exist."""
    data = [{"x": 1.0, "y": 2.0}]
    with pytest.raises(ValueError, match="No output keys"):
        validate_data(data)
