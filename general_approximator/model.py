"""
Model training and prediction using PyTorch.

Functions:
    load_hyperparameters(path) -> dict
    create_model(input_dim, output_dim, hyperparams) -> nn.Module
    train_model(model, X, y, hyperparams) -> dict (metrics)
    predict(model, X, device) -> np.ndarray
    select_model(X, y) -> PyTorchModelWrapper  (for backward compatibility with tests)
"""

import json
from typing import Dict, Tuple, Any
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader


class MLP(nn.Module):
    """Multi-Layer Perceptron for regression."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_layers: Tuple[int, ...] = (64, 32),
        activation: str = 'relu',
        dropout: float = 0.0
    ):
        super().__init__()
        layers = []
        prev_dim = input_dim

        # Activation function
        if activation == 'relu':
            act_fn = nn.ReLU()
        elif activation == 'tanh':
            act_fn = nn.Tanh()
        elif activation == 'leaky_relu':
            act_fn = nn.LeakyReLU()
        else:
            act_fn = nn.ReLU()  # default

        # Build hidden layers
        for hidden_dim in hidden_layers:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(act_fn)
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim

        # Output layer (no activation for regression)
        layers.append(nn.Linear(prev_dim, output_dim))

        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class PyTorchModelWrapper:
    """Wrapper to provide scikit-learn-like interface for PyTorch models."""

    def __init__(self, hyperparams: dict, input_dim: int, output_dim: int):
        self.hyperparams = hyperparams
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.model = None
        self.device = 'cpu'

    def fit(self, X: np.ndarray, y: np.ndarray) -> 'PyTorchModelWrapper':
        """Train the model."""
        self.model = create_model(self.input_dim, self.output_dim, self.hyperparams)
        self.metrics = train_model(self.model, X, y, self.hyperparams)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Generate predictions."""
        if self.model is None:
            raise RuntimeError("Model must be trained before prediction")
        device = self.hyperparams.get('training', {}).get('device', 'cpu')
        return predict(self.model, X, device=device)

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Return R^2 score."""
        y_pred = self.predict(X)
        from sklearn.metrics import r2_score
        return r2_score(y, y_pred)


def load_hyperparameters(path: str) -> Dict[str, Any]:
    """Load hyperparameters from JSON file."""
    with open(path, 'r') as f:
        return json.load(f)


def create_model(
    input_dim: int,
    output_dim: int,
    hyperparams: Dict[str, Any]
) -> nn.Module:
    """Create model based on hyperparameters."""
    model_config = hyperparams.get('model', {})
    model_type = model_config.get('type', 'mlp')

    if model_type == 'mlp':
        hidden_layers = tuple(model_config.get('hidden_layers', [64, 32]))
        activation = model_config.get('activation', 'relu')
        dropout = model_config.get('dropout', 0.0)
        return MLP(input_dim, output_dim, hidden_layers, activation, dropout)
    else:
        raise ValueError(f"Unsupported model type: {model_type}")


def train_model(
    model: nn.Module,
    X: np.ndarray,
    y: np.ndarray,
    hyperparams: Dict[str, Any]
) -> Dict[str, float]:
    """Train the PyTorch model and return metrics."""
    training_config = hyperparams.get('training', {})
    lr = training_config.get('learning_rate', 0.001)
    epochs = training_config.get('epochs', 1000)
    batch_size = training_config.get('batch_size', 32)
    optimizer_name = training_config.get('optimizer', 'adam')
    device_str = training_config.get('device', 'cpu')

    device = torch.device(device_str if torch.cuda.is_available() else 'cpu')
    model.to(device)

    # Convert data to tensors
    X_tensor = torch.FloatTensor(X).to(device)
    y_tensor = torch.FloatTensor(y).to(device)

    dataset = TensorDataset(X_tensor, y_tensor)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # Loss and optimizer
    criterion = nn.MSELoss()
    if optimizer_name == 'adam':
        optimizer = optim.Adam(model.parameters(), lr=lr)
    elif optimizer_name == 'sgd':
        optimizer = optim.SGD(model.parameters(), lr=lr)
    else:
        optimizer = optim.Adam(model.parameters(), lr=lr)

    # Early stopping
    patience = training_config.get('early_stopping_patience', epochs)
    best_loss = float('inf')
    patience_counter = 0

    # Training loop
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        for batch_X, batch_y in dataloader:
            optimizer.zero_grad()
            predictions = model(batch_X)
            loss = criterion(predictions, batch_y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * batch_X.size(0)

        epoch_loss /= len(dataset)

        # Early stopping check
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            patience_counter = 0
            best_state = model.state_dict().copy()
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                model.load_state_dict(best_state)
                break

        if (epoch + 1) % 100 == 0:
            print(f"Epoch {epoch+1}/{epochs}, Loss: {epoch_loss:.6f}")

    # Final metrics on full dataset
    model.eval()
    with torch.no_grad():
        predictions = model(X_tensor)
        final_loss = criterion(predictions, y_tensor).item()

    return {'final_mse': final_loss, 'final_rmse': np.sqrt(final_loss)}


def predict(model: nn.Module, X: np.ndarray, device: str = 'cpu') -> np.ndarray:
    """Generate predictions using trained model."""
    model.eval()
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    model.to(device)
    X_tensor = torch.FloatTensor(X).to(device)
    with torch.no_grad():
        predictions = model(X_tensor)
    return predictions.cpu().numpy()


def select_model(X: np.ndarray, y: np.ndarray) -> PyTorchModelWrapper:
    """
    Create a model wrapper with appropriate architecture.
    This replaces the old scikit-learn model selection.
    """
    input_dim = X.shape[1]
    output_dim = y.shape[1]
    # Load hyperparameters from default location
    hyperparams = load_hyperparameters('hyperparameters.json')
    return PyTorchModelWrapper(hyperparams, input_dim, output_dim)
