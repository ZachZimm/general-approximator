"""
Command-line interface for General Approximator.

Usage:
    python -m general_approximator <dataset.json> [--infer INFERENCE_FILE] [--output-dir DIR] [--hyperparams FILE]
"""

import argparse
import sys
import os
from pathlib import Path

from .data_loader import load_json, extract_features, extract_outputs, validate_data, normalize
from .model import load_hyperparameters, create_model, train_model, predict
from .plotter import generate_plots


def main():
    """Entry point for CLI."""
    parser = argparse.ArgumentParser(
        description="Train a model on JSON data and generate plots using PyTorch."
    )
    parser.add_argument(
        "json_path",
        help="Path to JSON dataset file"
    )
    parser.add_argument(
        "-o", "--output-dir",
        default="output",
        help="Directory to save plot files (default: output/)"
    )
    parser.add_argument(
        "-p", "--hyperparams",
        default="hyperparameters.json",
        help="Path to hyperparameters JSON file (default: hyperparameters.json)"
    )
    parser.add_argument(
        "-i", "--infer",
        help="Path to inference JSON file for prediction after training"
    )
    args = parser.parse_args()

    # Check files exist
    json_path = Path(args.json_path)
    if not json_path.exists():
        print(f"Error: Dataset file not found: {json_path}")
        sys.exit(1)

    hyperparams_path = Path(args.hyperparams)
    if not hyperparams_path.exists():
        print(f"Warning: Hyperparameters file not found: {hyperparams_path}")
        print("Using default hyperparameters.")
        hyperparams = {}
    else:
        try:
            hyperparams = load_hyperparameters(str(hyperparams_path))
            print(f"Loaded hyperparameters from {hyperparams_path}")
        except Exception as e:
            print(f"Error loading hyperparameters: {e}")
            sys.exit(1)

    # Load and validate data
    print(f"Loading data from {json_path}...")
    try:
        data = load_json(str(json_path))
        validate_data(data)
    except Exception as e:
        print(f"Error loading data: {e}")
        sys.exit(1)

    # Determine feature and output keys from training data (for consistent ordering)
    sample_keys = set(data[0].keys())
    feature_keys = sorted([k for k in sample_keys if not k.startswith('output_')])
    output_keys = sorted([k for k in sample_keys if k.startswith('output_')])

    # Extract features and outputs using consistent keys
    X = extract_features(data, feature_keys)
    y = extract_outputs(data)

    print(f"Dataset: {X.shape[0]} samples, {X.shape[1]} features, {y.shape[1]} outputs")

    # Normalize inputs (optional, could also add to hyperparams)
    # But it's good practice to normalize for neural networks
    X_norm, X_mean, X_std = normalize(X)

    # Create model
    input_dim = X.shape[1]
    output_dim = y.shape[1]
    print(f"Creating model: input_dim={input_dim}, output_dim={output_dim}")
    try:
        model = create_model(input_dim, output_dim, hyperparams)
    except Exception as e:
        print(f"Error creating model: {e}")
        sys.exit(1)

    # Train model
    print("Training model...")
    try:
        metrics = train_model(model, X_norm, y, hyperparams)
        print(f"Training complete. Final MSE: {metrics['final_mse']:.6f}, RMSE: {metrics['final_rmse']:.6f}")
    except Exception as e:
        print(f"Error during training: {e}")
        sys.exit(1)

    # Generate plots
    print(f"Generating plots in {args.output_dir}/")
    try:
        # Pass hyperparams to predictor so it knows device
        saved_paths = generate_plots(X_norm, y, model, args.output_dir, hyperparams)
        for path in saved_paths:
            print(f"  Saved: {path}")
    except Exception as e:
        print(f"Error generating plots: {e}")
        sys.exit(1)

    # Optional inference on new data
    if args.infer:
        infer_path = Path(args.infer)
        if not infer_path.exists():
            print(f"Error: Inference file not found: {infer_path}")
            sys.exit(1)
        print(f"\nLoading inference data from {infer_path}...")
        try:
            infer_data = load_json(str(infer_path))
            # Extract features using same keys as training (ignore output_* if present)
            X_infer = extract_features(infer_data, feature_keys)
            # Normalize using training mean/std
            X_infer_norm = (X_infer - X_mean) / X_std
            # Predict
            device = hyperparams.get('training', {}).get('device', 'cpu')
            y_pred = predict(model, X_infer_norm, device=device)
            # Print predictions in a readable format
            print("\nPredictions:")
            header = "\t".join(output_keys)
            print(header)
            for row in y_pred:
                print("\t".join(f"{val:.6f}" for val in row))
        except Exception as e:
            print(f"Error during inference: {e}")
            sys.exit(1)

    print("Done!")


if __name__ == "__main__":
    main()
