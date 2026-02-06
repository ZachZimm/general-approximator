# PROJECT_STATE.md - General Approximator

## Vision
Create a lightweight, easy-to-use machine learning tool that can learn from a dataset and build a model to approximate outputs. The tool should be accessible for simple use cases while supporting dimensionality reduction for higher-dimensional data.

## Scope
- Accept JSON datasets as input (list of objects with float attributes and `output_1`, `output_2`, ... outputs)
- Train a predictive model (starting with linear regression, potentially extending to neural networks for non-linear problems)
- Generate visualizations: data scatter plots, model surface/curve, PCA visualization for >2D inputs
- Command-line interface: `python -m general_approximator <dataset.json>`
- Support both single-output and multi-output regression

**Out of Scope:**
- Classification tasks (only regression)
- Real-time inference serving
- Advanced deep learning architectures (keep it simple initially)
- Model persistence beyond the session
- Distributed training

## Architecture

### File Structure
```
general-approximator/
├── PROJECT_STATE.md          # This file
├── AGENTS.md                 # Repo structure guide
├── README.md                 # User documentation
├── requirements.txt          # Python dependencies
├── setup.py                  # Package installation
├── hyperparameters.json      # Model training hyperparameters (learning rate, epochs, layers)
├── general_approximator/
│   ├── __init__.py
│   ├── cli.py               # Main entry point, argument parsing
│   ├── data_loader.py       # JSON loading and preprocessing
│   ├── model.py             # Model training logic (PyTorch models)
│   ├── pca_utils.py         # PCA dimensionality reduction
│   ├── plotter.py           # Matplotlib/Plotly visualization
│   └── config.py            # Configuration constants
├── examples/
│   ├── simple_1d.json       # Example: 1D input, 1 output
│   ├── simple_2d.json       # Example: 2D input, 1 output (surface)
│   └── multi_output.json    # Example: 2D input, 2 outputs
└── tests/
    ├── test_data_loader.py
    ├── test_model.py
    └── test_pca_utils.py
```

### Module Responsibilities

- **cli.py**: Parse command-line arguments, orchestrate pipeline (load → train → plot)
- **data_loader.py**: Load JSON, extract features (X) and outputs (y), handle normalization
- **model.py**: Define model training logic using PyTorch:
  - Load hyperparameters from `hyperparameters.json` (learning rate, epochs, network architecture)
  - Implement flexible MLP architecture based on config (input size → hidden layers → output size)
  - Support both single-output and multi-output regression
  - Training loop with optimizer (Adam) and loss function (MSE)
  - Model selection: for simple linear cases, use a linear model; for non-linear, use MLP
- **pca_utils.py**: When input dimension > 2, apply PCA to reduce to 2-3 components for visualization; also show explained variance
- **plotter.py**:
  - 1D: line plot of data points and model curve
  - 2D: scatter plot (if discrete) or surface/contour plot (if grid-like)
  - High-D (PCA): scatter of first 2 PC components, maybe 3D if feasible
  - Output plots to files (`output_*.png`) and optionally show interactively

### Data Flow
1. CLI receives `dataset.json` path
2. Load hyperparameters from local `hyperparameters.json` (learning rate, epochs, network architecture)
3. Data loader parses JSON → numpy arrays (X: n_samples × n_features, y: n_samples × n_outputs)
4. If n_features > 2, PCA reduces to 2 components for plotting (original features kept for training)
5. Model selection based on data characteristics:
   - Simple linear patterns → Linear model (torch.nn.Linear)
   - Non-linear patterns → MLP with configurable hidden layers from hyperparameters
6. Train PyTorch model on full dataset using configured epochs and learning rate
7. Generate plots:
   - For 1D: dense X range → predictions → plot
   - For 2D: meshgrid over feature ranges → surface plot
   - For PCA: scatter plot with color-coded output
8. Save plots as PNGs, print metrics (MSE, R²) to console

### Dependencies (Python Stack)
- numpy (numerical operations, PCA via SVD)
- torch (PyTorch for model training)
- matplotlib (static plots)
- plotly (optional interactive 3D/PCA)
- json (standard library)

## Constraints

### Data Format
- JSON file containing a list of objects
- Each object has:
  - Feature keys: arbitrary names, values must be floats
  - Output keys: must be named `output_1`, `output_2`, etc.
- Example:
```json
[
  {"x": 1.2, "y": 3.4, "output_1": 5.6, "output_2": 7.8},
  ...
]
```

### Technical Constraints
- Pure Python implementation, no external services
- Single-file CLI command for ease of use
- Minimal configuration: auto-detect model type based on data shape and size
- Fast training for datasets up to ~10k samples
- Clear error messages for malformed JSON or insufficient data
- Model hyperparameters (learning rate, epochs, network architecture) loaded from local `hyperparameters.json` file

### Performance
- Training time: <5 seconds for 10k samples on typical laptop
- Memory: <500 MB for 10k samples
- Plots: 1920×1080 resolution PNGs

## Future Extensions (Out of Scope for v1)
- Hyperparameter tuning (GridSearchCV)
- Cross-validation
- Model persistence (joblib/pickle)
- Support for classification
- Ensemble methods
- GPU acceleration
- Web interface (Streamlit/Gradio)
