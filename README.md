# General Approximator

A lightweight machine learning tool that learns from JSON datasets and generates predictive models with visualizations.

## Quick Start

### Installation

```bash
cd general-approximator
pip install -e .
```

### Usage

```bash
python -m general_approximator examples/simple_1d.json
```

Outputs:
- `output/plot_1d.png` - Data scatter and model curve
- Console: MSE and R² metrics

## Data Format

Datasets are JSON files containing a list of objects. Each object must:
- Have features as float values with arbitrary keys
- Include outputs named `output_1`, `output_2`, etc.

Example:

```json
[
  {"x": 1.2, "y": 3.4, "output_1": 5.6, "output_2": 7.8},
  {"x": 2.1, "y": 4.5, "output_1": 6.7, "output_2": 8.9}
]
```

## Features

- PyTorch-based MLP for non-linear regression
- Multi-output regression support
- Dimensionality reduction via PCA for high-dimensional data
- Matplotlib visualizations:
  - 1D: data + curve
  - 2D: surface plot
  - >2D: PCA scatter + variance plot
- Command-line interface
- Hyperparameter configuration via JSON

## Requirements

- Python 3.10+
- numpy
- torch (PyTorch)
- scikit-learn (for PCA and metrics)
- matplotlib

## Development

```bash
pip install pytest
pytest tests/ -v
```

## Architecture

See `PROJECT_STATE.md` for detailed design and `AGENTS.md` for repository guide.

## License

TBD
