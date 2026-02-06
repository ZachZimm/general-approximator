# AGENTS.md - General Approximator Repository Guide

## Repository Overview
This is a machine learning tool for approximating functions from JSON datasets. It provides a CLI to train models and generate visualizations.

## Key Directories
- `general_approximator/` - Main package source code
- `examples/` - Sample JSON datasets
- `tests/` - Unit tests
- `pm_plans/` - Product management planning documents

## Important Files

### Entry Points
- `general_approximator/cli.py` - Main CLI entry point (`python -m general_approximator <data.json>`)
- `general_approximator/__init__.py` - Package definition

### Core Modules
- `general_approximator/data_loader.py` - JSON loading, feature/output extraction, preprocessing
- `general_approximator/model.py` - Model training, selection logic, prediction
- `general_approximator/pca_utils.py` - Dimensionality reduction for visualization
- `general_approximator/plotter.py` - Visualization generation (matplotlib/plotly)
- `general_approximator/config.py` - Constants (plot sizes, default hyperparameters)

### Configuration & Metadata
- `PROJECT_STATE.md` - Vision, scope, architecture, constraints
- `README.md` - User-facing documentation
- `requirements.txt` - Python dependencies
- `setup.py` - Package installation

## Agent Responsibilities

### Coding Agents
When implementing features:
1. Follow existing module structure
2. Add type hints where appropriate
3. Keep functions pure where possible for testability
4. Update tests in `tests/` for new functionality
5. Run `pytest` locally before committing

### PM Agents
1. Update `PROJECT_STATE.md` for scope changes
2. Create new `pm_plans/NEXT_STEPS_YYYY-MM-DD.md` for each iteration
3. Keep `AGENTS.md` updated if module structure changes

### QA/Testing
- Tests should cover: data loading edge cases, model training convergence, PCA variance explanation, plot generation
- Use small synthetic datasets in tests (≤100 samples)
- Mock matplotlib where possible to avoid GUI issues

## Development Workflow
1. Create branch for feature/fix
2. Implement code in appropriate module
3. Add/update tests
4. Update docs if public API changes
5. Submit via PR (or direct commit if you have write access)

## Conventions
- Python 3.10+ syntax
- PEP 8 naming (snake_case for functions/variables, PascalCase for classes)
- Docstrings: Google style
- Imports: stdlib → third-party → local

## Notes
This repo is designed for simplicity and clarity. Avoid premature optimization. The initial version should be ~500 lines total across all modules.
