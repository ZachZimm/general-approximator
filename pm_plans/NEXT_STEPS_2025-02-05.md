# NEXT_STEPS_2025-02-05.md - General Approximator Implementation Plan

## Current Status
Project defined, artifacts created. Code implementation pending.

## Immediate Next Steps (Week 1)

### 1. Setup & Infrastructure (Day 1)
- [ ] Create `requirements.txt` with dependencies: numpy, torch, matplotlib
- [ ] Create `setup.py` for package installation
- [ ] Create empty module files with proper docstrings
- [ ] Create example datasets in `examples/` (1D, 2D, multi-output)
- [ ] Create `hyperparameters.json` with default configuration (learning rate, epochs, network layers)
- [ ] Verify development environment (Python 3.10+, virtual environment)

### 2. Data Loading Module (Day 2)
- [ ] Implement `data_loader.py`:
  - `load_json(path: str) -> Tuple[np.ndarray, np.ndarray, List[str], int]`
  - `extract_features(data: List[Dict], feature_keys: Optional[List[str]] = None) -> np.ndarray`
  - `extract_outputs(data: List[Dict]) -> np.ndarray`
  - Validation: all feature/output values are floats, outputs named `output_*`
  - Handle missing/invalid data with clear errors
- [ ] Write unit tests in `tests/test_data_loader.py`
- [ ] Test with example JSON files

### 3. PCA Utilities Module (Day 3)
- [ ] Implement `pca_utils.py`:
  - `reduce_for_visualization(X: np.ndarray, n_components: int = 2) -> Tuple[np.ndarray, np.ndarray, np.ndarray]` (using numpy SVD for PCA)
  - `plot_pca_variance(explained_variance_ratio: np.ndarray, save_path: str)`
  - Functions should handle case where n_features <= 2 (return X unchanged)
- [ ] Write unit tests in `tests/test_pca_utils.py`
- [ ] Generate sample PCA plots to validate

### 4. Model Module (Day 4)
- [ ] Implement `model.py`:
  - `load_hyperparameters(config_path: str) -> Dict` (load from hyperparameters.json)
  - `create_model(input_size: int, output_size: int, hyperparams: Dict) -> torch.nn.Module` (PyTorch model)
    - Supports linear model for simple cases or MLP with configurable hidden layers
  - `train_model(model: torch.nn.Module, X: np.ndarray, y: np.ndarray, hyperparams: Dict) -> Dict` (returns metrics: mse, r2, training history)
    - Convert data to PyTorch tensors
    - Train using Adam optimizer and MSE loss for configured epochs
    - Support for GPU if available
  - `predict(model: torch.nn.Module, X: np.ndarray) -> np.ndarray`
- [ ] Write unit tests in `tests/test_model.py` (use synthetic data, test model creation and training)
- [ ] Implement basic model selection logic (linear vs MLP based on data characteristics)

### 5. Plotting Module (Day 5)
- [ ] Implement `plotter.py`:
  - `plot_1d(X: np.ndarray, y: np.ndarray, model: BaseEstimator, save_path: str)`
  - `plot_2d(X: np.ndarray, y: np.ndarray, model: BaseEstimator, save_path: str)` (surface/contour)
  - `plot_pca_scatter(X_pca: np.ndarray, y: np.ndarray, save_path: str, pca: PCA)`
  - `generate_plots(X: np.ndarray, y: np.ndarray, model: BaseEstimator, output_dir: str) -> List[str]` (dispatches based on dimensions)
- [ ] Write unit tests in `tests/test_plotter.py` (verify files created)
- [ ] Test with example data, ensure PNGs saved

### 6. CLI Integration (Day 6)
- [ ] Implement `cli.py`:
  - `main()` function with argparse
  - Parse JSON path argument, optional output directory, optional hyperparameters config path
  - Load hyperparameters from `hyperparameters.json` (or custom path)
  - Orchestrate: load → (PCA if needed) → create PyTorch model → train → plot
  - Print metrics to stdout, save plots to `output_*.png`
- [ ] Create `__main__.py` to enable `python -m general_approximator`
- [ ] Test end-to-end with all example datasets
- [ ] Add error handling (file not found, invalid JSON, no data, missing config)

### 7. Documentation & Polish (Day 7)
- [ ] Write `README.md` with usage examples, data format, installation
- [ ] Add docstrings to all public functions/classes
- [ ] Create additional examples (non-linear, high-dimensional)
- [ ] Test installation via `pip install -e .`
- [ ] Verify all tests pass with `pytest`

## Risks & Mitigations

| Risk | Impact | Mitigation |
|------|--------|------------|
| Dataset is too small or noisy → poor model | Medium | Use appropriate model capacity, add warnings |
| High-dimensional data (>50 features) PCA may lose info | Medium | Warn user about variance explained, keep >95% variance if possible |
| Non-linear data with linear model → bad fit | High | Implement simple heuristic to switch to MLP based on residuals |
| 2D discrete grid vs continuous surface confusion | Medium | Auto-detect: if X points form grid → surface plot; else scatter colored by y |
| Plotting errors (no display) | High | Use non-interactive backend (`Agg`) for matplotlib |
| Multi-output plotting complexity | Medium | Plot each output separately in separate figures |
| JSON with mixed types (strings) | High | Strict validation: reject non-float attributes with clear error |
| Invalid or missing hyperparameters.json | High | Validate config on startup, provide defaults if missing, clear error messages |
| PyTorch model training instability (learning rate too high) | Medium | Use safe defaults, allow config via hyperparameters.json |

## Success Criteria
- ✅ All example datasets produce reasonable plots and R² > 0.5 (or close to 1 for synthetic)
- ✅ CLI runs: `python -m general_approximator examples/simple_1d.json`
- ✅ Unit test coverage >80%
- ✅ Installation via pip works without errors
- ✅ Documentation complete and accurate

## Post-Week 1 Plans (Stretch)
- Add interactive Plotly 3D PCA visualization
- Add hyperparameter tuning options via CLI flags
- Support CSV input in addition to JSON
- Add model persistence (--save-model flag)
- Cross-validation mode (--cv flag)
