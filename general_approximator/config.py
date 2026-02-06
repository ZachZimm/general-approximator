"""Configuration constants for General Approximator."""

# Plot settings
PLOT_DPI = 150
PLOT_FIGSIZE_1D = (8, 6)
PLOT_FIGSIZE_2D = (10, 8)
PLOT_FIGSIZE_PCA = (9, 7)

# PCA settings
PCA_N_COMPONENTS = 2
PCA_VARIANCE_THRESHOLD = 0.95

# Model defaults (used if hyperparameters.json is missing)
DEFAULT_HIDDEN_LAYERS = [64, 32]
DEFAULT_ACTIVATION = 'relu'
DEFAULT_DROPOUT = 0.0
DEFAULT_LEARNING_RATE = 0.001
DEFAULT_EPOCHS = 1000
DEFAULT_BATCH_SIZE = 32
