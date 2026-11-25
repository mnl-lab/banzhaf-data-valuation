import numpy as np


def compute_banzhaf_svm():
    pass




# Verify that the data is compatible with the SVM and Banzhafe algorithm
def _validate_inputs(X_train, y_train, X_val, y_val):
    # Convert into numpy arrays:
    X_train = np.asarray(X_train, dtype=float)
    X_val = np.asarray(X_val, dtype=float)
    y_train = np.asarray(y_train)
    y_val = np.asarray(y_val)

    # Validate dimensions 
    if X_train.ndim != 2 or X_val.ndim != 2:
        raise ValueError("Feature matrices must be 2D")

    if y_train.ndim != 1 or y_val.ndim != 1:
        raise ValueError("Label arrays must be 1D")


    # Check that feature counts match
    if X_train.shape[1] != X_val.shape[1]:
        raise ValueError("Feature dimensions must match") 

    # Check row-label alignement
    if len(X_train) != len(y_train):
        raise ValueError("Training rows and labels must match")

    if len(X_val) != len(y_val):
        raise ValueError("Validate rows and labels must match")

    # Check dataset sizes
    if len(X_train) < 2 or len(X_val) < 1:
        raise ValueError("Insufficient training or validation data")

    if X_train.shape[1] < 1:
        raise ValueError("At least one feature is required")

    # Validate numerical features
    if not np.isfinite(X_train).all():
        raise ValueError("Training features must be finite")

    if not np.isfinite(X_val).all():
        raise ValueError("validation features must be finite")

    # Validate binary labels
    if not np.array_equal(np.unique(y_train), [0,1]):
        raise ValueError("Training labels must contain both 0 and 1")

    if not np.isin(y_val, [0, 1]).all():
        raise ValueError("validation labels must be 0 or 1")

    return X_train, y_train, X_val, y_val


# Generate random subsets of the training dataset 
def _sample_coalition():
    pass


# Measure how useful a sampled coalition is
def _svm_utility():
    pass


# Estimate every training observation's Banzhafe value from the sampled coaltion utilities
def _estimate_msr():
    pass


