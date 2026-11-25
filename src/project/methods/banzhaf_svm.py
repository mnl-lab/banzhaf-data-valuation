import numpy as np
from sklearn.svm import SVC


def compute_banzhaf_svm(
    X_train,
    y_train,
    X_val,
    y_val,
    n_samples=1000,
    C=1.0,
    kernel="linear",
    seed=42,
) -> np.ndarray:

    # Validate the dataset
    X_train, y_train, X_val, y_val = _validate_inputs(
        X_train, y_train, X_val, y_val
    )

    # Validate algorithm parameters
    if (isinstance(n_samples, (bool, np.bool_))
            or not isinstance(n_samples, (int, np.integer))
            or n_samples < 2):
        raise ValueError("n_samples must be an integer >= 2")

    if (isinstance(C, (bool, np.bool_))
            or not isinstance(C, (int, float, np.number))
            or not np.isfinite(C)
            or C <= 0):
        raise ValueError("C must be finite and positive")

    if kernel not in ("linear", "rbf"):
        raise ValueError("kernel must be 'linear' or 'rbf'")

    # Initialize the random generator
    n = len(y_train)
    rng = np.random.default_rng(seed)

    # Initialize MSR accumulators
    sum_in = np.zeros(n, dtype=float)
    sum_out = np.zeros(n, dtype=float)

    count_in = np.zeros(n, dtype=int)
    count_out = np.zeros(n, dtype=int)

    # Monte Carlo loop
    for _ in range(n_samples):

        # Sample a random coalition
        mask = _sample_coalition(n, rng)

        # Convert Boolean mask to row indices
        indices = np.flatnonzero(mask)

        # Train SVM and evaluate coalition utility
        utility = _svm_utility(
            indices,
            X_train,
            y_train,
            X_val,
            y_val,
            C=C,
            kernel=kernel,
        )

        # Maximum Sample Reuse
        sum_in[mask] += utility
        sum_out[~mask] += utility

        count_in[mask] += 1
        count_out[~mask] += 1

    # Calculate Banzhaf estimates
    scores = _estimate_msr(
        sum_in,
        sum_out,
        count_in,
        count_out,
    )

    return scores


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
    if not np.array_equal(np.unique(y_train), [0, 1]):
        raise ValueError("Training labels must contain both 0 and 1")

    if not np.isin(y_val, [0, 1]).all():
        raise ValueError("validation labels must be 0 or 1")

    return X_train, y_train, X_val, y_val


# Generate random subsets of the training dataset
def _sample_coalition(n, rng):
    return rng.random(n) < 0.5


# Measure how useful a sampled coalition is
def _svm_utility(
    indices,
    X_train,
    y_train,
    X_val,
    y_val,
    C=1.0,
    kernel="linear"
):

    # Empty coalition
    if len(indices) == 0:
        return 0.0

    # Select observations belonging to the coalition
    X_subset = X_train[indices]
    y_subset = y_train[indices]

    # Check wether both classes are present
    if np.unique(y_subset).size < 2:
        return 0.0

    # Create and train the SVM
    model = SVC(C=C, kernel=kernel)
    model.fit(X_subset, y_subset)

    # Evaluate the model on validation data
    return float(model.score(X_val, y_val))


# Estimate every training observation's Banzhafe value from the sampled coaltion utilities
def _estimate_msr(sum_in, sum_out, count_in, count_out):
    if np.any(count_in == 0) or np.any(count_out == 0):
        raise ValueError("Insufficient coalition samples. Increase n_samples.")

    mean_in = sum_in / count_in
    mean_out = sum_out / count_out

    return mean_in - mean_out
