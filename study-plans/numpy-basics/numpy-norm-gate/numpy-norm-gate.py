import numpy as np

def norm_gate(X: list, W: list, threshold: float) -> np.ndarray:
    """
    Returns an (n, k) float64 matrix of norm-gated transformed rows.
    """
    X_arr = np.array(X, dtype=np.float64)
    W_arr = np.array(W, dtype=np.float64)

    z = X_arr @ W_arr
    norm_mask = np.linalg.norm(z, axis=1, keepdims=True) >= threshold
    return np.where(norm_mask, z, 0)