import numpy as np

def norm_gate(X: list, W: list, threshold: float) -> np.ndarray:
    """
    Returns an (n, k) float64 matrix of norm-gated transformed rows.
    """
    X_arr = np.array(X, dtype=np.float64)
    W_arr = np.array(W, dtype=np.float64)

    Z = X_arr @ W_arr   #d,k
    return np.where(np.linalg.norm(Z, axis=1, keepdims=True)>=threshold, Z, 0).astype(np.float64)
