import numpy as np

def vector_norms(v: list) -> np.ndarray:
    """
    Returns a float64 array containing the L1, L2, and infinity norms.
    """
    arr = np.array(v).astype(np.float64)
    abso = np.abs(arr)
    l1_norm = np.sum(abso)

    l2_norm = np.sqrt(np.sum(arr*arr))

    l_inf = np.max(abso)

    return np.array([l1_norm, l2_norm, l_inf]).astype(np.float64)