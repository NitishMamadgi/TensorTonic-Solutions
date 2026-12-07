import numpy as np

def norm_diff(a: list, b: list, lo: float, hi: float) -> np.ndarray:
    """
    Returns a float64 array of absolute normalized differences.
    """
    arr = np.array(a, dtype=np.float64)
    brr = np.array(b, dtype=np.float64)

    return np.abs(np.clip(arr, lo, hi) - np.clip(brr, lo, hi))/(hi-lo)
