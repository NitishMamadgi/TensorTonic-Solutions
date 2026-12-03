import numpy as np

def norm_diff(a: list, b: list, lo: float, hi: float) -> np.ndarray:
    """
    Returns a float64 array of absolute normalized differences.
    """
    arr = np.array(a, dtype=np.float64)
    brr = np.array(b, dtype=np.float64)

    arr_clip = np.clip(arr, lo, hi)
    brr_clip = np.clip(brr, lo, hi)

    return np.abs((arr_clip - brr_clip)/(hi - lo))
