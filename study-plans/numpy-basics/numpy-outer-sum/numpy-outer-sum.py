import numpy as np

def outer_sum(a: list, b: list) -> np.ndarray:
    """
    Returns an (m, n) float64 array of pairwise sums.
    """
    arr = np.array(a, dtype=np.float64)
    brr = np.array(b, dtype=np.float64)

    return arr[:, np.newaxis] + brr[np.newaxis, :]
    