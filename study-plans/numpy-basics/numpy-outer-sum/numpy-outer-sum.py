import numpy as np

def outer_sum(a: list, b: list) -> np.ndarray:
    """
    Returns an (m, n) float64 array of pairwise sums.
    """
    arr = np.array(a).astype(np.float64)  # m,
    brr = np.array(b).astype(np.float64)  # n,

    #m,1 + 1,n  -> m,n
    return arr[:, np.newaxis] + brr[np.newaxis,:]
