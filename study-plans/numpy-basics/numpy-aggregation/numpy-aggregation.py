import numpy as np

def summarize(data: list, axis: int) -> np.ndarray:
    """
    Returns float64 rows of mean, standard deviation, minimum, and maximum.
    """
    arr = np.array(data).astype(np.float64)

    mu = np.mean(arr, axis=axis)
    sig = np.std(arr, axis=axis)
    mn = np.min(arr, axis=axis)
    mx = np.max(arr, axis=axis)

    return np.stack([mu, sig, mn, mx])

    
    
    
