import numpy as np

def row_extremes(data: list) -> np.ndarray:
    """
    Returns float64 rows of maxima, maximum indices, minima, and minimum indices.
    """
    arr = np.array(data, dtype=np.float64) #m,n

    ag_mx = np.argmax(arr, axis=1) #m,
    ag_mn = np.argmin(arr, axis=1) #m,
    # mx = np.max(arr, axis=1)  #m,
    # mn = np.min(arr, axis=1)  #m, 

    mx = arr[np.arange(0,arr.shape[0]), ag_mx]
    mn = arr[np.arange(0,arr.shape[0]), ag_mn]
    
    return np.stack([mx, ag_mx, mn, ag_mn])
    
