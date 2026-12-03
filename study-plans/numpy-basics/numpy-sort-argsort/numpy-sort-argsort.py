import numpy as np

def sort_with_indices(data: list, axis: int) -> np.ndarray:
    """
    Returns a (2, m, n) float64 array of sorted values and source indices.
    """
    
    arr = np.array(data, dtype=np.float64)

    ag_arr = np.argsort(arr, axis=axis)
    val_arr = np.take_along_axis(arr, ag_arr, axis=axis)

    return np.stack([val_arr, ag_arr])