import numpy as np

def row_summary(data: list, threshold: float) -> np.ndarray:
    """
    Returns a float64 array of shape (3, m, n): mask, any-row, all-row.
    """
    arr = np.array(data, dtype=np.float64)

    element_mask = np.where(arr>threshold, 1, 0)

    any_mask = np.any(arr>threshold, axis=1, keepdims=True)  #m,1
    any_row = np.where(any_mask, arr, 0.0)

    all_mask = np.all(arr>threshold, axis=1, keepdims=True)
    all_row = np.where(all_mask, arr, 0.0)

    return np.stack([element_mask, any_row, all_row])

    

    
    
