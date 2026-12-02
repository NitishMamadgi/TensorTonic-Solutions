import numpy as np

def row_summary(data: list, threshold: float) -> np.ndarray:
    """
    Returns a float64 array of shape (3, m, n): mask, any-row, all-row.
    """
    arr = np.array(data).astype(np.float64)

    element_mask = (arr > threshold).astype(np.float64)

    row_mask = (arr > threshold).any(axis=1, keepdims=True)
    any_row = np.where(row_mask, arr, 0.0)

    row_mask_all = (arr > threshold).all(axis=1, keepdims=True)
    all_row = np.where(row_mask_all, arr, 0.0)

    return np.stack([element_mask, any_row, all_row]).astype(np.float64)

    

    
    
